"""多模型管线：多人会议说话人分离 (Pyannote + 3D-Speaker CAM++) + 中文/日语语音识别 (SenseVoice / Paraformer)."""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

from ui_sdk import (
    AudioInput,
    ModelPicker,
    ModelUI,
    Select,
    SteppedSlider,
    TableOutput,
    TextOutput,
)


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _speaker_label(spk_id: int) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if 0 <= spk_id < len(letters):
        return f"说话人 {letters[spk_id]}"
    return f"说话人 #{spk_id + 1}"


class MeetingDiarizationASRUI(ModelUI):
    title = "多人会议说话人分离 + 中文/日语语音识别"
    description = (
        "三模型协同管线：① Pyannote 3.0 说话人切分 → ② 3D-Speaker CAM++ 声纹聚类区分说话人 → "
        "③ 按所选语言（中文或日语）调用 SenseVoice / Paraformer 转写文字并生成会议纪要。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput("audio", label="会议录音（支持 .wav/.mp3/.m4a/.mp4 视频提取音频，或麦克风录音）", sample_rate=16000),
            Select("language", label="识别语言（单选）", options=["中文 (zh)", "日语 (ja)"], default=0),
            Select(
                "asr_backend",
                label="语音识别引擎",
                options=[
                    "自动选择（日语用 SenseVoice，中文优先 SenseVoice / 回退本地 Paraformer）",
                    "SenseVoice-Small（支持中文/日语，自动加标点）",
                    "Paraformer（仅中文，直接复用本地已有模型）",
                    "仅做说话人分离（跳过语音转文字）",
                ],
                default=0,
            ),
            SteppedSlider("num_speakers", label="参会人数 (0 = 自动估计)", min_val=0, max_val=12, default=0, step=1, is_int=True),
            SteppedSlider("cluster_thresh", label="声纹聚类阈值（自动人数时生效，越小分得越细）", min_val=0.20, max_val=0.95, default=0.50, step=0.05),
            SteppedSlider("min_dur_on", label="最短有效发言时长 (秒)", min_val=0.10, max_val=2.00, default=0.30, step=0.10),
            SteppedSlider("threads", label="推理线程数", min_val=1, max_val=16, default=4, step=1, is_int=True),
            ModelPicker("seg_model", label="模型 1：说话人切分 (Pyannote 3.0)", default_key="pyannote_seg_3"),
            ModelPicker("emb_model", label="模型 2：声纹提取 (3D-Speaker CAM++)", default_key="speaker_campplus"),
            ModelPicker("sv_model", label="模型 3：SenseVoice-Small (中/日语 ASR)", default_key="sensevoice_small"),
            ModelPicker("pf_model", label="模型 4：Paraformer (中文 ASR)", default_key="paraformer_asr"),
        ]

    def build_outputs(self):
        return [
            TextOutput("transcript", label="多人会议纪要（带说话人标签与时间戳）", height=230.0),
            TableOutput("segments", label="发言分段明细表", height=240.0),
            TableOutput("stats", label="参会人发言时长统计", height=130.0),
        ]

    def _get_diarizer(self, ctx, seg_path: str, emb_path: str, num_spk: int, thresh: float, min_on: float, threads: int):
        import sherpa_onnx

        ck = f"sd|{seg_path}|{emb_path}|{num_spk}|{thresh:.2f}|{min_on:.2f}|{threads}"
        sd = ctx.get_cache(ck)
        if sd is not None:
            return sd

        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg_path),
                num_threads=threads,
                provider="cpu",
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=emb_path,
                num_threads=threads,
                provider="cpu",
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_spk if num_spk > 0 else -1,
                threshold=thresh,
            ),
            min_duration_on=min_on,
            min_duration_off=0.45,
        )
        sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        ctx.set_cache(ck, sd)
        return sd

    def _get_sensevoice(self, ctx, model_path: str, lang_code: str, threads: int):
        import sherpa_onnx

        tokens_path = os.path.join(os.path.dirname(model_path), "tokens.txt")
        if not os.path.isfile(tokens_path):
            raise FileNotFoundError(f"SenseVoice 目录下未找到 tokens.txt: {tokens_path}")

        ck = f"sv|{model_path}|{lang_code}|{threads}"
        rec = ctx.get_cache(ck)
        if rec is None:
            rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=model_path,
                tokens=tokens_path,
                num_threads=threads,
                sample_rate=16000,
                language=lang_code,
                use_itn=True,
                provider="cpu",
            )
            ctx.set_cache(ck, rec)
        return rec

    def _get_paraformer(self, ctx, model_path: str, threads: int):
        import sherpa_onnx

        tokens_path = os.path.join(os.path.dirname(model_path), "tokens.txt")
        if not os.path.isfile(tokens_path):
            raise FileNotFoundError(f"Paraformer 目录下未找到 tokens.txt: {tokens_path}")

        ck = f"pf|{model_path}|{threads}"
        rec = ctx.get_cache(ck)
        if rec is None:
            rec = sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=model_path,
                tokens=tokens_path,
                num_threads=threads,
                sample_rate=16000,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            ctx.set_cache(ck, rec)
        return rec

    def run(self, ctx, inputs):
        aud = inputs["audio"]
        samples = aud.get("samples") if isinstance(aud, dict) else None
        sr = int(aud.get("sample_rate", 16000)) if isinstance(aud, dict) else 16000
        if samples is None or len(samples) < 1600:
            raise ValueError("请先导入一段会议音频/视频文件，或录制一段语音")

        # 1. Verify diarization models
        seg_entry = ctx.get_model(str(inputs["seg_model"]))
        emb_entry = ctx.get_model(str(inputs["emb_model"]))
        if seg_entry is None or not seg_entry.exists:
            raise FileNotFoundError("未找到说话人切分模型 (pyannote_seg_3)，请先前往「模型探索 (HF)」一键下载「Pyannote 3.0 说话人切分」")
        if emb_entry is None or not emb_entry.exists:
            raise FileNotFoundError("未找到声纹提取模型 (speaker_campplus)，请先前往「模型探索 (HF)」一键下载「3D-Speaker CAM++ 声纹提取」")

        lang_str = str(inputs["language"])
        lang_code = "ja" if "ja" in lang_str or "日语" in lang_str else "zh"
        backend_str = str(inputs["asr_backend"])
        threads = int(inputs["threads"])
        num_spk = int(inputs["num_speakers"])
        thresh = float(inputs["cluster_thresh"])
        min_on = float(inputs["min_dur_on"])

        # 2. Resolve ASR recognizer according to selected language & backend
        rec = None
        if "仅做说话人分离" not in backend_str:
            sv_entry = ctx.get_model(str(inputs["sv_model"]))
            pf_entry = ctx.get_model(str(inputs["pf_model"]))

            if lang_code == "ja":
                if "Paraformer" in backend_str and "自动" not in backend_str:
                    raise ValueError("Paraformer 仅支持中文；识别日语请选择 SenseVoice-Small 或「自动选择」")
                if sv_entry is None or not sv_entry.exists:
                    raise FileNotFoundError("识别日语需要 SenseVoice-Small 模型，请先前往「模型探索 (HF)」一键下载「SenseVoice-Small 中/日语语音识别」")
                rec = self._get_sensevoice(ctx, sv_entry.model_path, "ja", threads)
            else:
                if "Paraformer" in backend_str and "自动" not in backend_str:
                    if pf_entry is None or not pf_entry.exists:
                        raise FileNotFoundError("未找到本地 Paraformer 中文模型")
                    rec = self._get_paraformer(ctx, pf_entry.model_path, threads)
                elif "SenseVoice" in backend_str and "自动" not in backend_str:
                    if sv_entry is None or not sv_entry.exists:
                        raise FileNotFoundError("未找到 SenseVoice-Small 模型，请先前往「模型探索 (HF)」一键下载")
                    rec = self._get_sensevoice(ctx, sv_entry.model_path, "zh", threads)
                else:
                    # Auto for zh: prefer SenseVoice if downloaded, otherwise local Paraformer
                    if sv_entry is not None and sv_entry.exists:
                        rec = self._get_sensevoice(ctx, sv_entry.model_path, "zh", threads)
                    elif pf_entry is not None and pf_entry.exists:
                        rec = self._get_paraformer(ctx, pf_entry.model_path, threads)
                    else:
                        raise FileNotFoundError("未找到可用的中文语音识别模型（SenseVoice 或 Paraformer）")

        # 3. Run speaker diarization
        sd = self._get_diarizer(ctx, seg_entry.model_path, emb_entry.model_path, num_spk, thresh, min_on, threads)
        raw_segs = list(sd.process(samples.astype(np.float32)).sort_by_start_time())

        if not raw_segs:
            return {
                "transcript": "(未检测到有效人声片段)",
                "segments": [],
                "stats": [],
            }

        # Merge tiny consecutive pauses (< 0.45s) from the same speaker
        merged: list[dict] = []
        for seg in raw_segs:
            s_t = float(seg.start)
            e_t = float(seg.end)
            spk = int(seg.speaker)
            if merged and merged[-1]["speaker"] == spk and (s_t - merged[-1]["end"]) < 0.45 and (e_t - merged[-1]["start"]) < 18.0:
                merged[-1]["end"] = max(merged[-1]["end"], e_t)
            else:
                merged.append({"speaker": spk, "start": s_t, "end": e_t})

        # 4. Run ASR on each speaker segment
        lines: list[str] = []
        rows: list[dict] = []
        spk_dur: dict[int, float] = defaultdict(float)
        spk_cnt: dict[int, int] = defaultdict(int)

        total_len = len(samples)
        for seg in merged:
            spk = seg["speaker"]
            s_t, e_t = seg["start"], seg["end"]
            dur = max(0.0, e_t - s_t)
            spk_dur[spk] += dur
            spk_cnt[spk] += 1

            text = "(仅说话人分离)"
            if rec is not None:
                i0 = max(0, min(total_len, int(round(s_t * sr))))
                i1 = max(i0, min(total_len, int(round(e_t * sr))))
                chunk = samples[i0:i1]
                if len(chunk) >= 800:
                    st = rec.create_stream()
                    st.accept_waveform(sr, chunk)
                    rec.decode_stream(st)
                    text = (st.result.text or "").strip() or "(无有效语音)"
                else:
                    text = "(片段过短)"

            lbl = _speaker_label(spk)
            lines.append(f"[{_fmt_time(s_t)} - {_fmt_time(e_t)}] {lbl}: {text}")
            rows.append({
                "说话人": lbl,
                "开始": _fmt_time(s_t),
                "结束": _fmt_time(e_t),
                "时长": f"{dur:.2f}s",
                "识别内容": text,
            })

        total_talk = sum(spk_dur.values()) or 1e-6
        stat_rows = [
            {
                "说话人": _speaker_label(spk),
                "发言次数": spk_cnt[spk],
                "累计时长": f"{spk_dur[spk]:.2f}s",
                "占比": f"{(spk_dur[spk] / total_talk) * 100:.1f}%",
            }
            for spk in sorted(spk_dur.keys())
        ]

        return {
            "transcript": "\n".join(lines),
            "segments": rows,
            "stats": stat_rows,
        }
