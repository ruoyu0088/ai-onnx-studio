"""多模型管线：多人会议说话人分离 (Pyannote + TitaNet/CAM++) + 日语/中文高精度语音识别 (Whisper / SenseVoice / Paraformer)."""

from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np

from ui_sdk import (
    AudioInput,
    Checkbox,
    ModelPicker,
    ModelUI,
    Select,
    SteppedSlider,
    TableOutput,
    TranscriptOutput,
)


def _strip_repetition_loop(text: str) -> str:
    """Remove Whisper greedy-decoding hallucination loops (e.g. a phrase repeated 3+ times)."""
    if not text:
        return text
    # Collapse any substring of length 2..40 repeated 3 or more consecutive times
    cleaned = re.sub(r"(.{2,40}?)\1{2,}", r"\1", text)
    # Also trim trailing broken repetition fragments at the very end
    cleaned = re.sub(r"(.{3,30}?)\1+$", r"\1", cleaned)
    return cleaned.strip()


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


def _find_whisper_files(model_path: str) -> tuple[str, str, str]:
    """Locate (encoder, decoder, tokens) in a sherpa-onnx whisper directory."""
    d = os.path.dirname(model_path)
    files = os.listdir(d)
    enc = model_path if "encoder" in os.path.basename(model_path).lower() else ""
    dec = ""
    tok = ""
    for fn in sorted(files):
        low = fn.lower()
        full = os.path.join(d, fn)
        if not enc and "encoder" in low and low.endswith(".onnx"):
            enc = full
        if "decoder" in low and low.endswith(".onnx"):
            if not dec or "int8" in low:
                dec = full
        if "tokens.txt" in low:
            tok = full
    if not enc or not dec or not tok:
        raise FileNotFoundError(f"Whisper 目录缺少 encoder/decoder/tokens 文件: {d}")
    return enc, dec, tok


def _split_long_segment(samples: np.ndarray, sr: int, s_t: float, e_t: float, max_sec: float = 22.0) -> list[tuple[float, float]]:
    """Split any segment longer than max_sec at quiet energy valleys so Whisper never hits its 30s cutoff."""
    if (e_t - s_t) <= max_sec:
        return [(s_t, e_t)]
    out: list[tuple[float, float]] = []
    cur = s_t
    total_s = len(samples) / float(max(1, sr))
    while cur < e_t - 0.1:
        if (e_t - cur) <= max_sec:
            out.append((cur, e_t))
            break
        # Search for quietest 100ms window in [cur + max_sec*0.65, cur + max_sec]
        search_s = cur + max_sec * 0.65
        search_e = min(e_t, cur + max_sec)
        win = max(1, int(round(0.10 * sr)))
        best_t = search_e
        best_rms = float("inf")
        t_probe = search_s
        while t_probe + 0.10 <= min(search_e, total_s):
            i0 = int(round(t_probe * sr))
            seg = samples[i0 : i0 + win]
            if len(seg) > 0:
                rms = float(np.sqrt(np.mean(seg * seg)))
                if rms < best_rms:
                    best_rms = rms
                    best_t = t_probe + 0.05
            t_probe += 0.08
        out.append((cur, best_t))
        cur = best_t
    return out


class MeetingDiarizationASRUI(ModelUI):
    title = "多人会议说话人分离 + 日语/中文高精度语音识别"
    description = (
        "三模型协同管线：① Pyannote 3.0 说话人切分 → ② NeMo TitaNet (多语种/日语推荐) 或 CAM++ (中文) 声纹聚类 → "
        "③ 自动前后 Padding + 静音缓冲后，按所选语言调用 Whisper / SenseVoice / Paraformer 高精度转写。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput("audio", label="会议录音", sample_rate=16000, tooltip="支持导入 .wav/.mp3/.m4a/.mp4 等音视频文件，或直接麦克风录音；可在波形上左键拖选局部片段单独处理"),
            Select("language", label="识别语言", options=["中文 (zh)", "日语 (ja)"], default=0, tooltip="单选会议主要语言（中文或日语）"),
            Select(
                "asr_backend",
                label="识别引擎",
                options=[
                    "自动择优（日语优先 Whisper > SenseVoice；中文优先 Whisper/SenseVoice > Paraformer）",
                    "Whisper-Large-v3-Turbo（日语/中文最高精度）",
                    "Whisper-Small（日语/中文轻量高精度）",
                    "SenseVoice-Small（极速，中/日）",
                    "Paraformer（仅中文，本地已有）",
                    "仅做说话人分离（跳过语音转文字）",
                ],
                default=0,
                tooltip="日常中/日语会议推荐 SenseVoice-Small（速度快、无复读）；需要对比时可切换 Whisper",
            ),
            SteppedSlider("num_speakers", label="参会人数", min_val=0, max_val=12, default=0, step=1, is_int=True, tooltip="0 = 自动估计；如果明确知道实际人数（如 2 人对话），填准确数字分离效果最稳"),
            Checkbox("anti_outlier", label="抗杂音离群保护", default=True, tooltip="长录音指定人数时多分配 1 个离群槽位吸收挂断音/提示音/杂音，防止把两个真人挤成同一说话人"),
            SteppedSlider("cluster_thresh", label="聚类阈值", min_val=0.20, max_val=0.95, default=0.70, step=0.05, tooltip="仅在参会人数为 0 时生效；数值越大越容易合并，越小分得越细（推荐 0.65~0.75）"),
            SteppedSlider("min_dur_on", label="最短发言 (秒)", min_val=0.10, max_val=2.00, default=0.40, step=0.10, tooltip="过滤短于此时长的碎片段，适当调高可减少短应答干扰"),
            SteppedSlider("pad_sec", label="切片缓冲 (秒)", min_val=0.00, max_val=0.50, default=0.20, step=0.05, tooltip="每段发言前后额外保留的上下文时间，防止句首或句尾吞字"),
            SteppedSlider("merge_gap", label="合并间隔 (秒)", min_val=0.00, max_val=1.50, default=0.55, step=0.05, tooltip="同一说话人相邻两句停顿小于此值时自动合并为一段"),
            Checkbox("norm_audio", label="自动音量归一化", default=True, tooltip="放大较轻的说话声音，提升远场或轻声发言的识别率"),
            SteppedSlider("threads", label="推理线程数", min_val=1, max_val=16, default=4, step=1, is_int=True, tooltip="CPU 推理线程数，建议设为 4~8"),
            ModelPicker("seg_model", label="切分模型", default_key="pyannote_seg_3", tooltip="模型 1：Pyannote 3.0 说话人切分模型"),
            ModelPicker("emb_model", label="声纹模型", default_key="speaker_titanet", tooltip="模型 2：声纹提取模型（日语/多语种推荐 speaker_titanet，中文推荐 speaker_campplus）"),
            ModelPicker("whisper_turbo_model", label="Whisper-Turbo", default_key="whisper_turbo", tooltip="模型 3A：Whisper-Large-v3-Turbo（中/日）"),
            ModelPicker("whisper_small_model", label="Whisper-Small", default_key="whisper_small", tooltip="模型 3B：Whisper-Small 轻量版（中/日）"),
            ModelPicker("sv_model", label="SenseVoice", default_key="sensevoice_small", tooltip="模型 3C：SenseVoice-Small（中/日极速，推荐）"),
            ModelPicker("pf_model", label="Paraformer", default_key="paraformer_asr", tooltip="模型 3D：Paraformer 本地离线中文 ASR"),
        ]

    def build_outputs(self):
        return [
            TranscriptOutput("transcript", label="多人会议对话纪要（自动换行 · 点击任意一段播放对应语音）", height=480.0),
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

    def _get_whisper(self, ctx, model_path: str, lang_code: str, threads: int):
        import sherpa_onnx

        enc, dec, tok = _find_whisper_files(model_path)
        ck = f"wh|{enc}|{dec}|{lang_code}|{threads}"
        rec = ctx.get_cache(ck)
        if rec is None:
            rec = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=enc,
                decoder=dec,
                tokens=tok,
                language=lang_code,
                task="transcribe",
                num_threads=threads,
                provider="cpu",
            )
            ctx.set_cache(ck, rec)
        return rec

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
        sel_offset = float(aud.get("selection_start", 0.0)) if isinstance(aud, dict) else 0.0
        if samples is None or len(samples) < 1600:
            raise ValueError("请先导入一段会议音频/视频文件，或录制一段语音")

        # 1. Resolve diarization models (with smart fallback between TitaNet and CAM++)
        seg_entry = ctx.get_model(str(inputs["seg_model"]))
        emb_entry = ctx.get_model(str(inputs["emb_model"]))
        if emb_entry is None or not emb_entry.exists:
            # Fallback to the other speaker embedding model if installed
            alt_key = "speaker_campplus" if str(inputs["emb_model"]) != "speaker_campplus" else "speaker_titanet"
            alt = ctx.get_model(alt_key)
            if alt is not None and alt.exists:
                emb_entry = alt
        if seg_entry is None or not seg_entry.exists:
            raise FileNotFoundError("未找到说话人切分模型 (pyannote_seg_3)，请先前往「模型探索 (HF)」一键下载")
        if emb_entry is None or not emb_entry.exists:
            raise FileNotFoundError("未找到声纹提取模型，请先前往「模型探索 (HF)」一键下载「NeMo TitaNet-Small」或「3D-Speaker CAM++」")

        lang_str = str(inputs["language"])
        lang_code = "ja" if "ja" in lang_str or "日语" in lang_str else "zh"
        backend_str = str(inputs["asr_backend"])
        threads = int(inputs["threads"])
        num_spk = int(inputs["num_speakers"])
        anti_outlier = bool(inputs.get("anti_outlier", True))
        thresh = float(inputs["cluster_thresh"])
        min_on = float(inputs["min_dur_on"])
        pad_sec = float(inputs["pad_sec"])
        merge_gap = float(inputs["merge_gap"])
        norm_audio = bool(inputs["norm_audio"])

        # 2. Resolve ASR recognizer
        rec = None
        is_whisper = False
        if "仅做说话人分离" not in backend_str:
            wt = ctx.get_model(str(inputs["whisper_turbo_model"]))
            ws = ctx.get_model(str(inputs["whisper_small_model"]))
            sv = ctx.get_model(str(inputs["sv_model"]))
            pf = ctx.get_model(str(inputs["pf_model"]))

            if "Whisper-Large-v3-Turbo" in backend_str:
                if wt is None or not wt.exists:
                    raise FileNotFoundError("未找到 Whisper-Turbo 模型，请先前往「模型探索 (HF)」一键下载「Whisper-Large-v3-Turbo」")
                rec = self._get_whisper(ctx, wt.model_path, lang_code, threads)
                is_whisper = True
            elif "Whisper-Small" in backend_str:
                if ws is None or not ws.exists:
                    raise FileNotFoundError("未找到 Whisper-Small 模型，请先前往「模型探索 (HF)」一键下载「Whisper-Small」")
                rec = self._get_whisper(ctx, ws.model_path, lang_code, threads)
                is_whisper = True
            elif "SenseVoice-Small" in backend_str:
                if sv is None or not sv.exists:
                    raise FileNotFoundError("未找到 SenseVoice-Small 模型，请先前往「模型探索 (HF)」一键下载")
                rec = self._get_sensevoice(ctx, sv.model_path, lang_code, threads)
            elif "Paraformer" in backend_str and "自动" not in backend_str:
                if lang_code == "ja":
                    raise ValueError("Paraformer 仅支持中文；识别日语请选择 Whisper 或 SenseVoice")
                if pf is None or not pf.exists:
                    raise FileNotFoundError("未找到本地 Paraformer 中文模型")
                rec = self._get_paraformer(ctx, pf.model_path, threads)
            else:
                # Auto best available for selected language
                if lang_code == "ja":
                    if wt is not None and wt.exists:
                        rec = self._get_whisper(ctx, wt.model_path, "ja", threads)
                        is_whisper = True
                    elif ws is not None and ws.exists:
                        rec = self._get_whisper(ctx, ws.model_path, "ja", threads)
                        is_whisper = True
                    elif sv is not None and sv.exists:
                        rec = self._get_sensevoice(ctx, sv.model_path, "ja", threads)
                    else:
                        raise FileNotFoundError("识别日语需要 Whisper-Turbo / Whisper-Small 或 SenseVoice-Small，请前往「模型探索 (HF)」下载")
                else:
                    if wt is not None and wt.exists:
                        rec = self._get_whisper(ctx, wt.model_path, "zh", threads)
                        is_whisper = True
                    elif sv is not None and sv.exists:
                        rec = self._get_sensevoice(ctx, sv.model_path, "zh", threads)
                    elif ws is not None and ws.exists:
                        rec = self._get_whisper(ctx, ws.model_path, "zh", threads)
                        is_whisper = True
                    elif pf is not None and pf.exists:
                        rec = self._get_paraformer(ctx, pf.model_path, threads)
                    else:
                        raise FileNotFoundError("未找到可用的中文语音识别模型")

        # 3. Run speaker diarization
        work_samples = samples.astype(np.float32)
        if norm_audio:
            pk = float(np.max(np.abs(work_samples)))
            if 1e-4 < pk < 0.7:
                work_samples = work_samples * (0.85 / pk)

        audio_dur = len(work_samples) / float(max(1, sr))
        eff_num_spk = (num_spk + 1) if (num_spk >= 2 and anti_outlier and audio_dur > 60.0) else num_spk

        ctx.report_progress(0.05, "正在执行说话人分离...")
        sd = self._get_diarizer(ctx, seg_entry.model_path, emb_entry.model_path, eff_num_spk, thresh, min_on, threads)
        def _sd_cb(done_chunks: int, total_chunks: int) -> int:
            if ctx.is_cancelled:
                return 1
            if total_chunks > 0:
                ctx.report_progress(0.05 + 0.45 * (done_chunks / total_chunks), f"说话人分离 {done_chunks}/{total_chunks}")
            return 0
        raw_segs = list(sd.process(work_samples, callback=_sd_cb).sort_by_start_time())
        ctx.check_cancelled()

        if not raw_segs:
            return {"transcript": {"segments": [], "samples": work_samples, "sample_rate": sr}, "stats": []}

        # Filter tiny segments (<0.7s) that are completely nested inside a longer segment (prevents duplicate ASR)
        raw_list = [{"speaker": int(seg.speaker), "start": float(seg.start), "end": float(seg.end)} for seg in raw_segs]

        # If anti-outlier extra cluster slot was used, prune tiny noise/beep outlier clusters
        if eff_num_spk > num_spk:
            dur_by_spk: dict[int, float] = defaultdict(float)
            cnt_by_spk: dict[int, int] = defaultdict(int)
            for r in raw_list:
                dur_by_spk[r["speaker"]] += max(0.0, r["end"] - r["start"])
                cnt_by_spk[r["speaker"]] += 1
            if len(dur_by_spk) > num_spk:
                total_d = sum(dur_by_spk.values()) or 1e-6
                ranked = sorted(dur_by_spk.keys(), key=lambda s: dur_by_spk[s], reverse=True)
                keep_spks = set(ranked[:num_spk])
                for extra_spk in ranked[num_spk:]:
                    # Only keep an extra cluster if it has substantial real speech (>= 8% duration & >= 4 segments)
                    if dur_by_spk[extra_spk] / total_d >= 0.08 and cnt_by_spk[extra_spk] >= 4:
                        keep_spks.add(extra_spk)
                raw_list = [r for r in raw_list if r["speaker"] in keep_spks]

        # Remap speaker IDs in order of first appearance so 说话人 A is always the first speaker
        spk_remap: dict[int, int] = {}
        for r in raw_list:
            old_id = r["speaker"]
            if old_id not in spk_remap:
                spk_remap[old_id] = len(spk_remap)
            r["speaker"] = spk_remap[old_id]

        cleaned: list[dict] = []
        for idx_r, cur_r in enumerate(raw_list):
            dur_r = cur_r["end"] - cur_r["start"]
            if dur_r < 0.70:
                nested = any(
                    i != idx_r and o["start"] <= cur_r["start"] + 0.05 and o["end"] >= cur_r["end"] - 0.05 and (o["end"] - o["start"]) > dur_r * 2.0
                    for i, o in enumerate(raw_list)
                )
                if nested:
                    continue
            cleaned.append(cur_r)

        # Merge short pauses from the same speaker (capped at 22s for Whisper 30s window safety)
        merged: list[dict] = []
        for seg in cleaned:
            s_t, e_t, spk = seg["start"], seg["end"], seg["speaker"]
            if merged and merged[-1]["speaker"] == spk and (s_t - merged[-1]["end"]) <= merge_gap and (e_t - merged[-1]["start"]) <= 22.0:
                merged[-1]["end"] = max(merged[-1]["end"], e_t)
            else:
                merged.append({"speaker": spk, "start": s_t, "end": e_t})

        # Split any single long segment > 22s at quiet energy valleys so Whisper NEVER drops text past 30s
        final_segs: list[dict] = []
        for seg in merged:
            for sub_s, sub_e in _split_long_segment(work_samples, sr, seg["start"], seg["end"], max_sec=22.0):
                final_segs.append({"speaker": seg["speaker"], "start": sub_s, "end": sub_e})

        # 4. Run ASR on each segment with context padding + silence buffer
        transcript_segs: list[dict] = []
        spk_dur: dict[int, float] = defaultdict(float)
        spk_cnt: dict[int, int] = defaultdict(int)
        total_len = len(work_samples)
        sil_pad = np.zeros(int(round(0.15 * sr)), dtype=np.float32)

        total_segs = max(1, len(final_segs))
        for seg_i, seg in enumerate(final_segs):
            ctx.check_cancelled()
            ctx.report_progress(0.50 + 0.48 * (seg_i / total_segs), f"语音识别 {seg_i + 1}/{total_segs}")
            spk = seg["speaker"]
            s_t, e_t = seg["start"], seg["end"]
            dur = max(0.0, e_t - s_t)
            spk_dur[spk] += dur
            spk_cnt[spk] += 1

            text = "(仅说话人分离)"
            if rec is not None:
                # Clamp context padding so it does not bleed into an adjacent different speaker's utterance
                left_t = max(0.0, s_t - pad_sec)
                right_t = min(total_len / float(max(1, sr)), e_t + pad_sec)
                if seg_i > 0 and final_segs[seg_i - 1]["speaker"] != spk:
                    left_t = max(left_t, min(s_t, final_segs[seg_i - 1]["end"]))
                if seg_i + 1 < total_segs and final_segs[seg_i + 1]["speaker"] != spk:
                    right_t = min(right_t, max(e_t, final_segs[seg_i + 1]["start"]))
                i0 = max(0, min(total_len, int(round(left_t * sr))))
                i1 = max(i0, min(total_len, int(round(right_t * sr))))
                chunk = work_samples[i0:i1]
                if len(chunk) >= 800:
                    if norm_audio:
                        cpk = float(np.max(np.abs(chunk)))
                        if 1e-4 < cpk < 0.65:
                            chunk = chunk * (0.85 / cpk)
                    padded = chunk if is_whisper else np.concatenate([sil_pad, chunk, sil_pad])
                    st = rec.create_stream()
                    if is_whisper and hasattr(st, "set_option"):
                        st.set_option("max_tokens_per_second", "10")
                        st.set_option("max_context_tokens", "224")
                    st.accept_waveform(sr, padded)
                    rec.decode_stream(st)
                    raw_txt = (st.result.text or "").strip()
                    if is_whisper:
                        raw_txt = _strip_repetition_loop(raw_txt)
                    text = raw_txt or "(无有效语音)"
                else:
                    text = "(片段过短)"

            disp_s = sel_offset + s_t
            disp_e = sel_offset + e_t
            lbl = _speaker_label(spk)
            transcript_segs.append({
                "speaker": lbl,
                "start": disp_s,
                "end": disp_e,
                "rel_start": max(0.0, s_t - 0.08),
                "rel_end": min(total_len / float(max(1, sr)), e_t + 0.08),
                "text": text,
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
            "transcript": {
                "segments": transcript_segs,
                "samples": work_samples,
                "sample_rate": sr,
            },
            "stats": stat_rows,
        }
