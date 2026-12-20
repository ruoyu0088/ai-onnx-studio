"""ZipVoice Distill 中/英双语零样本声音克隆专属 UI."""

from __future__ import annotations

import os
import time

import numpy as np

from ui_sdk import (
    AudioInput,
    AudioOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    SteppedSlider,
    TextInput,
)


def _find_zipvoice_assets(model_dir: str) -> dict[str, str]:
    """Locate ZipVoice encoder, decoder, vocoder, tokens, lexicon, and espeak-ng-data."""
    files = sorted(os.listdir(model_dir)) if os.path.isdir(model_dir) else []
    enc = ""
    dec = ""
    voc = ""
    tok = ""
    lex = ""
    for fn in files:
        low = fn.lower()
        full = os.path.join(model_dir, fn)
        if not os.path.isfile(full):
            continue
        if low.endswith(".onnx"):
            if "vocos" in low or "vocoder" in low:
                voc = full
            elif "encoder" in low:
                if not enc or "int8" in low:
                    enc = full
            elif "decoder" in low:
                if not dec or "int8" in low:
                    dec = full
        elif low == "tokens.txt":
            tok = full
        elif low in ("pinyin.raw", "lexicon.txt"):
            lex = full

    data_dir = os.path.join(model_dir, "espeak-ng-data")
    if not os.path.isdir(data_dir):
        data_dir = ""

    missing = [k for k, v in [("encoder", enc), ("decoder", dec), ("vocoder", voc), ("tokens.txt", tok)] if not v]
    if missing:
        raise FileNotFoundError(f"ZipVoice 目录缺少必要文件 ({', '.join(missing)}): {model_dir}")
    return {
        "encoder": enc,
        "decoder": dec,
        "vocoder": voc,
        "tokens": tok,
        "lexicon": lex,
        "data_dir": data_dir,
    }


def _resample_1d(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(samples) < 2:
        return samples.astype(np.float32)
    n_out = max(1, int(round(len(samples) * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(samples), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, samples.astype(np.float64)).astype(np.float32)


class ZipVoiceZeroShotUI(ModelUI):
    title = "ZipVoice Distill 中/英零样本声音克隆"
    description = (
        "提供 3~10 秒目标人声样本（支持录音或从音视频拖选片段），即可零样本克隆该人音色朗读任意中/英文文本。"
        "若「参考文本」留空，将自动调用本地 SenseVoice / Paraformer 识别参考人声内容。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput(
                "prompt_audio",
                label="参考人声",
                sample_rate=24000,
                tooltip="导入音频/视频或直接麦克风录音；建议在波形上拖选 3~10 秒清晰、无背景音乐的单人语音",
            ),
            TextInput(
                "prompt_text",
                label="参考文本",
                default="",
                tooltip="参考人声里说的话（越准确克隆越像）；留空则自动调用本地 SenseVoice / Paraformer 识别",
            ),
            MultilineTextInput(
                "target_text",
                label="合成文本",
                default="你好，这是一段通过本地 ONNX 零样本声音克隆模型生成的语音测试。Hello, this is a zero-shot voice cloning test.",
                height=110.0,
                tooltip="输入想让目标人声说出的中文或英文台词",
            ),
            SteppedSlider(
                "speed",
                label="语速倍率",
                min_val=0.60,
                max_val=1.60,
                default=1.00,
                step=0.05,
                tooltip="大于 1.0 加快语速，小于 1.0 放慢语速",
            ),
            SteppedSlider(
                "num_steps",
                label="采样步数",
                min_val=2,
                max_val=12,
                default=4,
                step=1,
                is_int=True,
                tooltip="蒸馏版默认 4 步即可获得自然音色；提高到 6~8 步细节更好但耗时略增",
            ),
            SteppedSlider(
                "guidance_scale",
                label="引导强度",
                min_val=0.5,
                max_val=3.0,
                default=1.0,
                step=0.1,
                tooltip="Flow-Matching 引导系数，蒸馏版推荐保持 1.0",
            ),
            SteppedSlider(
                "threads",
                label="推理线程数",
                min_val=1,
                max_val=16,
                default=4,
                step=1,
                is_int=True,
                tooltip="CPU 推理线程数，推荐设为 4~8",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="克隆语音输出（播放 / 停止 / 波形预览 / 保存 WAV）"),
            JsonOutput("info", label="声音克隆合成信息", height=130.0),
        ]

    def _get_tts(self, ctx, assets: dict[str, str], guidance: float, threads: int):
        import sherpa_onnx

        ck = f"zipvoice|{assets['encoder']}|{assets['decoder']}|{assets['vocoder']}|{guidance:.2f}|{threads}"
        tts = ctx.get_cache(ck)
        if tts is not None:
            return tts

        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                zipvoice=sherpa_onnx.OfflineTtsZipvoiceModelConfig(
                    tokens=assets["tokens"],
                    encoder=assets["encoder"],
                    decoder=assets["decoder"],
                    vocoder=assets["vocoder"],
                    data_dir=assets["data_dir"],
                    lexicon=assets["lexicon"],
                    guidance_scale=guidance,
                ),
                num_threads=threads,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        tts = sherpa_onnx.OfflineTts(cfg)
        ctx.set_cache(ck, tts)
        return tts

    def _auto_transcribe_prompt(self, ctx, samples: np.ndarray, sr: int, threads: int) -> tuple[str, str]:
        """Use local SenseVoice or Paraformer to transcribe reference audio if prompt_text is blank."""
        import sherpa_onnx

        wav16 = _resample_1d(samples, sr, 16000)
        sv = ctx.get_model("sensevoice_small")
        if sv is not None and sv.exists:
            tok = os.path.join(os.path.dirname(sv.model_path), "tokens.txt")
            if os.path.isfile(tok):
                ck = f"zv_sv|{sv.model_path}|{threads}"
                rec = ctx.get_cache(ck)
                if rec is None:
                    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                        model=sv.model_path,
                        tokens=tok,
                        num_threads=threads,
                        sample_rate=16000,
                        language="auto",
                        use_itn=True,
                        provider="cpu",
                    )
                    ctx.set_cache(ck, rec)
                st = rec.create_stream()
                st.accept_waveform(16000, wav16)
                rec.decode_stream(st)
                txt = (st.result.text or "").strip()
                if txt:
                    return txt, "SenseVoice-Small 自动识别"

        pf = ctx.get_model("paraformer_asr")
        if pf is not None and pf.exists:
            tok = os.path.join(os.path.dirname(pf.model_path), "tokens.txt")
            if os.path.isfile(tok):
                ck = f"zv_pf|{pf.model_path}|{threads}"
                rec = ctx.get_cache(ck)
                if rec is None:
                    rec = sherpa_onnx.OfflineRecognizer.from_paraformer(
                        paraformer=pf.model_path,
                        tokens=tok,
                        num_threads=threads,
                        sample_rate=16000,
                        provider="cpu",
                    )
                    ctx.set_cache(ck, rec)
                st = rec.create_stream()
                st.accept_waveform(16000, wav16)
                rec.decode_stream(st)
                txt = (st.result.text or "").strip()
                if txt:
                    return txt, "Paraformer 自动识别"

        raise ValueError("「参考文本」为空，且本地未找到可用的自动识别模型，请手动填写参考人声对应的文字")

    def run(self, ctx, inputs):
        aud = inputs["prompt_audio"]
        prompt_samples = aud.get("samples") if isinstance(aud, dict) else None
        prompt_sr = int(aud.get("sample_rate", 24000)) if isinstance(aud, dict) else 24000
        if prompt_samples is None or len(prompt_samples) < int(0.5 * prompt_sr):
            raise ValueError("请先导入或录制一段 3~10 秒的参考人声（也可在波形上拖选一段干净人声）")

        target_text = str(inputs["target_text"] or "").strip()
        if not target_text:
            raise ValueError("请先输入要合成的文本内容")

        speed = float(inputs["speed"])
        num_steps = int(inputs["num_steps"])
        guidance = float(inputs["guidance_scale"])
        threads = int(inputs["threads"])
        prompt_text = str(inputs["prompt_text"] or "").strip()
        prompt_src = "手动输入"

        # Clamp reference audio to at most 15 seconds to keep flow-matching fast and clean
        max_prompt_len = int(15.0 * prompt_sr)
        if len(prompt_samples) > max_prompt_len:
            prompt_samples = prompt_samples[:max_prompt_len]
        prompt_samples = np.asarray(prompt_samples, dtype=np.float32)

        if not prompt_text:
            ctx.report_progress(0.10, "正在自动识别参考人声文本...")
            prompt_text, prompt_src = self._auto_transcribe_prompt(ctx, prompt_samples, prompt_sr, threads)
            ctx.check_cancelled()

        ctx.report_progress(0.25, "正在加载 ZipVoice 模型...")
        assets = _find_zipvoice_assets(ctx.model_dir)
        tts = self._get_tts(ctx, assets, guidance, threads)
        ctx.check_cancelled()

        ctx.report_progress(0.35, "正在进行零样本声音克隆合成...")
        t0 = time.perf_counter()

        def _cb(_samples, progress: float) -> int:
            if ctx.is_cancelled:
                return 0
            ctx.report_progress(0.35 + 0.63 * max(0.0, min(1.0, float(progress))), f"声音克隆合成中 {progress * 100:.0f}%")
            return 1

        out_audio = tts.generate(
            target_text,
            prompt_text=prompt_text,
            prompt_samples=prompt_samples.tolist(),
            sample_rate=prompt_sr,
            speed=speed,
            num_steps=num_steps,
            callback=_cb,
        )
        ctx.check_cancelled()
        elapsed = time.perf_counter() - t0

        wav = np.asarray(out_audio.samples, dtype=np.float32)
        out_sr = int(out_audio.sample_rate)
        dur = len(wav) / float(max(1, out_sr))

        return {
            "audio": (wav, out_sr),
            "info": {
                "参考人声时长": f"{len(prompt_samples) / float(max(1, prompt_sr)):.2f}s",
                "参考文本来源": prompt_src,
                "参考文本": prompt_text,
                "合成音频时长": f"{dur:.2f}s",
                "采样率": f"{out_sr} Hz",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.2f})",
                "采样步数": num_steps,
            },
        }
