"""Whisper-Large-v3-Turbo 高精度日语/中文语音识别专属 UI."""

from __future__ import annotations

import os
import re

import numpy as np

from ui_sdk import AudioInput, ModelUI, Select, SteppedSlider, TextOutput


def _find_whisper_files(model_path: str) -> tuple[str, str, str]:
    d = os.path.dirname(model_path)
    enc = model_path if "encoder" in os.path.basename(model_path).lower() else ""
    dec = ""
    tok = ""
    for fn in sorted(os.listdir(d)):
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


class WhisperTurboASRUI(ModelUI):
    title = "Whisper-Large-v3-Turbo 日语 / 中文高精度语音识别"
    description = "OpenAI Whisper Large v3 Turbo ONNX 量化版，对日语自然对话与中文均有极高识别准确率。"
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput("audio", label="语音输入", sample_rate=16000, tooltip="支持波形框选局部片段、音视频文件导入或麦克风录音"),
            Select("language", label="识别语言", options=["日语 (ja)", "中文 (zh)", "英文 (en)", "自动检测"], default=0, tooltip="指定目标识别语言"),
            SteppedSlider("threads", label="推理线程数", min_val=1, max_val=16, default=4, step=1, is_int=True, tooltip="CPU 推理线程数"),
        ]

    def build_outputs(self):
        return [
            TextOutput("text", label="识别结果文本", height=280.0),
        ]

    def run(self, ctx, inputs):
        aud = inputs["audio"]
        samples = aud.get("samples") if isinstance(aud, dict) else None
        sr = int(aud.get("sample_rate", 16000)) if isinstance(aud, dict) else 16000
        if samples is None or len(samples) < 400:
            raise ValueError("请先录制一段语音，或选择一个音频/视频文件")

        import sherpa_onnx

        lang_s = str(inputs["language"])
        lang = "ja" if "ja" in lang_s else ("zh" if "zh" in lang_s else ("en" if "en" in lang_s else ""))
        threads = int(inputs["threads"])
        enc, dec, tok = _find_whisper_files(ctx.model_path)

        ck = f"wt_{enc}_{lang}_{threads}"
        rec = ctx.get_cache(ck)
        if rec is None:
            rec = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=enc,
                decoder=dec,
                tokens=tok,
                language=lang,
                task="transcribe",
                num_threads=threads,
                provider="cpu",
            )
            ctx.set_cache(ck, rec)

        chunk = samples.astype(np.float32)
        stream = rec.create_stream()
        if hasattr(stream, "set_option"):
            stream.set_option("max_tokens_per_second", "10")
            stream.set_option("max_context_tokens", "224")
        stream.accept_waveform(sr, chunk)
        rec.decode_stream(stream)
        text = (stream.result.text or "").strip()
        text = re.sub(r"(.{2,40}?)\1{2,}", r"\1", text)
        text = re.sub(r"(.{3,30}?)\1+$", r"\1", text).strip()
        return {"text": text or "(未识别到有效语音)"}
