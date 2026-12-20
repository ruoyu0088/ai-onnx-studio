"""Paraformer 离线中英文语音识别专属 UI (示范脚本)."""

from __future__ import annotations

import os

from ui_sdk import (
    AudioInput,
    ModelUI,
    SteppedSlider,
    SubtitleOutput,
    TextOutput,
)


class ParaformerASRUI(ModelUI):
    title = "Paraformer 离线中英文语音识别"
    description = "基于 sherpa-onnx，支持直接麦克风录音或导入 WAV/PCM 音频，输出完整文本与词级时间戳。"
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput("audio", label="语音输入", sample_rate=16000, tooltip="支持导入音视频文件、麦克风录音及波形局部框选"),
            SteppedSlider("threads", label="推理线程数", min_val=1, max_val=16, default=4, step=1, is_int=True, tooltip="CPU 推理线程数"),
            SteppedSlider("max_chars", label="每行字数", min_val=6, max_val=36, default=16, step=2, is_int=True, tooltip="字幕自动换行切分时的每行最大字符数"),
        ]

    def build_outputs(self):
        return [
            TextOutput("text", label="完整识别文本", height=120.0),
            SubtitleOutput("subtitles", label="分段时间戳字幕", height=220.0),
        ]

    def run(self, ctx, inputs):
        aud = inputs["audio"]
        samples = aud.get("samples") if isinstance(aud, dict) else None
        sr = int(aud.get("sample_rate", 16000)) if isinstance(aud, dict) else 16000
        if samples is None or len(samples) < 400:
            raise ValueError("请先录制一段语音，或选择一个 .wav / .pcm 音频文件")

        import sherpa_onnx

        threads = int(inputs["threads"])
        max_chars = int(inputs["max_chars"])
        tokens_path = ctx.path_in_dir("tokens.txt")
        if not os.path.isfile(tokens_path):
            raise FileNotFoundError(f"同目录下未找到 tokens.txt: {tokens_path}")

        cache_key = f"paraformer_{threads}"
        rec = ctx.get_cache(cache_key)
        if rec is None:
            rec = sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=ctx.model_path,
                tokens=tokens_path,
                num_threads=threads,
                sample_rate=sr,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )
            ctx.set_cache(cache_key, rec)

        stream = rec.create_stream()
        stream.accept_waveform(sr, samples)
        rec.decode_stream(stream)
        res = stream.result
        full_text = (res.text or "").strip()

        tokens = list(getattr(res, "tokens", []) or [])
        timestamps = list(getattr(res, "timestamps", []) or [])
        subs = []
        if tokens and len(tokens) == len(timestamps):
            buf = []
            seg_s = -1.0
            last_t = 0.0
            for tok, ts in zip(tokens, timestamps):
                if not tok or not tok.strip():
                    continue
                t = float(ts)
                if buf and ((t - last_t) > 0.45 or len("".join(buf)) >= max_chars):
                    subs.append({"start": max(0.0, seg_s), "end": last_t + 0.25, "text": "".join(buf).strip()})
                    buf.clear()
                    seg_s = -1.0
                if seg_s < 0:
                    seg_s = max(0.0, t - 0.05)
                buf.append(tok)
                last_t = t
            if buf and seg_s >= 0:
                subs.append({"start": max(0.0, seg_s), "end": last_t + 0.30, "text": "".join(buf).strip()})
        elif full_text:
            subs.append({"start": 0.0, "end": len(samples) / max(1, sr), "text": full_text})

        return {"text": full_text or "(未识别到有效语音)", "subtitles": subs}
