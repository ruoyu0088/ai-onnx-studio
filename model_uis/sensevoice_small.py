"""SenseVoice-Small 离线中文/日语语音识别专属 UI."""

from __future__ import annotations

import os

from ui_sdk import (
    AudioInput,
    Checkbox,
    ModelUI,
    Select,
    SteppedSlider,
    TextOutput,
)


class SenseVoiceASRUI(ModelUI):
    title = "SenseVoice-Small 中文 / 日语语音识别"
    description = "高速离线语音识别模型，可指定识别中文或日语，支持音频/视频文件导入及麦克风直接录音，自动添加标点。"
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput("audio", label="语音输入", sample_rate=16000, tooltip="支持 .wav/.mp3/.m4a/.mp4 导入、麦克风录音与波形局部选区"),
            Select("language", label="识别语言", options=["中文 (zh)", "日语 (ja)", "自动检测 (auto)"], default=0, tooltip="指定识别语种或自动检测"),
            Checkbox("use_itn", label="标点与数字规范化", default=True, tooltip="自动添加标点并将口语数字转为阿拉伯数字 (ITN)"),
            SteppedSlider("threads", label="推理线程数", min_val=1, max_val=16, default=4, step=1, is_int=True, tooltip="CPU 推理线程数"),
        ]

    def build_outputs(self):
        return [
            TextOutput("text", label="识别结果文本", height=240.0),
        ]

    def run(self, ctx, inputs):
        aud = inputs["audio"]
        samples = aud.get("samples") if isinstance(aud, dict) else None
        sr = int(aud.get("sample_rate", 16000)) if isinstance(aud, dict) else 16000
        if samples is None or len(samples) < 400:
            raise ValueError("请先录制一段语音，或选择一个音频/视频文件")

        import sherpa_onnx

        tokens_path = ctx.path_in_dir("tokens.txt")
        if not os.path.isfile(tokens_path):
            raise FileNotFoundError(f"同目录下未找到 tokens.txt: {tokens_path}")

        lang_s = str(inputs["language"])
        lang = "ja" if "ja" in lang_s else ("zh" if "zh" in lang_s else "auto")
        use_itn = bool(inputs["use_itn"])
        threads = int(inputs["threads"])

        ck = f"sv_{lang}_{use_itn}_{threads}"
        rec = ctx.get_cache(ck)
        if rec is None:
            rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=ctx.model_path,
                tokens=tokens_path,
                num_threads=threads,
                sample_rate=sr,
                language=lang,
                use_itn=use_itn,
                provider="cpu",
            )
            ctx.set_cache(ck, rec)

        stream = rec.create_stream()
        stream.accept_waveform(sr, samples)
        rec.decode_stream(stream)
        text = (stream.result.text or "").strip()
        return {"text": text or "(未识别到有效语音)"}
