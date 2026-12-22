"""Supertonic-3 极速商业级英文/多语 TTS (31 语 · 纯 ONNX) 专属 UI."""

from __future__ import annotations

import os
import time

import numpy as np

from ui_sdk import (
    AudioOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    Select,
    SteppedSlider,
)

_LANG_OPTIONS = [
    ("en", "英语 (English)"),
    ("ja", "日语 (Japanese)"),
    ("ko", "韩语 (Korean)"),
    ("na", "自动识别 (Auto)"),
    ("fr", "法语 (French)"),
    ("de", "德语 (German)"),
    ("es", "西班牙语 (Spanish)"),
    ("pt", "葡萄牙语 (Portuguese)"),
    ("it", "意大利语 (Italian)"),
    ("ru", "俄语 (Russian)"),
    ("vi", "越南语 (Vietnamese)"),
]

_VOICE_OPTIONS = [
    ("F1", "F1 (女声 · 清亮自然)"),
    ("F2", "F2 (女声 · 温柔舒缓)"),
    ("F3", "F3 (女声 · 活力明快)"),
    ("F4", "F4 (女声 · 知性播报)"),
    ("F5", "F5 (女声 · 沉稳叙事)"),
    ("M1", "M1 (男声 · 磁性自然)"),
    ("M2", "M2 (男声 · 沉稳播音)"),
    ("M3", "M3 (男声 · 青年阳光)"),
    ("M4", "M4 (男声 · 温和讲述)"),
    ("M5", "M5 (男声 · 低沉厚重)"),
]


def _resolve_supertonic_root(model_dir: str) -> str:
    """Resolve the Supertonic root folder containing both onnx/ and voice_styles/."""
    cand = model_dir
    if os.path.basename(cand).lower() == "onnx":
        parent = os.path.dirname(cand)
        if os.path.isdir(os.path.join(parent, "onnx")):
            return parent
    if os.path.isdir(os.path.join(cand, "onnx")):
        return cand
    return cand


class Supertonic3TtsUI(ModelUI):
    title = "Supertonic-3 极速商业级英文/多语 TTS (ONNX)"
    description = (
        "Supertone 最新 99M 纯 ONNX 多语种语音合成（支持英语、日语、韩语等 31 语），"
        "内置 10 种男女音色，支持 <laugh>、<breath>、<sigh> 表情标签，速度极快、拟真度极高。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            MultilineTextInput(
                "text",
                label="合成文本",
                default=(
                    "A gentle breeze moved through the open window while everyone listened to the story. "
                    "<breath> Supertonic runs completely offline on your computer at lightning speed, "
                    "delivering crisp, natural human speech."
                ),
                height=135.0,
                tooltip="输入英文或其它支持语种的文本（支持 <laugh>、<breath>、<sigh> 表情标签；支持自动换行与拖动底部调高）",
            ),
            Select(
                "language",
                label="目标语种",
                options=[label for _, label in _LANG_OPTIONS],
                default=0,
                tooltip="Supertonic-3 支持 31 种语言（含英文、日语、韩语等；不含中文，中文请用 F5-TTS 或 Matcha-TTS）",
            ),
            Select(
                "voice",
                label="预设音色",
                options=[label for _, label in _VOICE_OPTIONS],
                default=0,
                tooltip="选择 10 种内置高质量男女声（F1~F5 女声，M1~M5 男声）",
            ),
            SteppedSlider(
                "steps",
                label="去噪步数",
                min_val=5,
                max_val=12,
                default=8,
                step=1,
                is_int=True,
                tooltip="流匹配步数：5 步极速，8 步均衡推荐，10~12 步音质最细腻",
            ),
            SteppedSlider(
                "speed",
                label="语速倍率",
                min_val=0.70,
                max_val=1.80,
                default=1.05,
                step=0.05,
                tooltip="大于 1.0 加快语速，小于 1.0 放慢语速",
            ),
            SteppedSlider(
                "silence_sec",
                label="句间停顿 (秒)",
                min_val=0.05,
                max_val=1.00,
                default=0.25,
                step=0.05,
                tooltip="长文本自动分段时，段与段之间的静音停顿时长",
            ),
            SteppedSlider(
                "threads",
                label="推理线程数",
                min_val=1,
                max_val=16,
                default=4,
                step=1,
                is_int=True,
                tooltip="ONNX CPU 推理线程数（Supertonic 针对 CPU 深度优化，4 线程即可极速）",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="合成语音输出（可缩放选区播放 · 保存 WAV / MP3）"),
            JsonOutput("info", label="Supertonic-3 合成统计", height=115.0),
        ]

    def _get_engine(self, ctx, threads: int):
        from supertonic import TTS

        root_dir = _resolve_supertonic_root(ctx.model_dir)
        onnx_dir = os.path.join(root_dir, "onnx")
        for fn in ("duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx", "vocoder.onnx", "tts.json", "unicode_indexer.json"):
            if not os.path.isfile(os.path.join(onnx_dir, fn)):
                raise FileNotFoundError(f"Supertonic-3 目录缺少文件 (onnx/{fn}): {root_dir}")

        ck = f"supertonic3|{root_dir}|{threads}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        tts = TTS(
            model="supertonic-3",
            model_dir=root_dir,
            auto_download=False,
            intra_op_num_threads=int(threads),
        )
        ctx.set_cache(ck, tts)
        return tts

    def run(self, ctx, inputs):
        text = str(inputs["text"] or "").strip()
        if not text:
            raise ValueError("请输入要合成的文本")

        lang_label = str(inputs["language"])
        lang_code = next((code for code, lbl in _LANG_OPTIONS if lbl == lang_label), "en")

        voice_label = str(inputs["voice"])
        voice_name = next((code for code, lbl in _VOICE_OPTIONS if lbl == voice_label), "F1")

        steps = int(inputs["steps"])
        speed = float(inputs["speed"])
        silence_sec = float(inputs["silence_sec"])
        threads = int(inputs["threads"])

        ctx.report_progress(0.10, "正在加载 Supertonic-3 ONNX 模型...")
        tts = self._get_engine(ctx, threads)
        ctx.check_cancelled()

        style = tts.get_voice_style(voice_name)
        ctx.report_progress(0.35, f"正在合成 {lang_code} 语音 (音色 {voice_name}, {steps} 步)...")
        t0 = time.perf_counter()
        wav, _dur = tts.synthesize(
            text=text,
            voice_style=style,
            total_steps=steps,
            speed=speed,
            silence_duration=silence_sec,
            lang=lang_code,
        )
        elapsed = time.perf_counter() - t0
        ctx.check_cancelled()

        samples = np.asarray(wav, dtype=np.float32).reshape(-1)
        sr = int(tts.sample_rate)
        dur = samples.size / float(sr)
        ctx.report_progress(1.0, f"合成完成 ({dur:.2f}s，耗时 {elapsed:.2f}s)")
        return {
            "audio": {"samples": samples, "sample_rate": sr},
            "info": {
                "模型": "Supertonic-3 (99M Pure ONNX)",
                "语种": lang_label,
                "音色": voice_label,
                "采样率": f"{sr} Hz",
                "去噪步数": steps,
                "音频时长": f"{dur:.2f}s",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.3f})",
            },
        }
