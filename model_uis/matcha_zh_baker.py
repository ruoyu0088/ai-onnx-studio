"""Matcha-TTS 中文标准女声 Baker 22kHz 专属 UI (sherpa-onnx)."""

from __future__ import annotations

import os
import time

import numpy as np

from ui_sdk import (
    AudioOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    SteppedSlider,
)


def _find_file(root: str, candidates: list[str]) -> str:
    """Search root and its immediate/nested subdirectories for the first matching file."""
    search_roots = [root]
    parent = os.path.dirname(root)
    if parent and os.path.isdir(parent) and os.path.basename(parent) != "models":
        search_roots.append(parent)
    for base in search_roots:
        for name in candidates:
            p = os.path.join(base, name)
            if os.path.isfile(p):
                return p
        for dirpath, _dirnames, filenames in os.walk(base):
            for name in candidates:
                if name in filenames:
                    return os.path.join(dirpath, name)
    return ""


def _find_dir(root: str, dirname: str) -> str:
    for dirpath, dirnames, _ in os.walk(root):
        if dirname in dirnames:
            return os.path.join(dirpath, dirname)
    return ""


class MatchaZhBakerUI(ModelUI):
    title = "Matcha-TTS 中文标准女声 Baker 22kHz (ONNX)"
    description = (
        "基于流匹配 (Matcha-TTS) + Vocos 22kHz 声码器的标准普通话女声语音合成，"
        "声调准确、断句自然、自带数字/日期/电话正则化，CPU 下即可极速流畅合成。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            MultilineTextInput(
                "text",
                label="中文文本",
                default=(
                    "欢迎使用 Matcha-TTS 中文语音合成模型。今天是2026年12月22日，"
                    "它的普通话声调标准清晰，支持数字、日期和长段落流畅朗读，速度也非常快。"
                ),
                height=130.0,
                tooltip="输入要合成的中文文本（支持自动换行，拖动下方横条可调节高度）",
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
                "noise_scale",
                label="韵律变化",
                min_val=0.20,
                max_val=1.20,
                default=0.667,
                step=0.05,
                fmt="%.3f",
                tooltip="控制语音细节与随机自然度（推荐保持 0.65 ~ 0.70）",
            ),
            SteppedSlider(
                "threads",
                label="推理线程数",
                min_val=1,
                max_val=16,
                default=4,
                step=1,
                is_int=True,
                tooltip="ONNX CPU 推理线程数（Matcha 极轻量，4 线程即可跑满高速）",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="合成中文语音（22kHz · 可缩放选区播放 · 保存 WAV / MP3）"),
            JsonOutput("info", label="Matcha-TTS 合成统计", height=110.0),
        ]

    def _get_tts(self, ctx, noise_scale: float, threads: int):
        import sherpa_onnx

        model_dir = ctx.model_dir
        acoustic = ctx.model_path if os.path.isfile(ctx.model_path) else _find_file(model_dir, ["model-steps-3.onnx", "model-steps-6.onnx"])
        vocoder = _find_file(model_dir, ["vocos-22khz-univ.onnx", "vocos-16khz-univ.onnx", "hifigan_v2.onnx", "hifigan_v3.onnx"])
        lexicon = _find_file(model_dir, ["lexicon.txt"])
        tokens = _find_file(model_dir, ["tokens.txt"])

        if not acoustic or not os.path.isfile(acoustic):
            raise FileNotFoundError(f"未找到 Matcha 声学模型 (model-steps-3.onnx): {model_dir}")
        if not vocoder or not os.path.isfile(vocoder):
            raise FileNotFoundError(f"未找到 Vocos 声码器 (vocos-22khz-univ.onnx): {model_dir}")
        if not tokens or not os.path.isfile(tokens):
            raise FileNotFoundError(f"未找到 tokens.txt: {model_dir}")

        dict_dir = _find_dir(model_dir, "dict")
        # Collect optional Chinese text normalization rule FSTs (phone / date / number)
        fst_paths = []
        for fn in ("phone.fst", "date.fst", "number.fst"):
            fp = _find_file(model_dir, [fn])
            if fp:
                fst_paths.append(fp)
        rule_fsts = ",".join(fst_paths)

        ck = f"matcha_zh|{acoustic}|{vocoder}|{noise_scale:.3f}|{threads}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        matcha_cfg = sherpa_onnx.OfflineTtsMatchaModelConfig(
            acoustic_model=acoustic,
            vocoder=vocoder,
            lexicon=lexicon,
            tokens=tokens,
            dict_dir=dict_dir,
            noise_scale=float(noise_scale),
            length_scale=1.0,
        )
        tts_cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=matcha_cfg,
                num_threads=int(threads),
                provider="cpu",
                debug=False,
            ),
            rule_fsts=rule_fsts,
            max_num_sentences=1,
        )
        if not tts_cfg.validate():
            raise RuntimeError("Matcha-TTS 配置校验失败，请检查模型文件是否完整。")

        tts = sherpa_onnx.OfflineTts(tts_cfg)
        ctx.set_cache(ck, tts)
        return tts

    def run(self, ctx, inputs):
        text = str(inputs["text"] or "").strip()
        if not text:
            raise ValueError("请输入要合成的中文文本")

        speed = float(inputs["speed"])
        noise_scale = float(inputs["noise_scale"])
        threads = int(inputs["threads"])

        ctx.report_progress(0.10, "正在加载 Matcha-TTS 中文模型与 Vocos 声码器...")
        tts = self._get_tts(ctx, noise_scale, threads)
        ctx.check_cancelled()

        ctx.report_progress(0.35, "正在合成中文语音...")
        t0 = time.perf_counter()
        audio = tts.generate(text, sid=0, speed=speed)
        elapsed = time.perf_counter() - t0
        ctx.check_cancelled()

        samples = np.asarray(audio.samples, dtype=np.float32).reshape(-1)
        sr = int(audio.sample_rate)
        if samples.size == 0:
            raise RuntimeError("Matcha-TTS 输出为空，请检查输入文本是否包含有效中文字符。")

        dur = samples.size / float(sr)
        ctx.report_progress(1.0, f"合成完成 ({dur:.2f}s，耗时 {elapsed:.2f}s)")
        return {
            "audio": {"samples": samples, "sample_rate": sr},
            "info": {
                "模型": "Matcha-TTS Chinese Baker + Vocos 22kHz",
                "采样率": f"{sr} Hz",
                "音频时长": f"{dur:.2f}s",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.3f})",
                "语速倍率": f"{speed:.2f}x",
                "字符数": len(text),
            },
        }
