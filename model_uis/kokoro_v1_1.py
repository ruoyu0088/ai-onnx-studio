"""Kokoro-82M Multi-Lang v1.1 多语种多音色离线文字转语音专属 UI."""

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

# Representative voices in kokoro-multi-lang-v1_1 (0..102 total: 0..2 EN, 3..57 ZH female zf_*, 58..102 ZH male zm_*)
_VOICE_PRESETS: list[tuple[str, int | None]] = [
    ("中文女声 · 温柔自然 (zf_001 · #3)", 3),
    ("中文女声 · 清亮播音 (zf_008 · #10)", 10),
    ("中文女声 · 亲切知性 (zf_032 · #25)", 25),
    ("中文女声 · 甜美活泼 (zf_067 · #45)", 45),
    ("中文男声 · 沉稳磁性 (zm_009 · #58)", 58),
    ("中文男声 · 清晰朗读 (zm_025 · #70)", 70),
    ("中文男声 · 温和自然 (zm_050 · #85)", 85),
    ("美式英语女声 (af_maple · #0)", 0),
    ("美式英语女声 (af_sol · #1)", 1),
    ("英式英语女声 (bf_vale · #2)", 2),
    ("自定义音色编号 (使用下方滑块 0~102)", None),
]


def _find_kokoro_assets(model_dir: str) -> dict[str, str]:
    """Locate Kokoro v1.1 ONNX model, voices.bin, tokens, lexicons, dict_dir, espeak-ng-data, and rule_fsts."""
    model_path = os.path.join(model_dir, "model.onnx")
    voices_path = os.path.join(model_dir, "voices.bin")
    tokens_path = os.path.join(model_dir, "tokens.txt")
    for name, p in [("model.onnx", model_path), ("voices.bin", voices_path), ("tokens.txt", tokens_path)]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Kokoro 目录缺少必要文件 ({name}): {model_dir}")

    lex_files = [
        os.path.join(model_dir, fn)
        for fn in ("lexicon-us-en.txt", "lexicon-zh.txt")
        if os.path.isfile(os.path.join(model_dir, fn))
    ]
    data_dir = os.path.join(model_dir, "espeak-ng-data")
    dict_dir = os.path.join(model_dir, "dict")
    fst_files = [
        os.path.join(model_dir, fn)
        for fn in ("phone-zh.fst", "date-zh.fst", "number-zh.fst")
        if os.path.isfile(os.path.join(model_dir, fn))
    ]
    return {
        "model": model_path,
        "voices": voices_path,
        "tokens": tokens_path,
        "lexicon": ",".join(lex_files),
        "data_dir": data_dir if os.path.isdir(data_dir) else "",
        "dict_dir": dict_dir if os.path.isdir(dict_dir) else "",
        "rule_fsts": ",".join(fst_files),
    }


class KokoroMultiLangTTSUI(ModelUI):
    title = "Kokoro-82M Multi-Lang v1.1 多音色朗读"
    description = (
        "82M 轻量级高自然度离线文字转语音（TTS），内置 103 种中/英男女声预设音色，"
        "无需参考录音即可直接朗读中英文混合文本，支持语速调节与 WAV 导出。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            MultilineTextInput(
                "text",
                label="合成文本",
                default="欢迎使用 AI ONNX Studio！今天天气不错，我们可以离线合成自然流畅的中文和英文语音。Welcome to offline TTS!",
                height=130.0,
                tooltip="输入任意中文、英文或中英混合文本（支持多句自动分段合成）",
            ),
            Select(
                "voice_preset",
                label="预设音色",
                options=[lbl for lbl, _ in _VOICE_PRESETS],
                default=0,
                tooltip="快速选择常用中/英文男女声音色，或选择最后一项后通过「音色编号」探索全部 103 种音色",
            ),
            SteppedSlider(
                "sid",
                label="音色编号",
                min_val=0,
                max_val=102,
                default=3,
                step=1,
                is_int=True,
                tooltip="仅当「预设音色」选择最后一项「自定义音色编号」时生效（0~2 英语，3~57 中文女声，58~102 中文男声）",
            ),
            SteppedSlider(
                "speed",
                label="语速倍率",
                min_val=0.50,
                max_val=2.00,
                default=1.00,
                step=0.05,
                tooltip="大于 1.0 加快语速，小于 1.0 放慢语速",
            ),
            SteppedSlider(
                "threads",
                label="推理线程数",
                min_val=1,
                max_val=16,
                default=4,
                step=1,
                is_int=True,
                tooltip="CPU 推理线程数，推荐 4~8",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="合成语音输出（播放 / 停止 / 波形预览 / 保存 WAV）"),
            JsonOutput("info", label="语音合成信息", height=115.0),
        ]

    def _get_tts(self, ctx, assets: dict[str, str], threads: int):
        import sherpa_onnx

        ck = f"kokoro|{assets['model']}|{threads}"
        tts = ctx.get_cache(ck)
        if tts is not None:
            return tts

        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=assets["model"],
                    voices=assets["voices"],
                    tokens=assets["tokens"],
                    lexicon=assets["lexicon"],
                    data_dir=assets["data_dir"],
                    dict_dir=assets["dict_dir"],
                ),
                num_threads=threads,
                provider="cpu",
            ),
            rule_fsts=assets["rule_fsts"],
            max_num_sentences=1,
        )
        tts = sherpa_onnx.OfflineTts(cfg)
        ctx.set_cache(ck, tts)
        return tts

    def run(self, ctx, inputs):
        text = str(inputs["text"] or "").strip()
        if not text:
            raise ValueError("请先输入要合成的文本内容")

        preset_lbl = str(inputs["voice_preset"])
        sid = int(inputs["sid"])
        for lbl, preset_sid in _VOICE_PRESETS:
            if lbl == preset_lbl and preset_sid is not None:
                sid = preset_sid
                break

        speed = float(inputs["speed"])
        threads = int(inputs["threads"])

        ctx.report_progress(0.10, "正在加载 Kokoro v1.1 模型...")
        assets = _find_kokoro_assets(ctx.model_dir)
        tts = self._get_tts(ctx, assets, threads)
        ctx.check_cancelled()

        num_spk = int(getattr(tts, "num_speakers", 103) or 103)
        sid = max(0, min(num_spk - 1, sid))

        ctx.report_progress(0.20, f"正在合成语音 (音色 #{sid})...")
        t0 = time.perf_counter()

        def _cb(_samples, progress: float) -> int:
            if ctx.is_cancelled:
                return 0
            ctx.report_progress(0.20 + 0.78 * max(0.0, min(1.0, float(progress))), f"语音合成中 {progress * 100:.0f}%")
            return 1

        out_audio = tts.generate(text, sid=sid, speed=speed, callback=_cb)
        ctx.check_cancelled()
        elapsed = time.perf_counter() - t0

        wav = np.asarray(out_audio.samples, dtype=np.float32)
        out_sr = int(out_audio.sample_rate)
        dur = len(wav) / float(max(1, out_sr))

        return {
            "audio": (wav, out_sr),
            "info": {
                "使用音色": f"#{sid} ({preset_lbl})",
                "模型总音色数": num_spk,
                "合成音频时长": f"{dur:.2f}s",
                "采样率": f"{out_sr} Hz",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.2f})",
            },
        }
