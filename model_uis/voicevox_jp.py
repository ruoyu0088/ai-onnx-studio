"""VOICEVOX 日语标准离线配音专属 UI (voicevox_core 0.17 + OpenJTalk)."""

from __future__ import annotations

import io
import os
import re
import time
import wave

import numpy as np

from ui_sdk import (
    AudioOutput,
    Checkbox,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    Select,
    SteppedSlider,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\n])")
_STYLE_ID_RE = re.compile(r"\[ID:(\d+)\]\s*$")

# Fallback presets matching 0.vvm + 3.vvm when models/voicevox_jp is not yet downloaded
_FALLBACK_PRESETS: list[tuple[int, str]] = [
    (2, "四国めたん · ノーマル [ID:2]"),
    (9, "波音リツ · ノーマル [ID:9]"),
    (8, "春日部つむぎ · ノーマル [ID:8]"),
    (10, "雨晴はう · ノーマル [ID:10]"),
    (61, "中国うさぎ · ノーマル [ID:61]"),
    (3, "ずんだもん · ノーマル [ID:3]"),
    (0, "四国めたん · あまあま [ID:0]"),
    (6, "四国めたん · ツンツン [ID:6]"),
    (4, "四国めたん · セクシー [ID:4]"),
    (65, "波音リツ · クイーン [ID:65]"),
]


def _find_voicevox_ort_dll(model_dir: str) -> str:
    """Locate voicevox_onnxruntime.dll inside model_dir (recursively)."""
    for dirpath, _dirnames, filenames in os.walk(model_dir):
        for fn in filenames:
            if fn.lower() == "voicevox_onnxruntime.dll":
                return os.path.join(dirpath, fn)
    return ""


def _find_vvm_files(model_dir: str) -> list[str]:
    """Find all .vvm voice model files in model_dir (sorted naturally)."""
    if not model_dir or not os.path.isdir(model_dir):
        return []
    found: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(model_dir):
        for fn in filenames:
            if fn.lower().endswith(".vvm"):
                found.append(os.path.join(dirpath, fn))

    def _sort_key(p: str) -> tuple[int, str]:
        stem = os.path.splitext(os.path.basename(p))[0]
        return (int(stem), "") if stem.isdigit() else (9999, stem)

    found.sort(key=_sort_key)
    return found


def _discover_local_voice_options() -> list[str]:
    """Read metas directly from all downloaded .vvm files so dropdown only lists real available voices."""
    try:
        from core.config import get_config
        import voicevox_core.blocking as vb

        vvm_dir = str(get_config().models_root / "voicevox_jp")
        vvm_files = _find_vvm_files(vvm_dir)
        if not vvm_files:
            return [lbl for _, lbl in _FALLBACK_PRESETS]

        seen: set[int] = set()
        normal_items: list[tuple[int, str]] = []
        other_items: list[tuple[int, str]] = []
        for vp in vvm_files:
            try:
                with vb.VoiceModelFile.open(vp) as vm:
                    for ch in vm.metas:
                        for st in ch.styles:
                            if str(st.type) not in ("talk", "streaming_talk"):
                                continue
                            sid = int(st.id)
                            if sid in seen:
                                continue
                            seen.add(sid)
                            lbl = f"{ch.name} · {st.name} [ID:{sid}]"
                            if st.name in ("ノーマル", "ふつう"):
                                normal_items.append((sid, lbl))
                            else:
                                other_items.append((sid, lbl))
            except Exception:
                continue

        merged = normal_items + other_items
        if merged:
            return [lbl for _, lbl in merged]
    except Exception:
        pass
    return [lbl for _, lbl in _FALLBACK_PRESETS]


def _wav_bytes_to_f32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = int(wf.getframerate())
        n_ch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return arr.astype(np.float32), sr


class VoicevoxJpUI(ModelUI):
    title = "VOICEVOX 日语标准离线配音 (ONNX)"
    description = (
        "日本本土最普及的离线日语语音合成引擎（VOICEVOX Core + OpenJTalk 专业重音词典），"
        "发音平稳标准、无夸张怪异情绪，自动扫描并列出目录内所有 .vvm 声库（额外放入 .vvm 后点热重载即可刷新）。"
    )
    needs_ort_session = False

    def build_inputs(self):
        voice_options = _discover_local_voice_options()
        return [
            MultilineTextInput(
                "text",
                label="日语文本",
                default=(
                    "こんにちは。本日はお電話ありがとうございます。"
                    "こちらは日本語の標準的な音声合成テストです。いかがでしょうか？"
                ),
                height=135.0,
                tooltip="输入日语文本（支持汉字、假名与长段落自动分句；支持自动换行和拖动底部横条调高）",
            ),
            Select(
                "voice_preset",
                label="声库选择",
                options=voice_options,
                default=0,
                tooltip="自动扫描 models/voicevox_jp/ 内所有 .vvm 声库（ノーマル/ふつう 标准日常腔排在最前）",
            ),
            SteppedSlider(
                "custom_style_id",
                label="自定义 Style ID",
                min_val=-1,
                max_val=120,
                default=-1,
                step=1,
                is_int=True,
                tooltip="-1 = 使用上方下拉框选中的声库；也可手动指定已加载的任意 Style ID",
            ),
            SteppedSlider(
                "speed_scale",
                label="语速倍率",
                min_val=0.50,
                max_val=2.00,
                default=1.00,
                step=0.05,
                tooltip="1.0 为正常语速，大于 1.0 加快，小于 1.0 放慢",
            ),
            SteppedSlider(
                "pitch_scale",
                label="音高微调",
                min_val=-0.15,
                max_val=0.15,
                default=0.00,
                step=0.01,
                fmt="%.2f",
                tooltip="0.00 为原声；微调音调高低（正值偏亮、负值偏沉）",
            ),
            SteppedSlider(
                "intonation_scale",
                label="抑扬幅度",
                min_val=0.00,
                max_val=2.00,
                default=1.00,
                step=0.05,
                tooltip="1.0 为标准日语抑扬；调小更平淡播报，调大更有起伏",
            ),
            SteppedSlider(
                "volume_scale",
                label="音量倍率",
                min_val=0.50,
                max_val=2.00,
                default=1.00,
                step=0.05,
                tooltip="输出音量增益倍率",
            ),
            Checkbox(
                "upspeak",
                label="疑问句自动升调",
                default=True,
                tooltip="遇到「？」「?」结尾的日语疑问句时自动自然上扬语调",
            ),
            SteppedSlider(
                "threads",
                label="推理线程数",
                min_val=0,
                max_val=16,
                default=4,
                step=1,
                is_int=True,
                tooltip="CPU 推理线程数（0 = 自动；VOICEVOX CPU 极快，通常 0.2~0.5 秒出声）",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="合成日语语音（24kHz · 可缩放选区播放 · 保存 WAV / MP3）"),
            JsonOutput("info", label="VOICEVOX 合成统计与已加载声库列表", height=150.0),
        ]

    def _get_synthesizer(self, ctx, threads: int):
        import pyopenjtalk
        import voicevox_core.blocking as vb

        model_dir = ctx.model_dir
        vvm_files = _find_vvm_files(model_dir)
        if not vvm_files:
            raise FileNotFoundError(f"未在目录中找到任何 .vvm 声库文件: {model_dir}")

        ort_dll = _find_voicevox_ort_dll(model_dir)
        if not ort_dll:
            raise FileNotFoundError(
                f"未找到 voicevox_onnxruntime.dll，请重新从精选列表下载 VOICEVOX 或将 DLL 放入: {model_dir}"
            )

        ck = f"voicevox_synth|{model_dir}|{len(vvm_files)}|{threads}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        ort = vb.Onnxruntime.get()
        if ort is None:
            ort = vb.Onnxruntime.load_once(filename=ort_dll)

        dict_dir = pyopenjtalk.OPEN_JTALK_DICT_DIR
        if isinstance(dict_dir, bytes):
            dict_dir = dict_dir.decode("utf-8")
        oj = vb.OpenJtalk(dict_dir)

        synth = vb.Synthesizer(
            ort,
            oj,
            acceleration_mode="CPU",
            cpu_num_threads=int(threads),
        )
        for vp in vvm_files:
            with vb.VoiceModelFile.open(vp) as vm:
                synth.load_voice_model(vm, on_existing="SKIP")

        style_map: dict[int, str] = {}
        for ch in synth.metas():
            for st in ch.styles:
                if str(st.type) in ("talk", "streaming_talk"):
                    style_map[int(st.id)] = f"{ch.name} · {st.name}"

        bundle = (synth, style_map, [os.path.basename(p) for p in vvm_files])
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        text = str(inputs["text"] or "").strip()
        if not text:
            raise ValueError("请输入要合成的日语文本")

        preset_lbl = str(inputs["voice_preset"])
        m = _STYLE_ID_RE.search(preset_lbl)
        preset_id = int(m.group(1)) if m else 2
        custom_id = int(inputs["custom_style_id"])
        style_id = custom_id if custom_id >= 0 else preset_id

        speed_scale = float(inputs["speed_scale"])
        pitch_scale = float(inputs["pitch_scale"])
        intonation_scale = float(inputs["intonation_scale"])
        volume_scale = float(inputs["volume_scale"])
        upspeak = bool(inputs["upspeak"])
        threads = int(inputs["threads"])

        ctx.report_progress(0.10, "正在加载 VOICEVOX 引擎与日语重音词典...")
        synth, style_map, vvm_names = self._get_synthesizer(ctx, threads)
        ctx.check_cancelled()

        if style_id not in style_map:
            avail_preview = ", ".join(f"{k}:{v}" for k, v in sorted(style_map.items())[:12])
            raise ValueError(
                f"当前已加载的 .vvm 中不包含 Style ID={style_id}。可用声库示例: {avail_preview}"
            )

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            sentences = [text]

        t0 = time.perf_counter()
        parts: list[np.ndarray] = []
        sr = 24000
        n_sent = len(sentences)

        for idx, sent in enumerate(sentences):
            ctx.check_cancelled()
            ctx.report_progress(
                0.18 + 0.78 * (idx / float(n_sent)),
                f"正在合成 ({idx + 1}/{n_sent}): {sent[:22]}...",
            )
            query = synth.create_audio_query(sent, style_id)
            query.speed_scale = speed_scale
            query.pitch_scale = pitch_scale
            query.intonation_scale = intonation_scale
            query.volume_scale = volume_scale
            wav_bytes = synth.synthesis(query, style_id, enable_interrogative_upspeak=upspeak)
            arr, sr = _wav_bytes_to_f32(wav_bytes)
            parts.append(arr)
            if idx + 1 < n_sent:
                parts.append(np.zeros(int(round(0.12 * sr)), dtype=np.float32))

        wav = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        elapsed = time.perf_counter() - t0
        dur = wav.size / float(max(1, sr))

        ctx.report_progress(1.0, f"合成完成 ({dur:.2f}s，耗时 {elapsed:.2f}s)")
        return {
            "audio": (wav, sr),
            "info": {
                "模型": "VOICEVOX Core 0.17.1",
                "使用声库": f"{style_map[style_id]} (Style ID: {style_id})",
                "已加载 VVM": vvm_names,
                "分句数": n_sent,
                "采样率": f"{sr} Hz",
                "音频时长": f"{dur:.2f}s",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.3f})",
                "全部可用 Style ID": {str(k): v for k, v in sorted(style_map.items())},
            },
        }
