"""Style-Bert-VITS2 日语高自然度情感 TTS (HayaKoe · 44.1kHz 纯 ONNX) 专属 UI."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import types

import numpy as np

from ui_sdk import (
    AudioOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    Select,
    SteppedSlider,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\n])")
_HAS_SPEECH_RE = re.compile(r"[ぁ-ゖァ-ヶ一-鿿々〆〇a-zA-Z0-9０-９Ａ-Ｚａ-ｚｦ-ﾟ]")

_STYLE_OPTIONS = [
    ("Neutral", "Neutral (自然平静)"),
    ("Happy", "Happy (开心明快)"),
    ("Sad", "Sad (低落伤感)"),
    ("Angry", "Angry (生气严肃)"),
    ("Surprise", "Surprise (惊讶激动)"),
    ("Fear", "Fear (紧张害怕)"),
    ("Disgust", "Disgust (厌恶不满)"),
]

_SPEAKER_OPTIONS = [
    ("jvnv-F1-jp", "jvnv-F1-jp (日语自然女声)"),
    ("jvnv-M1-jp", "jvnv-M1-jp (日语自然男声)"),
]

_PYOPENJTALK_PATCHED = False


class _CharBertTokenizer:
    """Zero-dependency character-level DeBERTa-v2 Japanese tokenizer backed by vocab.txt."""

    def __init__(self, vocab_path: str) -> None:
        self.vocab: dict[str, int] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                tok = line.rstrip("\r\n")
                if tok not in self.vocab:
                    self.vocab[tok] = idx
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.cls_id = self.vocab.get("[CLS]", 1)
        self.sep_id = self.vocab.get("[SEP]", 2)
        self.unk_id = self.vocab.get("[UNK]", 3)

    def tokenize(self, text: str) -> list[str]:
        return list(text)

    def encode_batch(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        seqs = [
            [self.cls_id] + [self.vocab.get(ch, self.unk_id) for ch in t] + [self.sep_id]
            for t in texts
        ]
        max_len = max((len(s) for s in seqs), default=2)
        ids = np.full((len(seqs), max_len), self.pad_id, dtype=np.int64)
        mask = np.zeros((len(seqs), max_len), dtype=np.int64)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
            mask[i, : len(s)] = 1
        return ids, mask


def _ensure_japanese_g2p_ready(tokenizer: _CharBertTokenizer) -> None:
    """Shim hayakoe.nlp.bert_models (no transformers/torch needed) and normalize pyopenjtalk-plus punctuation."""
    global _PYOPENJTALK_PATCHED

    if not _PYOPENJTALK_PATCHED:
        import pyopenjtalk

        _orig_run_frontend = pyopenjtalk.run_frontend

        def _patched_run_frontend(text: str):
            nodes = _orig_run_frontend(text)
            fixed = []
            for d in nodes:
                if d.get("pos") == "記号" and d.get("pron") not in ("？", "", "、"):
                    d = dict(d)
                    d["pron"] = "、"
                fixed.append(d)
            return fixed

        pyopenjtalk.run_frontend = _patched_run_frontend
        _PYOPENJTALK_PATCHED = True

    shim = sys.modules.get("hayakoe.nlp.bert_models")
    if shim is None or not getattr(shim, "_ai_onnx_studio_shim", False):
        m = types.ModuleType("hayakoe.nlp.bert_models")
        m._ai_onnx_studio_shim = True  # type: ignore[attr-defined]
        m._tokenizer = tokenizer  # type: ignore[attr-defined]
        m.load_tokenizer = lambda *a, **k: m._tokenizer  # type: ignore[attr-defined]
        sys.modules["hayakoe.nlp.bert_models"] = m
    else:
        shim._tokenizer = tokenizer  # type: ignore[attr-defined]


def _resolve_hayakoe_root(model_dir: str) -> str:
    """Walk up from model_dir to locate the root directory containing onnx/bert and onnx/speakers."""
    cur = os.path.abspath(model_dir)
    for _ in range(5):
        if os.path.isdir(os.path.join(cur, "onnx", "bert")) or os.path.isdir(os.path.join(cur, "onnx", "speakers")):
            return cur
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            break
        cur = parent
    return model_dir


def _split_jp_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    return [p for p in parts if _HAS_SPEECH_RE.search(p)]


class StyleBertVits2JpUI(ModelUI):
    title = "Style-Bert-VITS2 日语高自然度情感 TTS (HayaKoe · ONNX)"
    description = (
        "日本开源界公认高自然度 JP-Extra 声学模型（纯 ONNX 44.1kHz，无需 PyTorch），"
        "搭载 OpenJTalk 专业日语高低音调 G2P、DeBERTa-v2 语义韵律与 7 种情感风格，含男女双声库。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            MultilineTextInput(
                "text",
                label="日语文本",
                default=(
                    "こんにちは！今日はとてもいい天気ですね。"
                    "この音声合成モデルは、日本語特有のイントネーションや感情を自然に表現することができます。"
                ),
                height=135.0,
                tooltip="输入日语文本（支持汉字、平假名、片假名与标点；支持自动换行与拖动底部横条调高）",
            ),
            Select(
                "speaker",
                label="日语声库",
                options=[lbl for _, lbl in _SPEAKER_OPTIONS],
                default=0,
                tooltip="选择日语女声 (jvnv-F1-jp) 或日语男声 (jvnv-M1-jp)",
            ),
            Select(
                "style",
                label="情感风格",
                options=[lbl for _, lbl in _STYLE_OPTIONS],
                default=0,
                tooltip="选择 7 种内置日语情感表现风格",
            ),
            SteppedSlider(
                "style_weight",
                label="情感强度",
                min_val=0.0,
                max_val=15.0,
                default=5.0,
                step=0.5,
                fmt="%.1f",
                tooltip="Style-Bert-VITS2 官方推荐 4.0 ~ 10.0（1.0 以下几乎无感；过高超过 12 可能略失真）",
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
                "sdp_ratio",
                label="抑扬变化",
                min_val=0.0,
                max_val=1.0,
                default=0.30,
                step=0.05,
                tooltip="SDP/DP 比例：越高语调起伏与节奏变化越丰富（推荐 0.3 ~ 0.6）",
            ),
            SteppedSlider(
                "noise",
                label="发声随机度",
                min_val=0.1,
                max_val=1.0,
                default=0.6,
                step=0.05,
                tooltip="控制声学采样自然度（推荐 0.5 ~ 0.65）",
            ),
            SteppedSlider(
                "pitch_scale",
                label="音高倍率",
                min_val=0.75,
                max_val=1.35,
                default=1.00,
                step=0.05,
                tooltip="1.0 为原声；大于 1.0 声音变高变亮，小于 1.0 变低沉（非 1.0 时启用 WORLD 重合成）",
            ),
            SteppedSlider(
                "intonation_scale",
                label="语调起伏",
                min_val=0.50,
                max_val=2.00,
                default=1.00,
                step=0.10,
                tooltip="1.0 为原声；大于 1.0 增强抑扬顿挫，小于 1.0 更平淡（非 1.0 时启用 WORLD 重合成）",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="支持 RTX GPU (CUDA) 加速，CPU 下单句同样在 1 秒内完成",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="合成日语语音（44.1kHz · 可缩放选区播放 · 保存 WAV / MP3）"),
            JsonOutput("info", label="Style-Bert-VITS2 合成统计", height=120.0),
        ]

    def _get_bundle(self, ctx, speaker_key: str, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded

        if use_gpu:
            ensure_cuda_dlls_preloaded()
        import onnxruntime as ort

        root_dir = _resolve_hayakoe_root(ctx.model_dir)
        bert_dir = os.path.join(root_dir, "onnx", "bert", "q8")
        bert_onnx = os.path.join(bert_dir, "bert_q8.onnx")
        vocab_txt = os.path.join(bert_dir, "vocab.txt")
        if not os.path.isfile(bert_onnx):
            bert_dir = os.path.join(root_dir, "onnx", "bert", "fp32")
            bert_onnx = os.path.join(bert_dir, "bert.onnx")
            vocab_txt = os.path.join(bert_dir, "vocab.txt")

        spk_dir = os.path.join(root_dir, "onnx", "speakers", speaker_key)
        synth_onnx = os.path.join(spk_dir, "synthesizer.onnx")
        if not os.path.isfile(synth_onnx):
            synth_onnx = os.path.join(spk_dir, "synthesizer_q8.onnx")
        cfg_path = os.path.join(spk_dir, "config.json")
        style_path = os.path.join(spk_dir, "style_vectors.npy")

        for desc, p in [
            ("日语 BERT (bert_q8.onnx)", bert_onnx),
            ("日语词表 (vocab.txt)", vocab_txt),
            (f"声库模型 ({speaker_key}/synthesizer.onnx)", synth_onnx),
            (f"声库配置 ({speaker_key}/config.json)", cfg_path),
            (f"情感向量 ({speaker_key}/style_vectors.npy)", style_path),
        ]:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Style-Bert-VITS2 缺少文件 {desc}: {p}")

        ck = f"sbv2_jp|{root_dir}|{speaker_key}|{use_gpu}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        avail = ort.get_available_providers()
        provs = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if (use_gpu and "CUDAExecutionProvider" in avail)
            else ["CPUExecutionProvider"]
        )

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 8) - 2))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # INT8 quantized BERT runs fastest and cleanest on CPU; synthesizer benefits from CUDA or CPU
        bert_sess = ort.InferenceSession(bert_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        synth_sess = ort.InferenceSession(synth_onnx, sess_options=so, providers=provs)

        tokenizer = _CharBertTokenizer(vocab_txt)
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        style_vectors = np.load(style_path).astype(np.float32)

        bundle = (bert_sess, synth_sess, tokenizer, cfg, style_vectors)
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        text = str(inputs["text"] or "").strip()
        if not text:
            raise ValueError("请输入要合成的日语文本")

        spk_label = str(inputs["speaker"])
        speaker_key = next((k for k, lbl in _SPEAKER_OPTIONS if lbl == spk_label), "jvnv-F1-jp")

        style_label = str(inputs["style"])
        style_key = next((k for k, lbl in _STYLE_OPTIONS if lbl == style_label), "Neutral")

        style_weight = float(inputs["style_weight"])
        speed = float(inputs["speed"])
        sdp_ratio = float(inputs["sdp_ratio"])
        noise = float(inputs["noise"])
        pitch_scale = float(inputs.get("pitch_scale", 1.0))
        intonation_scale = float(inputs.get("intonation_scale", 1.0))
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.08, f"正在加载日语声库 {speaker_key} 与 DeBERTa-v2...")
        bert_sess, synth_sess, tokenizer, cfg, style_vectors = self._get_bundle(ctx, speaker_key, use_gpu)
        _ensure_japanese_g2p_ready(tokenizer)
        ctx.check_cancelled()

        from hayakoe.models.text_preprocess import prepare_phone_sequences
        from hayakoe.nlp.japanese.g2p import text_to_sep_kata

        data_cfg = cfg.get("data", {})
        sr = int(data_cfg.get("sampling_rate", 44100))
        add_blank = bool(data_cfg.get("add_blank", True))
        version = str(cfg.get("version", "2.6-JP-Extra"))
        hps = types.SimpleNamespace(version=version, data=types.SimpleNamespace(add_blank=add_blank))

        style2id: dict[str, int] = data_cfg.get("style2id", {"Neutral": 0})
        sid_style = style2id.get(style_key, 0)
        mean_vec = style_vectors[0]
        target_vec = style_vectors[sid_style] if sid_style < len(style_vectors) else mean_vec
        style_vec = (mean_vec + (target_vec - mean_vec) * style_weight).astype(np.float32)

        sentences = _split_jp_sentences(text)
        if not sentences:
            raise ValueError("未检测到有效的日语可朗读文本。")

        # length_scale in Style-Bert-VITS2 is inverse of speed (>1 = slower, <1 = faster)
        length_scale = float(np.clip(1.0 / max(0.3, speed), 0.5, 2.0))
        pause_samples = np.zeros(int(round(0.14 * sr)), dtype=np.float32)

        t0 = time.perf_counter()
        audio_parts: list[np.ndarray] = []
        n_sent = len(sentences)

        for idx, sent in enumerate(sentences):
            ctx.check_cancelled()
            ctx.report_progress(
                0.15 + 0.80 * (idx / float(n_sent)),
                f"正在合成日语 ({idx + 1}/{n_sent}): {sent[:20]}...",
            )

            norm_text, phone_seq, tone_seq, lang_seq, word2ph = prepare_phone_sequences(sent, hps)
            clean_text = "".join(text_to_sep_kata(norm_text, raise_yomi_error=False)[0])
            input_ids, attn_mask = tokenizer.encode_batch([clean_text])

            hidden = bert_sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0][0]
            # Align BERT token features to phoneme sequence length via word2ph
            n_tok = min(len(word2ph), hidden.shape[0])
            ja_bert = np.repeat(hidden[:n_tok], word2ph[:n_tok], axis=0).T.astype(np.float32)

            if ja_bert.shape[1] != len(phone_seq):
                if ja_bert.shape[1] > len(phone_seq):
                    ja_bert = ja_bert[:, : len(phone_seq)]
                else:
                    pad_cols = np.zeros((ja_bert.shape[0], len(phone_seq) - ja_bert.shape[1]), dtype=np.float32)
                    ja_bert = np.concatenate([ja_bert, pad_cols], axis=1)

            feeds = {
                "x": np.asarray([phone_seq], dtype=np.int64),
                "x_lengths": np.asarray([len(phone_seq)], dtype=np.int64),
                "sid": np.asarray([0], dtype=np.int64),
                "tone": np.asarray([tone_seq], dtype=np.int64),
                "language": np.asarray([lang_seq], dtype=np.int64),
                "bert": ja_bert[np.newaxis, :, :],
                "style_vec": style_vec[np.newaxis, :],
                "noise_scale": np.asarray([noise], dtype=np.float32),
                "length_scale": np.asarray([length_scale], dtype=np.float32),
                "noise_scale_w": np.asarray([0.8], dtype=np.float32),
                "sdp_ratio": np.asarray([sdp_ratio], dtype=np.float32),
            }
            out_wav = synth_sess.run(None, feeds)[0][0, 0].astype(np.float32)
            if abs(pitch_scale - 1.0) > 1e-3 or abs(intonation_scale - 1.0) > 1e-3:
                from hayakoe.voice import adjust_voice
                _, out_wav = adjust_voice(sr, out_wav, pitch_scale=pitch_scale, intonation_scale=intonation_scale)
                out_wav = np.asarray(out_wav, dtype=np.float32)
            audio_parts.append(out_wav)
            if idx + 1 < n_sent:
                audio_parts.append(pause_samples)

        wav = np.concatenate(audio_parts, axis=0) if len(audio_parts) > 1 else audio_parts[0]
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 0.99:
            wav = wav * (0.98 / peak)

        elapsed = time.perf_counter() - t0
        dur = wav.size / float(sr)
        used_prov = synth_sess.get_providers()[0] if synth_sess.get_providers() else "CPUExecutionProvider"

        ctx.report_progress(1.0, f"合成完成 ({dur:.2f}s，耗时 {elapsed:.2f}s)")
        return {
            "audio": (wav, sr),
            "info": {
                "模型": f"Style-Bert-VITS2 JP-Extra ({speaker_key})",
                "推理后端": used_prov,
                "情感风格": f"{style_key} (强度 {style_weight:.1f})",
                "分句数": n_sent,
                "采样率": f"{sr} Hz",
                "音频时长": f"{dur:.2f}s",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.3f})",
            },
        }
