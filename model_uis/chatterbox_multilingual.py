"""Chatterbox Multilingual (ONNX) 23 语种零样本声音克隆与情感表现力控制专属 UI."""

from __future__ import annotations

import json
import os
import time
import unicodedata
import wave

import numpy as np

from ui_sdk import (
    AudioInput,
    AudioOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    Select,
    SteppedSlider,
)

_S3GEN_SR = 24000
_START_SPEECH_TOKEN = 6561
_STOP_SPEECH_TOKEN = 6562

_LANGUAGES: list[tuple[str, str]] = [
    ("中文 (zh)", "zh"),
    ("英语 (en)", "en"),
    ("日语 (ja)", "ja"),
    ("韩语 (ko)", "ko"),
    ("法语 (fr)", "fr"),
    ("德语 (de)", "de"),
    ("西班牙语 (es)", "es"),
    ("意大利语 (it)", "it"),
    ("俄语 (ru)", "ru"),
    ("葡萄牙语 (pt)", "pt"),
    ("阿拉伯语 (ar)", "ar"),
]


def _resample_1d(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(samples) < 2:
        return samples.astype(np.float32)
    n_out = max(1, int(round(len(samples) * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(samples), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, samples.astype(np.float64)).astype(np.float32)


def _read_wav_float(path: str, target_sr: int) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return _resample_1d(arr, sr, target_sr)


class _ChineseCangjieConverter:
    def __init__(self, cangjie_path: str) -> None:
        self.word2cj: dict[str, str] = {}
        self.cj2word: dict[str, list[str]] = {}
        if os.path.isfile(cangjie_path):
            with open(cangjie_path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            for entry in data:
                parts = entry.split("\t")
                if len(parts) >= 2:
                    word, code = parts[0], parts[1]
                    self.word2cj[word] = code
                    self.cj2word.setdefault(code, []).append(word)

    def _encode_glyph(self, glyph: str) -> str | None:
        code = self.word2cj.get(glyph)
        if code is None:
            return None
        idx = self.cj2word[code].index(glyph)
        return code + (str(idx) if idx > 0 else "")

    def __call__(self, text: str) -> str:
        try:
            import jieba
            if not jieba.dt.initialized:
                jieba.default_logger.setLevel(50)
                jieba.initialize()
            full_text = " ".join(jieba.cut(text))
        except Exception:
            full_text = text

        out: list[str] = []
        for ch in full_text:
            if unicodedata.category(ch) == "Lo":
                cj = self._encode_glyph(ch)
                if cj is None:
                    out.append(ch)
                    continue
                out.append("".join(f"[cj_{c}]" for c in cj) + "[cj_.]")
            else:
                out.append(ch)
        return "".join(out)


def _hiragana_normalize(text: str) -> str:
    try:
        import pykakasi
        kks = pykakasi.kakasi()
        res = kks.convert(text)
        out: list[str] = []
        for r in res:
            orig = r["orig"]
            hira = r["hira"]
            if any(19968 <= ord(c) <= 40959 for c in orig):
                if hira and hira[0] in ("は", "へ"):
                    hira = " " + hira
                out.append(hira)
            else:
                out.append(orig)
        return unicodedata.normalize("NFKD", "".join(out))
    except Exception:
        return text


def _korean_normalize(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if "\uac00" <= ch <= "\ud7af":
            base = ord(ch) - 0xAC00
            initial = chr(0x1100 + base // (21 * 28))
            medial = chr(0x1161 + (base % (21 * 28)) // 28)
            final = chr(0x11A7 + base % 28) if base % 28 > 0 else ""
            out.append(initial + medial + final)
        else:
            out.append(ch)
    return "".join(out).strip()


def _apply_rep_penalty(input_ids: np.ndarray, scores: np.ndarray, penalty: float) -> np.ndarray:
    if penalty <= 1.0:
        return scores
    picked = np.take_along_axis(scores, input_ids, axis=1)
    picked = np.where(picked < 0, picked * penalty, picked / penalty)
    out = scores.copy()
    np.put_along_axis(out, input_ids, picked, axis=1)
    return out


class ChatterboxMultilingualUI(ModelUI):
    title = "Chatterbox Multilingual 23 语种情感声音克隆"
    description = (
        "Resemble AI 开源多语种 ONNX 声音克隆模型（支持中/英/日/韩等 23 语种），"
        "无需输入参考文本，独有「情感表现力」滑块可自由控制平稳朗读到戏剧化语气。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput(
                "prompt_audio",
                label="参考人声 (可选)",
                sample_rate=_S3GEN_SR,
                tooltip="导入或录制 5~10 秒目标人声（留空则使用模型自带的默认音色 default_voice.wav）",
            ),
            Select(
                "language",
                label="目标语言",
                options=[lbl for lbl, _ in _LANGUAGES],
                default=0,
                tooltip="选择要合成的目标语种（支持跨语种音色克隆，例如用中文人声说英语或日语）",
            ),
            MultilineTextInput(
                "target_text",
                label="合成文本",
                default="你好！这是 Chatterbox 多语种声音克隆测试，可以自由调节情感表现力。",
                height=115.0,
                tooltip="输入目标语言的合成文本",
            ),
            SteppedSlider(
                "exaggeration",
                label="情感表现力",
                min_val=0.0,
                max_val=1.5,
                default=0.5,
                step=0.05,
                tooltip="0.5 为自然平衡；调高到 0.7~1.2 情感更饱满、语速略快；调低到 0.2~0.3 更平缓克制",
            ),
            SteppedSlider(
                "rep_penalty",
                label="防复读惩罚",
                min_val=1.0,
                max_val=1.8,
                default=1.2,
                step=0.05,
                tooltip="防止自回归语言模型出现重复读词，推荐保持 1.2",
            ),
            SteppedSlider(
                "max_tokens",
                label="最大声学 Token",
                min_val=64,
                max_val=768,
                default=320,
                step=32,
                is_int=True,
                tooltip="单次生成语音长度上限（约 25 token/秒，320 约 12 秒，长句可适当调大）",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="在 RTX 显卡上启用 CUDA 可显著加速自回归推理与声码器解码",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="克隆语音输出（可缩放选区播放 · 保存 WAV / MP3）"),
            JsonOutput("info", label="Chatterbox 合成信息", height=125.0),
        ]

    def _resolve_dirs(self, ctx) -> tuple[str, str]:
        d = ctx.model_dir
        if os.path.basename(d).lower() == "onnx":
            return os.path.dirname(d), d
        onnx_sub = os.path.join(d, "onnx")
        return d, (onnx_sub if os.path.isdir(onnx_sub) else d)

    def _get_bundle(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded
        ensure_cuda_dlls_preloaded()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root_dir, onnx_dir = self._resolve_dirs(ctx)
        p_se = os.path.join(onnx_dir, "speech_encoder.onnx")
        p_em = os.path.join(onnx_dir, "embed_tokens.onnx")
        p_cd = os.path.join(onnx_dir, "conditional_decoder.onnx")
        p_lm = ""
        for cand in ("language_model_q4f16.onnx", "language_model_fp16.onnx", "language_model_q4.onnx", "language_model.onnx"):
            cp = os.path.join(onnx_dir, cand)
            if os.path.isfile(cp):
                p_lm = cp
                break
        p_tok = os.path.join(root_dir, "tokenizer.json")
        p_cj = os.path.join(root_dir, "Cangjie5_TC.json")
        p_def = os.path.join(root_dir, "default_voice.wav")

        for name, p in [("speech_encoder.onnx", p_se), ("embed_tokens.onnx", p_em), ("language_model*.onnx", p_lm), ("conditional_decoder.onnx", p_cd), ("tokenizer.json", p_tok)]:
            if not p or not os.path.isfile(p):
                raise FileNotFoundError(f"Chatterbox 目录缺少文件 ({name}): {root_dir}")

        ck = f"cb_bundle|{onnx_dir}|{p_lm}|{use_gpu}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        avail = ort.get_available_providers()
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_gpu and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 8) - 2))

        se = ort.InferenceSession(p_se, sess_options=opts, providers=provs)
        em = ort.InferenceSession(p_em, sess_options=opts, providers=provs)
        lm = ort.InferenceSession(p_lm, sess_options=opts, providers=provs)
        cd = ort.InferenceSession(p_cd, sess_options=opts, providers=provs)
        tok = Tokenizer.from_file(p_tok)
        if hasattr(tok, "compile") and not hasattr(tok, "encode"):
            tok = tok.compile()
        cj = _ChineseCangjieConverter(p_cj)

        bundle = (se, em, lm, cd, tok, cj, p_def, os.path.basename(p_lm))
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        target_text = str(inputs["target_text"] or "").strip()
        if not target_text:
            raise ValueError("请输入要合成的文本内容")

        lang_lbl = str(inputs["language"])
        lang_id = next((code for lbl, code in _LANGUAGES if lbl == lang_lbl), "zh")
        exag = float(inputs["exaggeration"])
        rep_pen = float(inputs["rep_penalty"])
        max_tokens = int(inputs["max_tokens"])
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.08, "正在加载 Chatterbox ONNX 模型...")
        se, em, lm, cd, tok, cj, p_def, lm_name = self._get_bundle(ctx, use_gpu)
        ctx.check_cancelled()

        aud = inputs["prompt_audio"]
        prompt_samples = aud.get("samples") if isinstance(aud, dict) else None
        prompt_sr = int(aud.get("sample_rate", _S3GEN_SR)) if isinstance(aud, dict) else _S3GEN_SR
        if prompt_samples is not None and len(prompt_samples) >= int(0.5 * prompt_sr):
            wav_ref = _resample_1d(np.asarray(prompt_samples, dtype=np.float32), prompt_sr, _S3GEN_SR)
            ref_src = f"用户参考人声 ({len(wav_ref) / float(_S3GEN_SR):.2f}s)"
        elif os.path.isfile(p_def):
            wav_ref = _read_wav_float(p_def, _S3GEN_SR)
            ref_src = "内置默认音色 (default_voice.wav)"
        else:
            raise ValueError("请先导入或录制一段参考人声")

        if len(wav_ref) > 15 * _S3GEN_SR:
            wav_ref = wav_ref[: 15 * _S3GEN_SR]
        audio_values = wav_ref[np.newaxis, :].astype(np.float32)

        t0 = time.perf_counter()
        proc_txt = target_text
        if lang_id == "zh":
            proc_txt = cj(proc_txt)
        elif lang_id == "ja":
            proc_txt = _hiragana_normalize(proc_txt)
        elif lang_id == "ko":
            proc_txt = _korean_normalize(proc_txt)
        proc_txt = f"[{lang_id}]{proc_txt}"

        enc = tok.encode(proc_txt)
        input_ids = np.array([enc.ids], dtype=np.int64)
        position_ids = np.where(
            input_ids >= _START_SPEECH_TOKEN,
            0,
            np.arange(input_ids.shape[1])[np.newaxis, :] - 1,
        ).astype(np.int64)

        ort_embed_in = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "exaggeration": np.array([exag], dtype=np.float32),
        }

        # Detect KV cache dtype (fp16 vs fp32) from language_model input metadata
        kv_meta = [x for x in lm.get_inputs() if x.name.startswith("past_key_values.")]
        kv_dtype = np.float16 if (kv_meta and "float16" in str(kv_meta[0].type)) else np.float32
        embed_meta = next((x for x in lm.get_inputs() if x.name == "inputs_embeds"), None)
        emb_dtype = np.float16 if (embed_meta and "float16" in str(embed_meta.type)) else np.float32

        num_layers = max(1, len(kv_meta) // 2)
        num_heads = 16
        head_dim = 64
        if kv_meta and len(kv_meta[0].shape) >= 4:
            if isinstance(kv_meta[0].shape[1], int):
                num_heads = int(kv_meta[0].shape[1])
            if isinstance(kv_meta[0].shape[3], int):
                head_dim = int(kv_meta[0].shape[3])

        generate_tokens = np.array([[_START_SPEECH_TOKEN]], dtype=np.int64)
        past_kv: dict[str, np.ndarray] = {}
        attention_mask = None
        prompt_token = None
        ref_x_vector = None
        prompt_feat = None

        ctx.report_progress(0.15, "阶段 1/3: 提取参考人声特征...")
        for step_i in range(max_tokens):
            ctx.check_cancelled()
            inputs_embeds = em.run(None, ort_embed_in)[0]
            if step_i == 0:
                cond_emb, prompt_token, ref_x_vector, prompt_feat = se.run(None, {"audio_values": audio_values})
                inputs_embeds = np.concatenate((cond_emb, inputs_embeds), axis=1)
                bsz, seq_len, _ = inputs_embeds.shape
                past_kv = {
                    f"past_key_values.{layer}.{kv}": np.zeros([bsz, num_heads, 0, head_dim], dtype=kv_dtype)
                    for layer in range(num_layers)
                    for kv in ("key", "value")
                }
                attention_mask = np.ones((bsz, seq_len), dtype=np.int64)

            if inputs_embeds.dtype != emb_dtype:
                inputs_embeds = inputs_embeds.astype(emb_dtype)

            logits, *present_kv = lm.run(
                None,
                {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask, **past_kv},
            )
            last_logits = logits[:, -1, :].astype(np.float32)
            last_logits = _apply_rep_penalty(generate_tokens, last_logits, rep_pen)
            next_tok = np.argmax(last_logits, axis=-1, keepdims=True).astype(np.int64)
            generate_tokens = np.concatenate((generate_tokens, next_tok), axis=-1)

            if step_i % 4 == 0:
                ctx.report_progress(0.18 + 0.67 * (step_i / max(1, max_tokens)), f"阶段 2/3: 声学 Token 生成 {step_i + 1}/{max_tokens}")

            if int(next_tok.flat[0]) == _STOP_SPEECH_TOKEN:
                break

            ort_embed_in["input_ids"] = next_tok
            ort_embed_in["position_ids"] = np.full((input_ids.shape[0], 1), step_i + 1, dtype=np.int64)
            attention_mask = np.concatenate([attention_mask, np.ones((input_ids.shape[0], 1), dtype=np.int64)], axis=1)
            for j, k in enumerate(past_kv):
                past_kv[k] = present_kv[j]

        ctx.check_cancelled()
        ctx.report_progress(0.88, "阶段 3/3: 条件声码器解码波形...")
        gen_body = generate_tokens[:, 1:-1] if int(generate_tokens[0, -1]) == _STOP_SPEECH_TOKEN else generate_tokens[:, 1:]
        speech_tokens = np.concatenate([prompt_token, gen_body], axis=1)
        wav = cd.run(
            None,
            {
                "speech_tokens": speech_tokens,
                "speaker_embeddings": ref_x_vector,
                "speaker_features": prompt_feat,
            },
        )[0]
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        wav = np.clip(wav, -1.0, 1.0)
        elapsed = time.perf_counter() - t0
        dur = len(wav) / float(_S3GEN_SR)

        return {
            "audio": (wav, _S3GEN_SR),
            "info": {
                "推理后端": lm.get_providers()[0],
                "语言模型权重": lm_name,
                "目标语言": lang_lbl,
                "参考音色": ref_src,
                "生成 Token 数": int(gen_body.shape[1]),
                "合成音频时长": f"{dur:.2f}s",
                "采样率": f"{_S3GEN_SR} Hz",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.2f})",
            },
        }
