"""F5-TTS (ONNX) 高自然度中/英文零样本声音克隆专属 UI（支持 CUDA GPU 加速）."""

from __future__ import annotations

import os
import re
import time

import numpy as np

from ui_sdk import (
    AudioInput,
    AudioOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    Select,
    SteppedSlider,
    TextInput,
)

_MODEL_SR = 24000
_HOP_LENGTH = 256
_ZH_PAUSE_PUNC = r"。，、；：？！"


def _resample_1d(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(samples) < 2:
        return samples.astype(np.float32)
    n_out = max(1, int(round(len(samples) * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, len(samples), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, samples.astype(np.float64)).astype(np.float32)


def _normalize_to_int16(audio: np.ndarray) -> np.ndarray:
    max_val = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
    scale = (32767.0 / max_val) if max_val > 1e-6 else 1.0
    return np.clip(audio * scale, -32768.0, 32767.0).astype(np.int16)


def _trim_silence(wav: np.ndarray, sr: int, thresh_db: float = -38.0, pad_sec: float = 0.08) -> np.ndarray:
    """Trim leading and trailing silence so reference speaking rate estimation is accurate."""
    if len(wav) < int(0.4 * sr):
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-5:
        return wav
    thr = peak * (10.0 ** (thresh_db / 20.0))
    win = max(1, int(0.02 * sr))
    # Compute short-time max envelope
    n_frames = len(wav) // win
    if n_frames < 2:
        return wav
    env = np.max(np.abs(wav[: n_frames * win].reshape(n_frames, win)), axis=1)
    active = np.where(env > thr)[0]
    if len(active) == 0:
        return wav
    pad = int(round(pad_sec * sr))
    i0 = max(0, int(active[0]) * win - pad)
    i1 = min(len(wav), (int(active[-1]) + 1) * win + pad)
    if i1 - i0 < int(0.3 * sr):
        return wav
    return wav[i0:i1]


def _spoken_units(text: str) -> float:
    """Estimate spoken syllable/beat units accurately across Chinese, digits, English words, and pause punctuation."""
    units = 0.0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if "\u4e00" <= ch <= "\u9fff":
            units += 1.0
            i += 1
        elif ch in "。？！?!":
            units += 1.8
            i += 1
        elif ch in "，、；：,:;":
            units += 1.1
            i += 1
        elif ch.isdigit():
            units += 0.95
            i += 1
        elif ch.isascii() and ch.isalpha():
            j = i
            while j < n and text[j].isascii() and (text[j].isalpha() or text[j] == "'"):
                j += 1
            word_len = j - i
            units += max(1.0, word_len * 0.38)
            i = j
        else:
            i += 1
    return max(1.0, units)


def _split_text_chunks(text: str, max_units: float = 65.0) -> list[str]:
    """Split long target text at sentence/clause punctuation so each chunk stays well under F5's 4096-frame limit."""
    text = text.strip()
    if _spoken_units(text) <= max_units:
        return [text]

    # Split at sentence-ending punctuation or newlines first
    raw_sents = re.split(r"(?<=[。？！?!\n])", text)
    pieces: list[str] = []
    for s in raw_sents:
        s = s.strip()
        if not s:
            continue
        if _spoken_units(s) <= max_units:
            pieces.append(s)
        else:
            # Further split very long sentences at commas/semicolons
            sub_parts = re.split(r"(?<=[，、；：,;])", s)
            for sp in sub_parts:
                sp = sp.strip()
                if not sp:
                    continue
                if _spoken_units(sp) <= max_units:
                    pieces.append(sp)
                else:
                    # Hard fallback split by character count
                    step = max(20, int(max_units * 0.8))
                    for i in range(0, len(sp), step):
                        frag = sp[i : i + step].strip()
                        if frag:
                            pieces.append(frag)

    # Greedily pack adjacent short pieces up to max_units
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        cand = (cur + (" " if cur and cur[-1].isascii() and p[0].isascii() else "") + p) if cur else p
        if cur and _spoken_units(cand) > max_units:
            chunks.append(cur)
            cur = p
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    return chunks or [text]


def _convert_char_to_pinyin(text_list: list[str], polyphone: bool = True) -> list[list[str]]:
    import jieba
    from pypinyin import Style, lazy_pinyin

    if not jieba.dt.initialized:
        jieba.default_logger.setLevel(50)
        jieba.initialize()

    custom_trans = str.maketrans({";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"})

    def _is_cn(c: str) -> bool:
        return "\u3100" <= c <= "\u9fff"

    final_list: list[list[str]] = []
    for text in text_list:
        chars: list[str] = []
        text = text.translate(custom_trans)
        for seg in jieba.cut(text):
            seg_byte_len = len(seg.encode("utf-8"))
            if seg_byte_len == len(seg):
                if chars and seg_byte_len > 1 and chars[-1] not in " :'\"":
                    chars.append(" ")
                chars.extend(seg)
            elif polyphone and seg_byte_len == 3 * len(seg):
                py = lazy_pinyin(seg, style=Style.TONE3, tone_sandhi=True)
                for i, c in enumerate(seg):
                    if _is_cn(c):
                        chars.append(" ")
                    chars.append(py[i])
            else:
                for c in seg:
                    if ord(c) < 256:
                        chars.append(c)
                    elif _is_cn(c):
                        chars.append(" ")
                        chars.extend(lazy_pinyin(c, style=Style.TONE3, tone_sandhi=True))
                    else:
                        chars.append(c)
        final_list.append(chars)
    return final_list


def _list_str_to_idx(text_tokens: list[list[str]], vocab_map: dict[str, int]) -> np.ndarray:
    max_len = max((len(t) for t in text_tokens), default=1)
    out = np.full((len(text_tokens), max_len), -1, dtype=np.int32)
    for bi, toks in enumerate(text_tokens):
        for ti, ch in enumerate(toks):
            out[bi, ti] = vocab_map.get(ch, 0)
    return out


class F5TTSOnnxUI(ModelUI):
    title = "F5-TTS 高自然度中/英声音克隆 (ONNX)"
    description = (
        "基于 DiT 流匹配架构的高自然度零样本声音克隆模型（F5_Preprocess + F5_Transformer + F5_Decode），"
        "中文/英文韵律与呼吸感非常接近真人，支持 RTX GPU (CUDA) 加速与自动识别参考文本。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput(
                "prompt_audio",
                label="参考人声",
                sample_rate=_MODEL_SR,
                tooltip="导入音频/视频或直接录音；建议在波形上拖选 4~10 秒干净、语调自然的单人语音",
            ),
            TextInput(
                "prompt_text",
                label="参考文本",
                default="",
                tooltip="参考人声对应的文字（越准确韵律越自然）；留空将自动调用本地 SenseVoice / Paraformer 识别",
            ),
            MultilineTextInput(
                "target_text",
                label="合成文本",
                default="大家好，欢迎使用 F5-TTS 本地声音克隆模型。它的语气停顿和呼吸感非常自然，接近真人说话。",
                height=115.0,
                tooltip="输入要合成的中文或英文文本（支持长文自动按句分段合成并无缝拼接，突破单次 40 秒上限）",
            ),
            SteppedSlider(
                "speed",
                label="语速倍率",
                min_val=0.40,
                max_val=1.60,
                default=1.00,
                step=0.05,
                tooltip="1.0 = 按参考人声语速估算；调小（如 0.65~0.85）放慢语速，调大加快语速",
            ),
            SteppedSlider(
                "target_dur",
                label="强制时长 (秒)",
                min_val=0.0,
                max_val=25.0,
                default=0.0,
                step=0.5,
                fmt="%.1f",
                tooltip="0 = 自动按参考语速和语速倍率估算；如需精确放慢/拉长，可直接指定目标语音秒数",
            ),
            SteppedSlider(
                "seed",
                label="随机种子",
                min_val=0,
                max_val=99999,
                default=9527,
                step=1,
                is_int=True,
                tooltip="固定随机种子可复现相同语气；换一个数字可重新抽样不同的自然语调",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="推荐保持自动优先 GPU，在 RTX 显卡上 32 步 DiT 推理速度快 5~10 倍",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="克隆语音输出（可缩放选区播放 · 保存 WAV / MP3）"),
            JsonOutput("info", label="F5-TTS 合成信息", height=130.0),
        ]

    def _get_sessions(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded
        ensure_cuda_dlls_preloaded()
        import onnxruntime as ort

        model_dir = ctx.model_dir
        p_pre = os.path.join(model_dir, "F5_Preprocess.onnx")
        p_tr = os.path.join(model_dir, "F5_Transformer.onnx")
        p_dec = os.path.join(model_dir, "F5_Decode.onnx")
        p_voc = os.path.join(model_dir, "vocab.txt")
        for name, p in [("F5_Preprocess.onnx", p_pre), ("F5_Transformer.onnx", p_tr), ("F5_Decode.onnx", p_dec), ("vocab.txt", p_voc)]:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"F5-TTS 目录缺少文件 ({name}): {model_dir}")

        ck = f"f5_sess|{model_dir}|{use_gpu}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        avail = ort.get_available_providers()
        tr_provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_gpu and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]

        opts_cpu = ort.SessionOptions()
        opts_cpu.log_severity_level = 3
        opts_cpu.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 8) - 2))
        opts_cpu.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        opts_tr = ort.SessionOptions()
        opts_tr.log_severity_level = 3
        opts_tr.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 8) - 2))
        opts_tr.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            if "CUDAExecutionProvider" in tr_provs
            else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        sess_a = ort.InferenceSession(p_pre, sess_options=opts_cpu, providers=["CPUExecutionProvider"])
        sess_b = ort.InferenceSession(p_tr, sess_options=opts_tr, providers=tr_provs)
        sess_c = ort.InferenceSession(p_dec, sess_options=opts_cpu, providers=["CPUExecutionProvider"])

        vocab_map: dict[str, int] = {}
        with open(p_voc, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                vocab_map[line.rstrip("\r\n")] = idx

        bundle = (sess_a, sess_b, sess_c, vocab_map)
        ctx.set_cache(ck, bundle)
        return bundle

    def _auto_transcribe_prompt(self, ctx, samples: np.ndarray, sr: int) -> tuple[str, str]:
        import sherpa_onnx

        wav16 = _resample_1d(samples, sr, 16000)
        sv = ctx.get_model("sensevoice_small")
        if sv is not None and sv.exists:
            tok = os.path.join(os.path.dirname(sv.model_path), "tokens.txt")
            if os.path.isfile(tok):
                ck = f"f5_sv|{sv.model_path}"
                rec = ctx.get_cache(ck)
                if rec is None:
                    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                        model=sv.model_path,
                        tokens=tok,
                        num_threads=4,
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
                ck = f"f5_pf|{pf.model_path}"
                rec = ctx.get_cache(ck)
                if rec is None:
                    rec = sherpa_onnx.OfflineRecognizer.from_paraformer(
                        paraformer=pf.model_path,
                        tokens=tok,
                        num_threads=4,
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

        raise ValueError("「参考文本」为空且本地未找到自动识别模型，请手动填写参考人声对应的文字")

    def run(self, ctx, inputs):
        import onnxruntime as ort

        aud = inputs["prompt_audio"]
        prompt_samples = aud.get("samples") if isinstance(aud, dict) else None
        prompt_sr = int(aud.get("sample_rate", _MODEL_SR)) if isinstance(aud, dict) else _MODEL_SR
        if prompt_samples is None or len(prompt_samples) < int(0.5 * prompt_sr):
            raise ValueError("请先导入或录制 4~10 秒清晰的参考人声")

        target_text = str(inputs["target_text"] or "").strip()
        if not target_text:
            raise ValueError("请输入要合成的文本内容")

        # F5_Transformer.onnx has 31 baked ODE intervals (time_step 0..30 for NFE=32)
        nfe_iters = 31
        speed = float(inputs["speed"])
        target_dur = float(inputs.get("target_dur", 0.0))
        seed = int(inputs["seed"])
        use_gpu = "CPU" not in str(inputs["device"]) or "GPU" in str(inputs["device"])
        prompt_text = str(inputs["prompt_text"] or "").strip()
        prompt_src = "手动输入"

        wav24 = _resample_1d(np.asarray(prompt_samples, dtype=np.float32), prompt_sr, _MODEL_SR)
        # Trim leading/trailing silence so speaking-rate estimation matches real speech
        wav24 = _trim_silence(wav24, _MODEL_SR)
        if not prompt_text:
            # Only cap reference audio to 12s when auto-transcribing, so audio and text ALWAYS match 1:1
            if len(wav24) > 12 * _MODEL_SR:
                wav24 = wav24[: 12 * _MODEL_SR]
            ctx.report_progress(0.06, "正在自动识别参考人声文本...")
            prompt_text, prompt_src = self._auto_transcribe_prompt(ctx, wav24, _MODEL_SR)
            ctx.check_cancelled()
        elif len(wav24) > 30 * _MODEL_SR:
            raise ValueError("手动输入参考文本时，参考人声超过 30 秒可能导致显存不足；请在波形上拖选 5~12 秒片段（或清空参考文本自动识别）")

        ctx.report_progress(0.12, "正在加载 F5-TTS ONNX 会话...")
        ort.set_seed(seed)
        sess_a, sess_b, sess_c, vocab_map = self._get_sessions(ctx, use_gpu)
        ctx.check_cancelled()

        in_a = [x.name for x in sess_a.get_inputs()]
        out_a = [x.name for x in sess_a.get_outputs()]
        in_b = [x.name for x in sess_b.get_inputs()]
        out_b = [x.name for x in sess_b.get_outputs()]
        in_c = [x.name for x in sess_c.get_inputs()]
        out_c = [x.name for x in sess_c.get_outputs()]

        t0 = time.perf_counter()
        audio_i16 = _normalize_to_int16(wav24).reshape(1, 1, -1)
        audio_len = audio_i16.shape[-1]

        ref_units = _spoken_units(prompt_text)
        ref_audio_len = audio_len // _HOP_LENGTH + 1
        ref_dur_s = audio_len / float(_MODEL_SR)

        # F5_Preprocess positional embedding max length is 4096 frames (~43.6s total = ref + gen).
        # Auto-split long target_text into natural sentence chunks so it NEVER overflows 4096 frames!
        max_total_frames = 3900
        avail_gen_frames = max(200, max_total_frames - ref_audio_len)
        max_chunk_units = min(70.0, max(18.0, (avail_gen_frames * 0.72 * max(0.25, speed)) / max(1.0, ref_audio_len / ref_units)))
        chunks = [target_text] if target_dur > 0.3 else _split_text_chunks(target_text, max_units=max_chunk_units)

        active_prov = sess_b.get_providers()[0]
        dev_type = "cuda" if "CUDA" in active_prov else "cpu"
        wav_parts: list[np.ndarray] = []
        total_est_s = 0.0
        n_chunks = len(chunks)

        for ch_i, chunk_text in enumerate(chunks):
            ctx.check_cancelled()
            ort.set_seed(seed + ch_i)
            gen_units = _spoken_units(chunk_text)
            if target_dur > 0.3:
                gen_frames = int(round(target_dur * _MODEL_SR / float(_HOP_LENGTH)))
            else:
                raw_frames = (ref_audio_len / ref_units) * gen_units * 1.08 / max(0.25, speed)
                if gen_units < 10.0:
                    raw_frames *= 1.15
                gen_frames = max(45, int(round(raw_frames)))

            # Hard safety cap strictly below 4096 to prevent /f5_text_embed/Gather out-of-bounds
            gen_frames = min(gen_frames, max(60, 4080 - ref_audio_len))
            total_est_s += gen_frames * _HOP_LENGTH / float(_MODEL_SR)
            max_duration = np.array([ref_audio_len + gen_frames], dtype=np.int64)

            sep = " " if (prompt_text[-1].isascii() and chunk_text[0].isascii()) else ""
            pinyin_list = _convert_char_to_pinyin([prompt_text + sep + chunk_text])
            text_ids = _list_str_to_idx(pinyin_list, vocab_map)
            time_step = np.array([0], dtype=np.int32)

            p_base = 0.15 + 0.80 * (ch_i / max(1, n_chunks))
            p_span = 0.80 / max(1, n_chunks)
            tag_prefix = f"[第 {ch_i + 1}/{n_chunks} 段] " if n_chunks > 1 else ""
            ctx.report_progress(p_base, f"{tag_prefix}声学特征预处理...")
            noise, rope_cos_q, rope_sin_q, rope_cos_k, rope_sin_k, cat_mel_text, cat_mel_text_drop, ref_signal_len = sess_a.run(
                out_a,
                {in_a[0]: audio_i16, in_a[1]: text_ids, in_a[2]: max_duration},
            )
            ctx.check_cancelled()

            ort_inputs = [
                ort.OrtValue.ortvalue_from_numpy(arr, dev_type, 0)
                for arr in (noise, rope_cos_q, rope_sin_q, rope_cos_k, rope_sin_k, cat_mel_text, cat_mel_text_drop, time_step)
            ]
            io_binding = sess_b.io_binding()
            for idx, ov in enumerate(ort_inputs):
                io_binding.bind_ortvalue_input(name=in_b[idx], ortvalue=ov)
            io_binding.bind_ortvalue_output(name=out_b[0], ortvalue=ort_inputs[0])
            io_binding.bind_ortvalue_output(name=out_b[1], ortvalue=ort_inputs[-1])

            for step_i in range(nfe_iters):
                ctx.check_cancelled()
                ctx.report_progress(
                    p_base + p_span * (0.08 + 0.82 * (step_i / nfe_iters)),
                    f"{tag_prefix}DiT 流匹配迭代 {step_i + 1}/{nfe_iters}",
                )
                sess_b.run_with_iobinding(io_binding)

            noise_out = io_binding.get_outputs()[0].numpy()
            ctx.check_cancelled()

            ctx.report_progress(p_base + p_span * 0.94, f"{tag_prefix}Vocos 声码器波形解码...")
            gen_sig = sess_c.run([out_c[0]], {in_c[0]: noise_out, in_c[1]: ref_signal_len})[0]

            part = np.asarray(gen_sig, dtype=np.float32).reshape(-1)
            if len(part) > 0 and float(np.max(np.abs(part))) > 2.0:
                part = part / 32768.0
            part = np.clip(part, -1.0, 1.0)
            wav_parts.append(part)

        if len(wav_parts) == 1:
            wav_out = wav_parts[0]
        else:
            gap = np.zeros(int(0.16 * _MODEL_SR), dtype=np.float32)
            stitched: list[np.ndarray] = []
            for idx_p, part in enumerate(wav_parts):
                if idx_p > 0:
                    stitched.append(gap)
                stitched.append(part)
            wav_out = np.concatenate(stitched)

        elapsed = time.perf_counter() - t0
        dur = len(wav_out) / float(_MODEL_SR)

        return {
            "audio": (wav_out, _MODEL_SR),
            "info": {
                "推理后端": active_prov,
                "自动分段数": n_chunks,
                "参考人声时长": f"{ref_dur_s:.2f}s (约 {ref_units / max(0.1, ref_dur_s):.1f} 音节/秒)",
                "参考文本来源": prompt_src,
                "参考文本": prompt_text,
                "估算目标时长": f"{total_est_s:.2f}s (语速倍率 {speed:.2f}x)",
                "合成音频时长": f"{dur:.2f}s",
                "采样率": f"{_MODEL_SR} Hz",
                "去噪步数": f"{nfe_iters} (NFE=32 固定步表)",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.2f})",
            },
        }
