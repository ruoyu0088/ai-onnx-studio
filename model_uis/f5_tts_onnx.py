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
                tooltip="输入要合成的中文或英文文本（单次建议 15~80 字效果最稳）",
            ),
            SteppedSlider(
                "nfe_steps",
                label="去噪步数",
                min_val=8,
                max_val=32,
                default=32,
                step=4,
                is_int=True,
                tooltip="DiT 流匹配迭代步数：32 步音质最自然；16 步速度翻倍且依然很清晰",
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

        nfe_steps = int(inputs["nfe_steps"])
        speed = float(inputs["speed"])
        seed = int(inputs["seed"])
        use_gpu = "CPU" not in str(inputs["device"]) or "GPU" in str(inputs["device"])
        prompt_text = str(inputs["prompt_text"] or "").strip()
        prompt_src = "手动输入"

        wav24 = _resample_1d(np.asarray(prompt_samples, dtype=np.float32), prompt_sr, _MODEL_SR)
        # Keep reference audio <= 12s for optimal F5-TTS duration estimation
        if len(wav24) > 12 * _MODEL_SR:
            wav24 = wav24[: 12 * _MODEL_SR]

        if not prompt_text:
            ctx.report_progress(0.06, "正在自动识别参考人声文本...")
            prompt_text, prompt_src = self._auto_transcribe_prompt(ctx, wav24, _MODEL_SR)
            ctx.check_cancelled()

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

        ref_text_len = max(1, len(prompt_text.encode("utf-8")) + 3 * len(re.findall(_ZH_PAUSE_PUNC, prompt_text)))
        gen_text_len = max(1, len(target_text.encode("utf-8")) + 3 * len(re.findall(_ZH_PAUSE_PUNC, target_text)))
        ref_audio_len = audio_len // _HOP_LENGTH + 1
        max_duration = np.array(
            [ref_audio_len + max(10, int(ref_audio_len / ref_text_len * gen_text_len / max(0.2, speed)))],
            dtype=np.int64,
        )

        # Ensure subtle space/punctuation boundary between ref_text and target_text
        sep = " " if (prompt_text[-1].isascii() and target_text[0].isascii()) else ""
        pinyin_list = _convert_char_to_pinyin([prompt_text + sep + target_text])
        text_ids = _list_str_to_idx(pinyin_list, vocab_map)
        time_step = np.array([0], dtype=np.int32)

        ctx.report_progress(0.18, "阶段 1/3: 声学特征预处理...")
        noise, rope_cos_q, rope_sin_q, rope_cos_k, rope_sin_k, cat_mel_text, cat_mel_text_drop, ref_signal_len = sess_a.run(
            out_a,
            {in_a[0]: audio_i16, in_a[1]: text_ids, in_a[2]: max_duration},
        )
        ctx.check_cancelled()

        active_prov = sess_b.get_providers()[0]
        dev_type = "cuda" if "CUDA" in active_prov else "cpu"

        ort_inputs = [
            ort.OrtValue.ortvalue_from_numpy(arr, dev_type, 0)
            for arr in (noise, rope_cos_q, rope_sin_q, rope_cos_k, rope_sin_k, cat_mel_text, cat_mel_text_drop, time_step)
        ]
        io_binding = sess_b.io_binding()
        for idx, ov in enumerate(ort_inputs):
            io_binding.bind_ortvalue_input(name=in_b[idx], ortvalue=ov)
        io_binding.bind_ortvalue_output(name=out_b[0], ortvalue=ort_inputs[0])
        io_binding.bind_ortvalue_output(name=out_b[1], ortvalue=ort_inputs[-1])

        for step_i in range(nfe_steps):
            ctx.check_cancelled()
            ctx.report_progress(0.20 + 0.70 * (step_i / max(1, nfe_steps)), f"阶段 2/3: DiT 流匹配迭代 {step_i + 1}/{nfe_steps}")
            sess_b.run_with_iobinding(io_binding)

        noise_out = io_binding.get_outputs()[0].numpy()
        ctx.check_cancelled()

        ctx.report_progress(0.92, "阶段 3/3: Vocos 声码器波形解码...")
        gen_sig = sess_c.run([out_c[0]], {in_c[0]: noise_out, in_c[1]: ref_signal_len})[0]
        elapsed = time.perf_counter() - t0

        wav_out = np.asarray(gen_sig, dtype=np.float32).reshape(-1)
        # Convert int16-range output to [-1, 1] if decoder returns int16 scale
        if len(wav_out) > 0 and float(np.max(np.abs(wav_out))) > 2.0:
            wav_out = wav_out / 32768.0
        wav_out = np.clip(wav_out, -1.0, 1.0)
        dur = len(wav_out) / float(_MODEL_SR)

        return {
            "audio": (wav_out, _MODEL_SR),
            "info": {
                "推理后端": active_prov,
                "参考人声时长": f"{len(wav24) / float(_MODEL_SR):.2f}s",
                "参考文本来源": prompt_src,
                "参考文本": prompt_text,
                "合成音频时长": f"{dur:.2f}s",
                "采样率": f"{_MODEL_SR} Hz",
                "去噪步数": nfe_steps,
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.2f})",
            },
        }
