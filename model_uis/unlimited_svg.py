"""Unlimited-SVG (ONNX Q4F16) 百度开源图像重绘 SVG 大模型专属 UI."""

from __future__ import annotations

import io
import json
import os
import time

import numpy as np
from PIL import Image, ImageOps

from ui_sdk import (
    Checkbox,
    ImageInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    Select,
    SteppedSlider,
    SvgOutput,
)


def _pad_square_white(rgb: np.ndarray) -> Image.Image:
    im = Image.fromarray(rgb, mode="RGB")
    w, h = im.size
    m = max(w, h)
    return ImageOps.expand(im, ((m - w) // 2, (m - h) // 2, m - w - (m - w) // 2, m - h - (m - h) // 2), fill=(255, 255, 255))


def _rasterize_svg(svg_str: str, size: int = 512) -> np.ndarray | None:
    if not svg_str or "<svg" not in svg_str:
        return None
    try:
        import resvg_py
        from ui_sdk.outputs import _repair_svg_xml
        try:
            png = resvg_py.svg_to_bytes(svg_string=svg_str, width=size, height=size, dpi=96.0)
        except Exception:
            png = resvg_py.svg_to_bytes(svg_string=_repair_svg_xml(svg_str), width=size, height=size, dpi=96.0)
        im = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return np.asarray(bg, dtype=np.uint8)
    except Exception:
        return None


class UnlimitedSvgUI(ModelUI):
    title = "Unlimited-SVG 百度开源图像重绘 SVG 大模型 (ONNX)"
    description = (
        "百度开源 Unlimited-SVG 量化 ONNX 版（DeepEncoder 视觉编码器 + DeepseekV2-MoE 解码器），"
        "将输入图片重绘为结构化可编辑 SVG。支持 CUDA GPU 加速、贪心/采样切换与一键保存 .svg。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput(
                "image",
                label="输入图片",
                allow_camera=False,
                preview_height=300.0,
                tooltip="输入任意位图（透明图会自动白底合成，并补齐为正方形画布）",
            ),
            SteppedSlider(
                "max_tokens",
                label="最大 Token",
                min_val=512,
                max_val=8192,
                default=2048,
                step=256,
                is_int=True,
                tooltip="生成的 SVG 最大 Token 长度；简单图 1024~2048，复杂图可调至 4096+",
            ),
            Checkbox(
                "do_sample",
                label="启用随机采样 (照片推荐)",
                default=False,
                tooltip="图标/流程图建议关闭（贪心解码最稳）；自然照片建议勾选并配合温度 0.5~0.8",
            ),
            SteppedSlider(
                "temperature",
                label="采样温度",
                min_val=0.20,
                max_val=1.20,
                default=0.60,
                step=0.05,
                tooltip="仅在勾选「启用随机采样」时生效",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="推荐使用 CUDA GPU 加速",
            ),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="原图 vs SVG 矢量渲染对比（并排 / 卷帘 / 放大 / 导出 PNG）", height=380.0),
            SvgOutput("svg", label="SVG 矢量图直接预览（滚轮缩放 / 切换透明底 / 保存 SVG & 高清 PNG）", height=320.0),
            JsonOutput("info", label="Unlimited-SVG 生成统计", height=110.0),
        ]

    def _resolve_dirs(self, ctx) -> tuple[str, str]:
        d = ctx.model_dir
        if os.path.basename(d).lower() == "onnx":
            return os.path.dirname(d), d
        sub = os.path.join(d, "onnx")
        return d, (sub if os.path.isdir(sub) else d)

    def _get_bundle(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded
        ensure_cuda_dlls_preloaded()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root_dir, onnx_dir = self._resolve_dirs(ctx)
        p_vis = next((os.path.join(onnx_dir, f) for f in ("vision_encoder_fp16.onnx", "vision_encoder.onnx") if os.path.isfile(os.path.join(onnx_dir, f))), "")
        p_emb = next((os.path.join(onnx_dir, f) for f in ("embed_tokens_q4f16.onnx", "embed_tokens_q4.onnx", "embed_tokens_fp16.onnx") if os.path.isfile(os.path.join(onnx_dir, f))), "")
        p_dec = next((os.path.join(onnx_dir, f) for f in ("decoder_model_merged_q4f16.onnx", "decoder_model_merged_q4.onnx") if os.path.isfile(os.path.join(onnx_dir, f))), "")
        p_tok = os.path.join(root_dir, "tokenizer.json")
        p_cfg = os.path.join(root_dir, "config.json")
        p_pre = os.path.join(root_dir, "preprocessor_config.json")

        for name, p in [("vision_encoder*.onnx", p_vis), ("embed_tokens*.onnx", p_emb), ("decoder_model_merged*.onnx", p_dec), ("tokenizer.json", p_tok)]:
            if not p or not os.path.isfile(p):
                raise FileNotFoundError(f"Unlimited-SVG 目录缺少文件 ({name}): {root_dir}")

        ck = f"unlim_svg|{onnx_dir}|{p_dec}|{use_gpu}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        avail = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in avail:
            provs: list = [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
            is_gpu = True
        else:
            provs = ["CPUExecutionProvider"]
            is_gpu = False

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 8) - 2))

        vis = ort.InferenceSession(p_vis, sess_options=so, providers=provs)
        emb = ort.InferenceSession(p_emb, sess_options=so, providers=provs)
        dec = ort.InferenceSession(p_dec, sess_options=so, providers=provs)
        ro = ort.RunOptions()
        if is_gpu:
            ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")

        tok = Tokenizer.from_file(p_tok)
        if hasattr(tok, "compile") and not hasattr(tok, "encode"):
            tok = tok.compile()
        cfg = json.loads(open(p_cfg, encoding="utf-8").read()) if os.path.isfile(p_cfg) else {}
        pre = json.loads(open(p_pre, encoding="utf-8").read()) if os.path.isfile(p_pre) else {}
        bundle = (vis, emb, dec, ro, tok, cfg, pre)
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择或粘贴一张要重绘为 SVG 的图片")

        max_tokens = int(inputs["max_tokens"])
        do_sample = bool(inputs["do_sample"])
        temp = float(inputs["temperature"])
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.05, "正在加载 Unlimited-SVG ONNX 模型...")
        vis, emb, dec, ro, tok, cfg, pre = self._get_bundle(ctx, use_gpu)
        ctx.check_cancelled()

        img_size = int(cfg.get("vision_config", {}).get("image_size", 2048))
        mean = np.array(pre.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)[:, None, None]
        std = np.array(pre.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)[:, None, None]
        img_tok_id = int(cfg.get("image_token_index", 128815))
        eos_id = int(cfg.get("eos_token_id", 1))

        t0 = time.perf_counter()
        sq_im = _pad_square_white(rgb)
        arr = np.asarray(sq_im.resize((img_size, img_size), Image.BICUBIC), dtype=np.float32) / 255.0
        px = ((arr.transpose(2, 0, 1) - mean) / std)[None]

        vis_in = vis.get_inputs()[0]
        vis_dt = np.float16 if "float16" in str(vis_in.type) else np.float32
        ctx.report_progress(0.12, f"正在编码 {img_size}x{img_size} 图像视觉特征...")
        vis_feats = vis.run(None, {vis_in.name: px.astype(vis_dt)}, ro)[0]
        if vis_feats.ndim == 2:
            vis_feats = vis_feats[None, :, :]
        n_vis_tokens = int(vis_feats.shape[1])
        ctx.check_cancelled()

        # Build prompt token IDs: [BOS] + [<image> * n_vis_tokens] + " SVG:"
        bos_id = int(cfg.get("bos_token_id", 0))
        suffix_ids = tok.encode(" SVG:", add_special_tokens=False).ids
        prompt_ids = [bos_id] + [img_tok_id] * n_vis_tokens + suffix_ids
        input_ids = np.array([prompt_ids], dtype=np.int64)

        emb_in = emb.get_inputs()[0].name
        inputs_embeds = emb.run(None, {emb_in: input_ids}, ro)[0]
        img_mask = input_ids[0] == img_tok_id
        inputs_embeds[0, img_mask] = vis_feats[0].astype(inputs_embeds.dtype)

        dec_ins = {i.name: i for i in dec.get_inputs()}
        past_names = [n for n in dec_ins if n.startswith("past_key_values.")]
        pk0 = dec_ins[past_names[0]]
        kv_dt = np.float16 if "float16" in str(pk0.type) else np.float32
        emb_dt = np.float16 if "float16" in str(dec_ins["inputs_embeds"].type) else np.float32
        n_heads = int(pk0.shape[1]) if isinstance(pk0.shape[1], int) else int(cfg.get("text_config", {}).get("num_key_value_heads", 10))
        head_dim = int(pk0.shape[3]) if isinstance(pk0.shape[3], int) else int(cfg.get("text_config", {}).get("head_dim", 128))

        past = {n: np.zeros((1, n_heads, 0, head_dim), dtype=kv_dt) for n in past_names}
        total_len = input_ids.shape[1]
        pos = 0
        out_ids: list[int] = []
        end_seq = tok.encode("</svg>", add_special_tokens=False).ids
        rng = np.random.default_rng()

        for step_i in range(max_tokens):
            ctx.check_cancelled()
            seq_len = inputs_embeds.shape[1]
            feeds: dict[str, np.ndarray] = {
                "inputs_embeds": inputs_embeds.astype(emb_dt),
                "attention_mask": np.ones((1, total_len), dtype=np.int64),
                **past,
            }
            if "position_ids" in dec_ins:
                feeds["position_ids"] = np.arange(pos, pos + seq_len, dtype=np.int64)[None]

            res = dec.run(None, feeds, ro)
            logits = res[0][0, -1, :].astype(np.float32)
            for idx_p, pname in enumerate(past_names):
                past[pname] = res[1 + idx_p]

            if do_sample and temp > 0.05:
                s = logits / temp
                s = s - np.max(s)
                probs = np.exp(s)
                probs /= np.sum(probs)
                tok_id = int(rng.choice(len(probs), p=probs))
            else:
                tok_id = int(np.argmax(logits))

            if tok_id == eos_id:
                break
            out_ids.append(tok_id)
            if end_seq and out_ids[-len(end_seq):] == end_seq:
                break
            if step_i % 16 == 0:
                ctx.report_progress(0.18 + 0.76 * (step_i / max(1, max_tokens)), f"重绘 SVG 中 ({step_i + 1}/{max_tokens} tokens)...")

            pos += seq_len
            total_len += 1
            inputs_embeds = emb.run(None, {emb_in: np.array([[tok_id]], dtype=np.int64)}, ro)[0]

        from ui_sdk.outputs import _repair_svg_xml

        svg_text = tok.decode(out_ids, skip_special_tokens=True).strip()
        if "<svg" in svg_text:
            svg_text = svg_text[svg_text.index("<svg"):]
            if "</svg>" not in svg_text:
                svg_text = _repair_svg_xml(svg_text)

        ctx.report_progress(0.96, "正在光栅化渲染 SVG 预览...")
        rendered = _rasterize_svg(svg_text, size=512)
        orig_sq = np.asarray(sq_im.resize((512, 512), Image.LANCZOS), dtype=np.uint8)
        elapsed = time.perf_counter() - t0

        return {
            "compare": (orig_sq, rendered) if rendered is not None else orig_sq,
            "svg": svg_text,
            "info": {
                "推理后端": dec.get_providers()[0],
                "生成 Token 数": len(out_ids),
                "SVG 字符数": len(svg_text),
                "渲染预览有效": rendered is not None,
                "生成耗时": f"{elapsed:.2f}s",
            },
        }
