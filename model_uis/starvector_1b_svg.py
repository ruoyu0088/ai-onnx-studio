"""StarVector-1B (ONNX) 端到端图像转 SVG 矢量大模型专属 UI."""

from __future__ import annotations

import io
import os
import time

import numpy as np
from PIL import Image, ImageOps

from ui_sdk import (
    ImageInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    Select,
    SteppedSlider,
    SvgOutput,
)

_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
_EOS = 0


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


class StarVector1BSvgUI(ModelUI):
    title = "StarVector-1B 图像转 SVG 矢量大模型 (ONNX)"
    description = (
        "端到端 1B 视觉语言大模型直接生成干净、语义化的 SVG 矢量代码，"
        "最擅长图标、Logo、简笔画与扁平图形。支持 CUDA GPU 加速、卷帘对比与一键保存 .svg。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput(
                "image",
                label="输入图片",
                allow_camera=False,
                preview_height=300.0,
                tooltip="建议导入简洁图标、Logo、扁平插画或白底线稿（会自动白底补齐为正方形）",
            ),
            SteppedSlider(
                "max_tokens",
                label="最大 Token",
                min_val=256,
                max_val=4096,
                default=2048,
                step=128,
                is_int=True,
                tooltip="生成的 SVG 代码最大长度；简单图标约 300~800，复杂 Logo 建议 2048~3072",
            ),
            SteppedSlider(
                "no_repeat_ngram",
                label="防死循环 N-gram",
                min_val=0,
                max_val=20,
                default=10,
                step=1,
                is_int=True,
                tooltip="禁止连续 N 个 Token 重复出现（0=关闭，默认 10 可彻底根治 c-0.1-0.2... 坐标死循环）",
            ),
            SteppedSlider(
                "rep_penalty",
                label="防复读惩罚",
                min_val=1.00,
                max_val=1.40,
                default=1.05,
                step=0.02,
                tooltip="防止 INT4 模型陷入坐标或渐变标签死循环复读（默认 1.05；若仍复读可调至 1.08~1.15）",
            ),
            SteppedSlider(
                "temperature",
                label="采样温度",
                min_val=0.00,
                max_val=1.00,
                default=0.00,
                step=0.05,
                tooltip="默认 0.00（贪心解码，结构最稳）；若结果不理想可尝试 0.15~0.35 配合更换随机种子",
            ),
            SteppedSlider(
                "seed",
                label="随机种子",
                min_val=0,
                max_val=99999,
                default=42,
                step=1,
                is_int=True,
                tooltip="开启采样温度 (>0) 时生效，换一个数字可重新抽样不同的矢量路径",
            ),
            SteppedSlider(
                "render_size",
                label="预览分辨率",
                min_val=256,
                max_val=1024,
                default=512,
                step=128,
                is_int=True,
                tooltip="右侧对比预览图的光栅化渲染尺寸（不影响导出的矢量 SVG 无限清晰度）",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="推荐开启 CUDA，在 RTX 显卡上自回归生成速度大幅提升",
            ),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="原图 vs SVG 矢量渲染对比（并排 / 卷帘 / 放大 / 导出 PNG）", height=380.0),
            SvgOutput("svg", label="SVG 矢量图直接预览（滚轮缩放 / 切换透明底 / 保存 SVG & 高清 PNG）", height=320.0),
            JsonOutput("info", label="StarVector 生成统计", height=110.0),
        ]

    def _get_bundle(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded
        ensure_cuda_dlls_preloaded()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = ctx.model_dir
        for fn in ("image.onnx", "embed.onnx", "decoder.onnx", "tokenizer.json"):
            if not os.path.isfile(os.path.join(model_dir, fn)):
                raise FileNotFoundError(f"StarVector 目录缺少文件 ({fn}): {model_dir}")

        ck = f"sv1b|{model_dir}|{use_gpu}"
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

        sessions = {
            name: ort.InferenceSession(os.path.join(model_dir, f"{name}.onnx"), sess_options=so, providers=provs)
            for name in ("image", "embed", "decoder")
        }
        ro = ort.RunOptions()
        if is_gpu:
            ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")

        tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        if hasattr(tok, "compile") and not hasattr(tok, "encode"):
            tok = tok.compile()
        bundle = (sessions, ro, tok)
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择或粘贴一张要转为 SVG 矢量的图片")

        max_tokens = int(inputs["max_tokens"])
        no_repeat_n = int(inputs.get("no_repeat_ngram", 10))
        rep_penalty = float(inputs.get("rep_penalty", 1.05))
        temperature = float(inputs.get("temperature", 0.25))
        seed = int(inputs.get("seed", 42))
        render_size = int(inputs["render_size"])
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.05, "正在加载 StarVector-1B ONNX 模型...")
        sessions, ro, tok = self._get_bundle(ctx, use_gpu)
        ctx.check_cancelled()

        sq_im = _pad_square_white(rgb)
        x = np.asarray(sq_im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
        px = ((x.transpose(2, 0, 1) - _MEAN) / _STD)[None].astype(np.float32)

        t0 = time.perf_counter()
        ctx.report_progress(0.12, "正在编码图像视觉特征...")
        prefix = sessions["image"].run(None, {"image": px}, ro)[0]
        prompt = tok.encode("<svg", add_special_tokens=False).ids
        end_seq = tok.encode("</svg>", add_special_tokens=False).ids

        e = sessions["embed"].run(None, {"input_ids": np.asarray([prompt], dtype=np.int64)}, ro)[0].astype(np.float32)
        h = np.concatenate([prefix.astype(np.float32), e], axis=1)

        dec = sessions["decoder"]
        ins = {i.name: i for i in dec.get_inputs()}
        past_names = [n for n in ins if n.startswith("past_key_values.")]
        pk = ins[past_names[0]]
        kv_dim = int(pk.shape[2])
        kv_dt = np.float16 if pk.type == "tensor(float16)" else np.float32
        e_dt = np.float16 if ins["inputs_embeds"].type == "tensor(float16)" else np.float32

        past = [np.zeros((1, 0, kv_dim), dtype=kv_dt)] * len(past_names)
        pos = 0
        out_ids: list[int] = []
        seen_ngrams: dict[tuple[int, ...], set[int]] = {}
        rng = np.random.default_rng(seed)

        for step_i in range(max_tokens):
            ctx.check_cancelled()
            seq_len = h.shape[1]
            feeds = {
                "inputs_embeds": h.astype(e_dt),
                "position_ids": np.arange(pos, pos + seq_len, dtype=np.int64)[None],
                **dict(zip(past_names, past)),
            }
            res = dec.run(None, feeds, ro)
            past = res[1:]
            pos += seq_len
            logits = np.asarray(res[0][0], dtype=np.float32).copy()

            # Hard no-repeat N-gram block: mathematically prevents coordinate/tag infinite loops
            if no_repeat_n >= 2 and len(out_ids) >= no_repeat_n - 1:
                ng_key = tuple(out_ids[-(no_repeat_n - 1):])
                banned = seen_ngrams.get(ng_key)
                if banned:
                    for bt in banned:
                        logits[bt] = -1e9

            # Sliding-window repetition penalty (last 64 tokens) to break coordinate/tag loops
            if rep_penalty > 1.0 and out_ids:
                recent = np.unique(np.asarray(out_ids[-64:], dtype=np.int64))
                v = logits[recent]
                logits[recent] = np.where(v < 0, v * rep_penalty, v / rep_penalty)

            if temperature > 0.02:
                s = logits / temperature
                # Top-k=50 + top-p=0.90 nucleus sampling
                k = min(50, s.shape[0])
                top_idx = np.argpartition(s, -k)[-k:]
                top_s = s[top_idx]
                top_s = top_s - np.max(top_s)
                probs = np.exp(top_s)
                probs /= np.sum(probs)
                order = np.argsort(probs)[::-1]
                probs_s = probs[order]
                idx_s = top_idx[order]
                cum = np.cumsum(probs_s)
                keep = cum <= 0.90
                keep[0] = True
                probs_k = probs_s[keep]
                probs_k /= np.sum(probs_k)
                tok_id = int(rng.choice(idx_s[keep], p=probs_k))
            else:
                tok_id = int(np.argmax(logits))

            if no_repeat_n >= 2 and len(out_ids) >= no_repeat_n - 1:
                ng_key = tuple(out_ids[-(no_repeat_n - 1):])
                seen_ngrams.setdefault(ng_key, set()).add(tok_id)

            if tok_id == _EOS:
                break
            out_ids.append(tok_id)
            if end_seq and out_ids[-len(end_seq):] == end_seq:
                break
            if step_i % 16 == 0:
                ctx.report_progress(0.15 + 0.78 * (step_i / max(1, max_tokens)), f"生成 SVG 代码中 ({step_i + 1}/{max_tokens} tokens)...")
            h = sessions["embed"].run(None, {"input_ids": np.asarray([[tok_id]], dtype=np.int64)}, ro)[0].astype(np.float32)

        from ui_sdk.outputs import _repair_svg_xml

        svg_text = tok.decode(prompt + out_ids, skip_special_tokens=True).strip()
        if "<svg" in svg_text and "</svg>" not in svg_text:
            svg_text = _repair_svg_xml(svg_text)

        ctx.report_progress(0.95, "正在光栅化渲染 SVG 预览...")
        rendered = _rasterize_svg(svg_text, size=render_size)
        orig_sq = np.asarray(sq_im.resize((render_size, render_size), Image.LANCZOS), dtype=np.uint8)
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
