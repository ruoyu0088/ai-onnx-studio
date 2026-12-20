"""OmniSVG 1.1 4B (ONNX) 图像/文字转 SVG 矢量大模型专属 UI."""

from __future__ import annotations

import importlib.util
import io
import os
import time

import numpy as np
from PIL import Image

from ui_sdk import (
    ImageInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    Select,
    SteppedSlider,
    SvgOutput,
)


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


class OmniSVG4BSvgUI(ModelUI):
    title = "OmniSVG 1.1 4B 图像/文字转 SVG 矢量大模型 (ONNX)"
    description = (
        "基于 Qwen2.5-VL 4B 的端到端多模态矢量大模型，同时支持「图像转 SVG」和「纯文字描述生成 SVG」，"
        "对复杂插画、动漫角色和彩色图标均有极强还原力（RTX 4060 8GB 推荐使用 INT4 量化版）。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput(
                "image",
                label="输入图片 (可选)",
                allow_camera=False,
                preview_height=290.0,
                tooltip="提供图片时执行「图像转 SVG」；留空时使用下方英文/中文提示词执行「文字生成 SVG」",
            ),
            MultilineTextInput(
                "prompt",
                label="文字提示词 (留空图生矢量)",
                default="A flat vector icon of a smiling red fox, clean curves, centered.",
                height=72.0,
                tooltip="仅在上方未选择图片时生效（建议使用英文描述，效果最稳定）",
            ),
            SteppedSlider(
                "num_candidates",
                label="候选采样数",
                min_val=1,
                max_val=4,
                default=1,
                step=1,
                is_int=True,
                tooltip="同时并行采样候选数；8GB 显存建议先用 1（最省显存最快），追求更高成功率可设 2",
            ),
            SteppedSlider(
                "max_tokens",
                label="最大 Token",
                min_val=256,
                max_val=1536,
                default=1024,
                step=128,
                is_int=True,
                tooltip="矢量指令序列最大长度，复杂插画可调至 1536",
            ),
            SteppedSlider(
                "temperature",
                label="采样温度",
                min_val=0.10,
                max_val=1.00,
                default=0.35,
                step=0.05,
                tooltip="图像转 SVG 推荐 0.30 左右更忠实原图；文字生成推荐 0.50~0.60 更有创意",
            ),
            SteppedSlider(
                "seed",
                label="随机种子",
                min_val=0,
                max_val=99999,
                default=42,
                step=1,
                is_int=True,
                tooltip="更换随机种子可重新生成不同路径布局的 SVG 候选",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="4B 模型强烈建议使用 CUDA GPU 加速",
            ),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="原图 vs SVG 矢量渲染对比（并排 / 卷帘 / 放大 / 导出 PNG）", height=380.0),
            SvgOutput("svg", label="SVG 矢量图直接预览（滚轮缩放 / 切换透明底 / 保存 SVG & 高清 PNG）", height=320.0),
            JsonOutput("info", label="OmniSVG 生成统计", height=115.0),
        ]

    def _get_engine(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded
        ensure_cuda_dlls_preloaded()

        model_dir = ctx.model_dir
        pipe_path = os.path.join(model_dir, "pipeline.py")
        if not os.path.isfile(pipe_path):
            raise FileNotFoundError(f"OmniSVG 目录缺少官方推理脚本 pipeline.py: {model_dir}")
        for fn in ("decoder.onnx", "vision.onnx", "tokenizer.json"):
            if not os.path.isfile(os.path.join(model_dir, fn)):
                raise FileNotFoundError(f"OmniSVG 目录缺少文件 ({fn}): {model_dir}")

        ck = f"omnisvg4b|{model_dir}|{use_gpu}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        spec = importlib.util.spec_from_file_location("omnisvg_local_pipeline", pipe_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        engine = mod.OmniSVG(model_dir, provider="cuda" if use_gpu else "cpu", keep_vision=False)
        if hasattr(engine, "tok") and hasattr(engine.tok, "compile") and not hasattr(engine.tok, "encode"):
            engine.tok = engine.tok.compile()
        bundle = (mod, engine)
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        rgb = inputs.get("image")
        prompt = str(inputs.get("prompt") or "").strip()
        if rgb is None and not prompt:
            raise ValueError("请先导入一张图片（图像转 SVG），或填写文字提示词（文字生成 SVG）")

        num_cand = int(inputs["num_candidates"])
        max_tokens = int(inputs["max_tokens"])
        temp = float(inputs["temperature"])
        seed = int(inputs["seed"])
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.05, "正在加载 OmniSVG 1.1 4B ONNX 模型...")
        mod, engine = self._get_engine(ctx, use_gpu)
        ctx.check_cancelled()

        t0 = time.perf_counter()
        pil_img = Image.fromarray(rgb, mode="RGB") if rgb is not None else None
        subtype = "image" if pil_img is not None else mod.text_subtype(prompt)
        params = {**mod.TASKS[subtype], "temperature": temp}

        ctx.report_progress(0.15, "正在编码输入特征..." if pil_img is not None else "正在构建文本提示...")
        ids, x, pos = engine.inputs(prompt=None if pil_img is not None else prompt, image=pil_img)
        ctx.check_cancelled()

        # Run token generation loop with live progress + cancellation support
        rng = np.random.default_rng(seed)
        n_seq = max(1, num_cand)
        logits, cache = engine._bind_step(x.astype(np.float32), pos, engine._empty_cache())
        if n_seq > 1:
            cache = engine._repeat_cache(cache, n_seq)
            logits = np.repeat(logits, n_seq, 0)
        hist = np.repeat(np.asarray(ids, np.int64)[None], n_seq, 0)
        nxt = int(pos.max()) + 1
        done = np.zeros(n_seq, dtype=bool)

        for step_i in range(max_tokens):
            ctx.check_cancelled()
            pr = mod.process_logits(logits, hist, **params)
            tok = mod.draw(pr, rng.random(n_seq))
            tok = np.where(done, mod.PAD, tok)
            hist = np.concatenate([hist, tok[:, None]], axis=1)
            done |= tok == mod.EOS
            if step_i % 16 == 0:
                ctx.report_progress(0.20 + 0.72 * (step_i / max(1, max_tokens)), f"生成矢量指令中 ({step_i + 1}/{max_tokens} tokens)...")
            if done.all():
                break
            e = engine.embed(tok[:, None])
            logits, cache = engine._bind_step(e.astype(np.float32), np.full((3, n_seq, 1), nxt, np.int64), cache)
            nxt += 1

        ctx.report_progress(0.94, "正在解码矢量路径并渲染预览...")
        seqs = hist[:, len(ids):]
        best_svg = ""
        best_paths = 0
        for seq in seqs:
            svg, n_paths = mod.tokens_to_svg(seq)
            if svg and n_paths > best_paths:
                best_svg = svg
                best_paths = n_paths
            if svg and mod.is_valid(svg, mod.render(svg, size=256), subtype):
                best_svg = svg
                best_paths = n_paths
                break

        if not best_svg:
            raise RuntimeError("本次采样未生成有效 SVG 路径，请尝试更换随机种子或调大最大 Token 数")

        rendered = _rasterize_svg(best_svg, size=512)
        elapsed = time.perf_counter() - t0

        if pil_img is not None and rendered is not None:
            orig_sq = np.asarray(mod.prepare_image(pil_img).resize((512, 512), Image.LANCZOS), dtype=np.uint8)
            cmp_out: object = (orig_sq, rendered)
        else:
            cmp_out = rendered

        return {
            "compare": cmp_out,
            "svg": best_svg,
            "info": {
                "模式": "图像转 SVG" if pil_img is not None else "文字生成 SVG",
                "推理后端": engine.s["decoder"].get_providers()[0],
                "生成路径数": best_paths,
                "SVG 字符数": len(best_svg),
                "生成耗时": f"{elapsed:.2f}s",
            },
        }
