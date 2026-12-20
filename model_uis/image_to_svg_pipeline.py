"""多模型管线：AI 抠图 (RMBG-1.4) / 超分锐化 (Swin2SR) + VTracer 高精度彩色贝塞尔 SVG 矢量化."""

from __future__ import annotations

import io
import os
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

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


def _run_rmbg_alpha(ctx, rgb: np.ndarray) -> np.ndarray:
    """Run local RMBG-1.4 ONNX model to obtain a clean uint8 alpha matte (H, W)."""
    entry = ctx.get_model("rmbg_1_4")
    if entry is None or not entry.exists:
        raise FileNotFoundError("未找到 RMBG-1.4 抠图模型，请先前往「模型探索 (HF)」一键下载，或取消勾选「AI 抠图去背景」")
    from core.runtime import get_runtime_manager
    rt = get_runtime_manager()
    sess, _ = rt.get_session(entry.model_path)
    h, w = rgb.shape[:2]
    inp = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    inp = (inp - 0.5) / 1.0
    x = np.transpose(inp, (2, 0, 1))[None, ...]
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: x})[0]
    mask = np.squeeze(out).astype(np.float32)
    mn, mx = float(mask.min()), float(mask.max())
    if mx > mn:
        mask = (mask - mn) / (mx - mn)
    mask_u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    return cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR)


def _run_swin2sr_2x(ctx, rgb: np.ndarray) -> np.ndarray:
    """Run local Swin2SR 2x ONNX model to sharpen blurry low-res logos before tracing."""
    entry = ctx.get_model("swin2sr_classical_x2")
    if entry is None or not entry.exists:
        raise FileNotFoundError("未找到 Swin2SR 2x 超分模型，请先前往「模型探索 (HF)」下载，或取消勾选「AI 2x 锐化」")
    from core.runtime import get_runtime_manager
    from model_uis.swin2sr_classical_x2 import _run_tiled_sr
    rt = get_runtime_manager()
    sess, _ = rt.get_session(entry.model_path)
    return _run_tiled_sr(sess, rgb, scale=2, tile_size=256, overlap=16)


def _rasterize_svg(svg_str: str, w: int, h: int) -> np.ndarray | None:
    if not svg_str or "<svg" not in svg_str:
        return None
    try:
        import resvg_py
        max_side = 1024
        if max(w, h) > max_side:
            sc = max_side / float(max(w, h))
            rw, rh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
        else:
            rw, rh = max(1, w), max(1, h)
        png = resvg_py.svg_to_bytes(svg_string=svg_str, width=rw, height=rh, dpi=96.0)
        im = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return np.asarray(bg, dtype=np.uint8)
    except Exception:
        return None


class ImageToSvgPipelineUI(ModelUI):
    title = "AI 抠图/超分 + VTracer 图像转 SVG 矢量"
    description = (
        "实用级高精度图像转矢量管线：可选先用 RMBG-1.4 自动抠出主体去背景、或用 Swin2SR 2x 锐化低清 Logo，"
        "再经 Rust 高速 VTracer 引擎毫秒级拟合成平滑彩色/单色贝塞尔 SVG 矢量图（图标、插画、真人照片通吃）。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput(
                "image",
                label="输入图片",
                allow_camera=False,
                preview_height=290.0,
                tooltip="支持图标、Logo、插画、动漫图以及真人照片",
            ),
            Checkbox(
                "use_rmbg",
                label="AI 抠图去背景",
                default=False,
                tooltip="先调用本地 RMBG-1.4 自动去除照片背景，只把前景主体转为透明底 SVG",
            ),
            Checkbox(
                "use_sr",
                label="AI 2x 锐化预处理",
                default=False,
                tooltip="低清模糊或带 JPEG 锯齿的 Logo/图标可开启（需已下载 Swin2SR 2x）",
            ),
            SteppedSlider(
                "smooth_level",
                label="插画平滑预处理",
                min_val=0,
                max_val=5,
                default=0,
                step=1,
                is_int=True,
                tooltip="0=原图直出；真人照片建议设为 1~3（双边滤波抚平皮肤噪点，矢量色块更干净简洁）",
            ),
            Select(
                "colormode",
                label="色彩模式",
                options=["彩色多层 (color)", "黑白单色 (binary)"],
                default=0,
                tooltip="彩色 Logo/插画/照片选 color；纯黑白图标/印章/线稿选 binary",
            ),
            Select(
                "hierarchical",
                label="路径叠层",
                options=["叠层无白缝 (stacked)", "镂空无重叠 (cutout)"],
                default=0,
                tooltip="stacked 色块重叠铺底渲染无白缝；cutout 互不重叠，方便在 Illustrator/Figma 里单独编辑每块路径",
            ),
            Select(
                "mode",
                label="曲线拟合",
                options=["平滑贝塞尔 (spline)", "折线多边形 (polygon)", "像素块 (none)"],
                default=0,
                tooltip="绝大多数场景推荐平滑贝塞尔曲线 (spline)",
            ),
            SteppedSlider(
                "color_precision",
                label="色彩精度",
                min_val=1,
                max_val=8,
                default=6,
                step=1,
                is_int=True,
                tooltip="越大颜色越接近原图（1~4 偏极简扁平海报风，5~7 偏精细还原）",
            ),
            SteppedSlider(
                "layer_difference",
                label="色层合并",
                min_val=1,
                max_val=64,
                default=16,
                step=2,
                is_int=True,
                tooltip="颜色梯度合并阈值；调大（如 24~48）可显著减少路径数量与 SVG 文件体积",
            ),
            SteppedSlider(
                "filter_speckle",
                label="噪点过滤",
                min_val=0,
                max_val=64,
                default=4,
                step=2,
                is_int=True,
                tooltip="丢弃小于该像素面积的碎点噪斑；照片或扫描图建议调到 8~24",
            ),
            SteppedSlider(
                "corner_threshold",
                label="拐角阈值",
                min_val=10,
                max_val=120,
                default=60,
                step=5,
                is_int=True,
                tooltip="小于此角度视为尖角，大于此角度平滑为曲线（60 为通用推荐）",
            ),
            SteppedSlider(
                "path_precision",
                label="坐标精度",
                min_val=1,
                max_val=8,
                default=3,
                step=1,
                is_int=True,
                tooltip="SVG 路径坐标小数位数（2~3 体积小且足够清晰）",
            ),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="原图 vs SVG 矢量渲染对比（并排 / 卷帘 / 放大 / 导出 PNG）", height=360.0),
            SvgOutput("svg", label="SVG 矢量图直接预览（滚轮缩放 / 切换透明底 / 保存 SVG & 高清 PNG）", height=340.0),
            JsonOutput("info", label="矢量化统计信息", height=120.0),
        ]

    def run(self, ctx, inputs):
        import vtracer

        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择或粘贴一张要转为 SVG 矢量的图片")

        use_rmbg = bool(inputs["use_rmbg"])
        use_sr = bool(inputs["use_sr"])
        smooth_lvl = int(inputs["smooth_level"])
        cm_str = str(inputs["colormode"])
        colormode = "binary" if "binary" in cm_str else "color"
        hier_str = str(inputs["hierarchical"])
        hierarchical = "cutout" if "cutout" in hier_str else "stacked"
        mode_str = str(inputs["mode"])
        mode = "polygon" if "polygon" in mode_str else ("none" if "none" in mode_str else "spline")

        color_prec = int(inputs["color_precision"])
        layer_diff = int(inputs["layer_difference"])
        speckle = int(inputs["filter_speckle"])
        corner_th = int(inputs["corner_threshold"])
        path_prec = int(inputs["path_precision"])

        t0 = time.perf_counter()
        work_rgb = rgb.copy()
        alpha_u8: np.ndarray | None = None
        steps_used: list[str] = []

        if use_sr:
            ctx.report_progress(0.10, "步骤 1/3: Swin2SR 2x 清晰化预处理...")
            work_rgb = _run_swin2sr_2x(ctx, work_rgb)
            steps_used.append("Swin2SR-2x")
            ctx.check_cancelled()

        if use_rmbg:
            ctx.report_progress(0.35, "步骤 2/3: RMBG-1.4 AI 抠图去背景...")
            alpha_u8 = _run_rmbg_alpha(ctx, work_rgb)
            steps_used.append("RMBG-1.4")
            ctx.check_cancelled()

        if smooth_lvl > 0:
            d = 5 + smooth_lvl * 2
            sigma = 35.0 + smooth_lvl * 22.0
            for _ in range(min(3, 1 + smooth_lvl // 2)):
                work_rgb = cv2.bilateralFilter(work_rgb, d, sigma, sigma)
            steps_used.append(f"平滑x{smooth_lvl}")

        ctx.report_progress(0.65, "步骤 3/3: VTracer 高速贝塞尔矢量化...")
        h, w = work_rgb.shape[:2]
        if alpha_u8 is not None:
            rgba = np.dstack([work_rgb, alpha_u8])
            pil_in = Image.fromarray(rgba, mode="RGBA")
        else:
            pil_in = Image.fromarray(work_rgb, mode="RGB")

        with tempfile.TemporaryDirectory(prefix="vtracer_") as td:
            in_png = os.path.join(td, "in.png")
            out_svg = os.path.join(td, "out.svg")
            pil_in.save(in_png, format="PNG")
            # Pass positional args for full Python 3.14 PyO3 ABI compatibility
            vtracer.convert_image_to_svg_py(
                in_png,
                out_svg,
                colormode,
                hierarchical,
                mode,
                speckle,
                color_prec,
                layer_diff,
                corner_th,
                4.0,
                10,
                45,
                path_prec,
            )
            with open(out_svg, "r", encoding="utf-8") as f:
                svg_text = f.read()

        ctx.check_cancelled()
        ctx.report_progress(0.90, "正在渲染高精度对比预览...")
        rendered = _rasterize_svg(svg_text, w, h)
        if rendered is not None:
            rh, rw = rendered.shape[:2]
            orig_cmp = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA) if rgb.shape[:2] != (rh, rw) else rgb
            cmp_out: object = (orig_cmp, rendered)
        else:
            cmp_out = rgb

        elapsed = time.perf_counter() - t0
        n_paths = svg_text.count("<path")

        return {
            "compare": cmp_out,
            "svg": svg_text,
            "info": {
                "预处理步骤": " -> ".join(steps_used) if steps_used else "原图直出",
                "输入尺寸": f"{w} x {h}",
                "生成路径数": n_paths,
                "SVG 文件大小": f"{len(svg_text.encode('utf-8')) / 1024.0:.1f} KB",
                "总耗时": f"{elapsed:.2f}s",
            },
        }
