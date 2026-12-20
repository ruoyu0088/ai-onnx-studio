"""LaMa (Large Mask Inpainting) 单图去水印 / 去文字 / 去杂物专属 UI."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    ImageMaskPaintInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    SteppedSlider,
)


def run_lama_inpaint(
    session,
    spec,
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    *,
    dilate_px: int = 4,
    feather_px: int = 4,
    keep_unmasked: bool = True,
) -> np.ndarray:
    """Run Carve/LaMa-ONNX on an RGB image + uint8 (0/255) mask, preserving unmasked pixels at full resolution."""
    h, w = rgb.shape[:2]
    mask = (mask_u8 > 127).astype(np.uint8) * 255
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k, iterations=1)

    # Determine expected input size (usually 512x512)
    img_inp = spec.inputs[0]
    mask_inp = spec.inputs[1]
    th = img_inp.shape[2] if (len(img_inp.shape) == 4 and isinstance(img_inp.shape[2], int) and img_inp.shape[2] > 0) else 512
    tw = img_inp.shape[3] if (len(img_inp.shape) == 4 and isinstance(img_inp.shape[3], int) and img_inp.shape[3] > 0) else 512

    img_rs = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mask_rs = (cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)

    img_t = np.transpose(img_rs, (2, 0, 1))[None, ...].astype(np.float32)
    mask_t = mask_rs[None, None, ...].astype(np.float32)

    out = session.run(None, {img_inp.name: img_t, mask_inp.name: mask_t})[0][0]
    out = np.asarray(out, dtype=np.float32)
    if out.ndim == 3 and out.shape[0] == 3:
        out = np.transpose(out, (1, 2, 0))
    if float(np.max(out)) <= 1.5:
        out = out * 255.0
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    out_full = cv2.resize(out_u8, (w, h), interpolation=cv2.INTER_CUBIC)

    if not keep_unmasked:
        return out_full

    alpha = (mask.astype(np.float32) / 255.0)
    if feather_px > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), float(feather_px))
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
    blended = rgb.astype(np.float32) * (1.0 - alpha) + out_full.astype(np.float32) * alpha
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


class LaMaInpaintUI(ModelUI):
    title = "LaMa 图像修复 / 去水印 / 去杂物"
    description = (
        "支持用「自动提取浅色/深色半透明水印 Mask」一键标记满屏水印，也可在大图弹窗中用画笔精确涂抹或 Shift+左键擦除；"
        "推理时仅替换红色遮罩区域，未遮罩部分 100% 保持原图无损分辨率。"
    )

    def build_inputs(self):
        return [
            ImageMaskPaintInput("paint", label="图片与遮罩", preview_height=380.0, tooltip="左键涂抹需消除区域、Shift+左键擦除，或点击一键自动提取半透明水印 Mask"),
            SteppedSlider("dilate_px", label="遮罩外扩 (px)", min_val=0, max_val=20, default=4, step=1, is_int=True, tooltip="将涂抹遮罩向外扩张若干像素，避免半透明边缘残留"),
            SteppedSlider("feather_px", label="边缘羽化 (px)", min_val=0, max_val=15, default=3, step=1, is_int=True, tooltip="修复区域边缘高斯羽化过渡半径"),
            Checkbox("keep_unmasked", label="未遮罩区无损保留", default=True, tooltip="仅替换遮罩区域像素，其余区域 100% 保持原图分辨率"),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="修复前后对比（并排 / 卷帘对比 / 大图弹窗 / 保存 PNG）", height=440.0),
            JsonOutput("info", label="修复统计信息", height=110.0),
        ]

    def run(self, ctx, inputs):
        paint = inputs["paint"]
        rgb = paint.get("image") if isinstance(paint, dict) else None
        mask = paint.get("mask") if isinstance(paint, dict) else None
        if rgb is None:
            raise ValueError("请先选择或粘贴一张图片")
        if mask is None or not np.any(mask > 127):
            raise ValueError("请先点击「自动提取浅色半透明水印 Mask」或用左键在图片上涂抹需要去除的区域")

        out_rgb = run_lama_inpaint(
            ctx.ort_session,
            ctx.spec,
            rgb,
            mask,
            dilate_px=int(inputs["dilate_px"]),
            feather_px=int(inputs["feather_px"]),
            keep_unmasked=bool(inputs["keep_unmasked"]),
        )
        cov = float(np.mean(mask > 127)) * 100.0
        return {
            "compare": (rgb, out_rgb),
            "info": {
                "图像分辨率": f"{rgb.shape[1]} x {rgb.shape[0]}",
                "遮罩覆盖比例": f"{cov:.2f}%",
                "未遮罩区无损保留": bool(inputs["keep_unmasked"]),
            },
        }
