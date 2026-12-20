"""Swin2SR 真实画质修复 + 4x 图像超分辨率专属 UI（支持开关分块、自定义分块大小与卷帘对比）."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    ImageInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    SteppedSlider,
)


def _feather_weight(h: int, w: int, overlap: int) -> np.ndarray:
    """Create a 2D smooth linear feathering mask so overlapping tiles blend seamlessly."""
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ov_y = min(overlap, h // 3)
    ov_x = min(overlap, w // 3)
    if ov_y > 0:
        ramp = np.linspace(0.05, 1.0, ov_y, dtype=np.float32)
        wy[:ov_y] = ramp
        wy[-ov_y:] = ramp[::-1]
    if ov_x > 0:
        ramp = np.linspace(0.05, 1.0, ov_x, dtype=np.float32)
        wx[:ov_x] = ramp
        wx[-ov_x:] = ramp[::-1]
    return (wy[:, None] * wx[None, :])[:, :, None]


def _run_sr_patch(session, inp_spec, patch_rgb: np.ndarray, pad_multiple: int = 8) -> tuple[np.ndarray, int]:
    """Run ONNX super-resolution on a single RGB uint8 patch. Returns (out_rgb_float01, scale)."""
    h, w = patch_rgb.shape[:2]
    # Check if model requires fixed spatial dimensions
    fixed_h = inp_spec.shape[2] if (len(inp_spec.shape) == 4 and isinstance(inp_spec.shape[2], int) and inp_spec.shape[2] > 0) else 0
    fixed_w = inp_spec.shape[3] if (len(inp_spec.shape) == 4 and isinstance(inp_spec.shape[3], int) and inp_spec.shape[3] > 0) else 0

    if fixed_h > 0 and fixed_w > 0:
        in_img = cv2.resize(patch_rgb, (fixed_w, fixed_h), interpolation=cv2.INTER_CUBIC)
        ph, pw = 0, 0
    else:
        ph = (pad_multiple - (h % pad_multiple)) % pad_multiple if pad_multiple > 1 else 0
        pw = (pad_multiple - (w % pad_multiple)) % pad_multiple if pad_multiple > 1 else 0
        in_img = cv2.copyMakeBorder(patch_rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else patch_rgb

    arr = in_img.astype(np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]
    if inp_spec.short_dtype == "float16":
        tensor = tensor.astype(np.float16)
    else:
        tensor = tensor.astype(np.float32)

    raw = session.run(None, {inp_spec.name: tensor})[0]
    out = np.asarray(raw[0], dtype=np.float32)
    if out.ndim == 3 and out.shape[0] in (1, 3, 4):
        out = np.transpose(out, (1, 2, 0))
    if out.ndim == 3 and out.shape[2] > 3:
        out = out[:, :, :3]
    # Normalize if model outputs [0, 255] instead of [0, 1]
    if float(np.max(out)) > 2.0:
        out = out / 255.0
    out = np.clip(out, 0.0, 1.0)

    oh, ow = out.shape[:2]
    if fixed_h > 0 and fixed_w > 0:
        scale = max(1, int(round(oh / float(fixed_h))))
        out = cv2.resize(out, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    else:
        scale = max(1, int(round(oh / float(h + ph))))
        out = out[: h * scale, : w * scale, :]
    return out, scale


class TiledSuperResUI(ModelUI):
    title = "Swin2SR 真实画质修复 + 4x 图像超分辨率"
    description = (
        "对低清、压缩模糊图片进行画质修复与超分辨率放大。可在下方自由开关「分块超分 (Tiling)」"
        "并调节分块大小与重叠羽化像素，大图不爆显存且无拼缝；右侧支持原图/结果卷帘对比与保存 PNG。"
    )
    pad_multiple: int = 8
    default_tile_size: int = 192

    def build_inputs(self):
        return [
            ImageInput("image", label="输入图片", allow_camera=True, preview_height=380.0, tooltip="选择或 Ctrl+V 粘贴需要清晰化/放大的低清图片"),
            Checkbox("enable_tiling", label="启用分块处理", default=True, tooltip="开启后按块切分推理再羽化拼接，避免大图爆显存或卡顿"),
            SteppedSlider("tile_size", label="分块大小 (px)", min_val=64, max_val=1024, default=self.default_tile_size, step=32, is_int=True, tooltip="每块边长（像素）；越大速度越快但显存占用越高"),
            SteppedSlider("tile_overlap", label="重叠羽化 (px)", min_val=0, max_val=64, default=16, step=4, is_int=True, tooltip="相邻分块的重叠融合像素，消除拼接缝隙"),
            Checkbox("keep_orig_size", label="保持原分辨率", default=False, tooltip="仅做画质修复：超分放大后缩回原尺寸，不增大图片像素"),
            SteppedSlider("blend", label="混合强度", min_val=0.10, max_val=1.00, default=1.00, step=0.05, tooltip="1.0 = 100% 使用修复结果；调低可与原图融合减弱锐化感"),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="修复前后对比（支持并排 / 卷帘对比 / 放大细节 / 保存 PNG）", height=440.0),
            JsonOutput("info", label="分辨率与分块处理统计", height=130.0),
        ]

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择、粘贴或抓拍一张需要修复/放大的图片")

        enable_tiling = bool(inputs["enable_tiling"])
        tile_size = max(64, int(inputs["tile_size"]))
        overlap = max(0, min(tile_size // 2, int(inputs["tile_overlap"])))
        keep_orig = bool(inputs["keep_orig_size"])
        blend = float(inputs["blend"])

        inp_spec = ctx.spec.inputs[0]
        h, w = rgb.shape[:2]
        tiles_run = 0

        if not enable_tiling or (h <= tile_size and w <= tile_size):
            out_f, scale = _run_sr_patch(ctx.ort_session, inp_spec, rgb, pad_multiple=self.pad_multiple)
            tiles_run = 1
        else:
            stride = max(16, tile_size - overlap)
            ys = list(range(0, max(1, h - tile_size + 1), stride))
            if not ys or ys[-1] + tile_size < h:
                ys.append(max(0, h - tile_size))
            xs = list(range(0, max(1, w - tile_size + 1), stride))
            if not xs or xs[-1] + tile_size < w:
                xs.append(max(0, w - tile_size))

            acc = None
            wsum = None
            scale = 1
            total_tiles = len(ys) * len(xs)
            for y0 in ys:
                y1 = min(h, y0 + tile_size)
                for x0 in xs:
                    ctx.check_cancelled()
                    x1 = min(w, x0 + tile_size)
                    ctx.report_progress(tiles_run / max(1, total_tiles), f"超分块 {tiles_run + 1}/{total_tiles}")
                    patch = rgb[y0:y1, x0:x1]
                    out_p, scale = _run_sr_patch(ctx.ort_session, inp_spec, patch, pad_multiple=self.pad_multiple)
                    tiles_run += 1
                    if acc is None:
                        acc = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
                        wsum = np.zeros((h * scale, w * scale, 1), dtype=np.float32)
                    oy0, oy1 = y0 * scale, y1 * scale
                    ox0, ox1 = x0 * scale, x1 * scale
                    wt = _feather_weight(oy1 - oy0, ox1 - ox0, overlap * scale)
                    acc[oy0:oy1, ox0:ox1] += out_p * wt
                    wsum[oy0:oy1, ox0:ox1] += wt

            out_f = np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 1.0)

        out_rgb = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)

        if keep_orig:
            out_rgb = cv2.resize(out_rgb, (w, h), interpolation=cv2.INTER_AREA)

        if blend < 0.999:
            ref = rgb if out_rgb.shape[:2] == (h, w) else cv2.resize(rgb, (out_rgb.shape[1], out_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
            out_rgb = np.clip(ref.astype(np.float32) * (1.0 - blend) + out_rgb.astype(np.float32) * blend, 0, 255).astype(np.uint8)

        oh, ow = out_rgb.shape[:2]
        return {
            "compare": (rgb, out_rgb),
            "info": {
                "输入分辨率": f"{w} x {h}",
                "输出分辨率": f"{ow} x {oh}",
                "模型倍率": f"{scale}x",
                "分块模式": "开启" if (enable_tiling and tiles_run > 1) else "关闭 (整图推理)",
                "分块大小": f"{tile_size} px (重叠 {overlap} px)",
                "实际处理块数": tiles_run,
                "仅画质修复(保持原尺寸)": keep_orig,
            },
        }
