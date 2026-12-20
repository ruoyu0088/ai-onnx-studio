"""GFPGAN v1.4 模糊人脸 / 老照片画质修复专属 UI（可联动本地 YuNet 自动检测整图人脸并融合）."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    ImageInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    Select,
    SteppedSlider,
)


def _restore_face_512(session, inp_spec, face_rgb: np.ndarray) -> np.ndarray:
    """Run GFPGANv1.4.onnx on an RGB face crop -> restored RGB crop of same size."""
    oh, ow = face_rgb.shape[:2]
    bgr = cv2.cvtColor(cv2.resize(face_rgb, (512, 512), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
    arr = (bgr.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    out = session.run(None, {inp_spec.name: tensor})[0][0]
    out = np.transpose(np.asarray(out, dtype=np.float32), (1, 2, 0))
    out = np.clip((out + 1.0) * 0.5, 0.0, 1.0)
    out_rgb = cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_BGR2RGB)
    return cv2.resize(out_rgb, (ow, oh), interpolation=cv2.INTER_CUBIC)


def _soft_oval_mask(h: int, w: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h * 0.5, w * 0.5
    ry, rx = max(1.0, h * 0.46), max(1.0, w * 0.46)
    dist = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
    mask = np.clip((1.0 - dist) / 0.25, 0.0, 1.0).astype(np.float32)
    return cv2.GaussianBlur(mask, (0, 0), max(3.0, min(h, w) * 0.04))[:, :, None]


class GFPGANFaceRestoreUI(ModelUI):
    title = "GFPGAN v1.4 模糊人脸 / 老照片画质修复"
    description = "修复模糊、低清或压缩失真的人脸五官细节。支持联动本地 YuNet 自动检测整张照片中的所有人脸并无痕融合，也可直接修复已裁切的大头照。"

    def build_inputs(self):
        return [
            ImageInput("image", label="输入图片", allow_camera=True, preview_height=380.0, tooltip="选择或粘贴含模糊人脸的照片或老照片"),
            Select(
                "mode",
                label="修复模式",
                options=[
                    "自动检测整图人脸并无痕融合（推荐，联动本地 YuNet）",
                    "整张图直接作为人脸修复（适合已裁切大头照）",
                ],
                default=0,
                tooltip="整图模式会自动用本地 YuNet 定位所有人脸并柔边融合回原图",
            ),
            SteppedSlider("face_conf", label="检测阈值", min_val=0.20, max_val=0.95, default=0.55, step=0.05, tooltip="YuNet 人脸检测置信度阈值，漏检人脸时可调低"),
            SteppedSlider("blend", label="融合强度", min_val=0.10, max_val=1.00, default=0.90, step=0.05, tooltip="1.0 = 完全使用修复后的人脸；适当调低更自然"),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="修复前后对比（并排 / 卷帘对比 / 大图弹窗 / 保存 PNG）", height=440.0),
            JsonOutput("info", label="人脸修复统计", height=110.0),
        ]

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择或粘贴一张含人脸的图片")

        inp_spec = ctx.spec.inputs[0]
        mode = str(inputs["mode"])
        blend = float(inputs["blend"])
        h, w = rgb.shape[:2]

        if "整张图直接" in mode:
            restored = _restore_face_512(ctx.ort_session, inp_spec, rgb)
            if blend < 0.999:
                restored = np.clip(rgb.astype(np.float32) * (1.0 - blend) + restored.astype(np.float32) * blend, 0, 255).astype(np.uint8)
            return {
                "compare": (rgb, restored),
                "info": {"模式": "整图直出", "分辨率": f"{w} x {h}", "修复人脸数": 1},
            }

        # Multi-model synergy: use local YuNet to locate faces, then restore each with GFPGAN
        yunet_entry = ctx.get_model("yunet")
        if yunet_entry is None or not yunet_entry.exists:
            raise FileNotFoundError("未找到本地 YuNet 人脸检测模型，请切换为「整张图直接作为人脸修复」模式")

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        det = cv2.FaceDetectorYN.create(yunet_entry.model_path, "", (w, h), float(inputs["face_conf"]), 0.3, 500)
        _, raw = det.detect(bgr)

        out = rgb.copy().astype(np.float32)
        count = 0
        if raw is not None and len(raw) > 0:
            for row in raw:
                x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                # Expand face box into a square crop with forehead/chin margin
                cx, cy = x + bw * 0.5, y + bh * 0.45
                side = max(bw, bh) * 1.65
                x1 = max(0, int(round(cx - side * 0.5)))
                y1 = max(0, int(round(cy - side * 0.5)))
                x2 = min(w, int(round(cx + side * 0.5)))
                y2 = min(h, int(round(cy + side * 0.5)))
                if x2 - x1 < 20 or y2 - y1 < 20:
                    continue
                crop = rgb[y1:y2, x1:x2]
                fixed = _restore_face_512(ctx.ort_session, inp_spec, crop).astype(np.float32)
                mask = _soft_oval_mask(y2 - y1, x2 - x1) * blend
                out[y1:y2, x1:x2] = out[y1:y2, x1:x2] * (1.0 - mask) + fixed * mask
                count += 1

        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        return {
            "compare": (rgb, out_u8),
            "info": {
                "模式": "YuNet 自动检测 + GFPGAN 融合修复",
                "分辨率": f"{w} x {h}",
                "检测并修复人脸数": count,
            },
        }
