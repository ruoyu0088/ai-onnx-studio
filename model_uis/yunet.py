"""YuNet 人脸检测与关键点专属 UI (示范脚本)."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    DetectionOverlay,
    ImageInput,
    ImageOutput,
    ModelUI,
    SteppedSlider,
    TableOutput,
)


class YuNetFaceUI(ModelUI):
    title = "YuNet 人脸检测与关键点"
    description = "基于 OpenCV FaceDetectorYN，支持检测人脸框、五官 5 关键点及可选人脸打码预览。"
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput("image", label="输入图片", allow_camera=True),
            SteppedSlider("conf", label="置信度阈值", min_val=0.10, max_val=0.95, default=0.55, step=0.05),
            SteppedSlider("nms", label="NMS 阈值", min_val=0.10, max_val=0.90, default=0.30, step=0.05),
            Checkbox("show_kps", label="绘制五官关键点", default=True),
            Checkbox("mosaic", label="生成人脸马赛克对比图", default=False),
            SteppedSlider("mosaic_block", label="马赛克块大小", min_val=6, max_val=48, default=16, step=2, is_int=True),
        ]

    def build_outputs(self):
        return [
            DetectionOverlay("vis", label="人脸检测可视化"),
            ImageOutput("mosaic_cmp", label="打码对比（开启马赛克后生成）"),
            TableOutput("table", label="人脸坐标明细"),
        ]

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择、粘贴或抓拍一张输入图片")

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        conf = float(inputs["conf"])
        nms = float(inputs["nms"])
        show_kps = bool(inputs["show_kps"])
        do_mosaic = bool(inputs["mosaic"])
        block = max(4, int(inputs["mosaic_block"]))

        det = cv2.FaceDetectorYN.create(ctx.model_path, "", (w, h), conf, nms, 500)
        _, raw = det.detect(bgr)

        dets = []
        rows = []
        mosaic_rgb = rgb.copy() if do_mosaic else None

        if raw is not None and len(raw) > 0:
            for idx, row in enumerate(raw):
                x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[-1])
                x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
                x2, y2 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
                kps = []
                if show_kps and len(row) >= 14:
                    for k in range(5):
                        kps.append((float(row[4 + k * 2]), float(row[5 + k * 2])))
                dets.append({
                    "box": (x1, y1, x2, y2),
                    "label": f"Face #{idx + 1}",
                    "score": score,
                    "keypoints": kps,
                })
                rows.append({
                    "编号": idx + 1,
                    "置信度": f"{score:.2%}",
                    "X": x1,
                    "Y": y1,
                    "宽": max(0, x2 - x1),
                    "高": max(0, y2 - y1),
                })
                if mosaic_rgb is not None and x2 > x1 + 2 and y2 > y1 + 2:
                    roi = mosaic_rgb[y1:y2, x1:x2]
                    sw = max(1, (x2 - x1) // block)
                    sh = max(1, (y2 - y1) // block)
                    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
                    mosaic_rgb[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)

        return {
            "vis": (rgb, dets),
            "mosaic_cmp": (rgb, mosaic_rgb) if mosaic_rgb is not None else None,
            "table": rows,
        }
