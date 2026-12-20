"""YuNet 人脸检测与视频人脸跟踪/打码专属 UI."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    ModelUI,
    SteppedSlider,
    TableOutput,
    VideoFrameInput,
    VideoOutput,
)


class YuNetFaceUI(ModelUI):
    title = "YuNet 人脸检测与视频人脸跟踪/打码"
    description = "支持静态图片或视频文件输入：可挑选视频任意帧预览，并指定起始帧~结束帧批量执行人脸检测、五官关键点绘制与人脸打码。"
    needs_ort_session = False

    def build_inputs(self):
        return [
            VideoFrameInput(
                "media",
                label="输入视频（选帧预览 + 选处理片段）或静态图片",
                preview_height=400.0,
                enable_range=True,
                enable_box=False,
                allow_image=True,
            ),
            SteppedSlider("conf", label="置信度阈值", min_val=0.10, max_val=0.95, default=0.55, step=0.05),
            SteppedSlider("nms", label="NMS 阈值", min_val=0.10, max_val=0.90, default=0.30, step=0.05),
            Checkbox("show_kps", label="绘制五官关键点", default=True),
            Checkbox("mosaic", label="对检测到的人脸打马赛克", default=False),
            SteppedSlider("mosaic_block", label="马赛克块大小", min_val=6, max_val=48, default=16, step=2, is_int=True),
            SteppedSlider("frame_step", label="视频抽帧步长 (1=逐帧)", min_val=1, max_val=10, default=1, step=1, is_int=True),
            SteppedSlider("max_frames", label="视频最大处理帧数上限", min_val=10, max_val=600, default=180, step=10, is_int=True),
        ]

    def build_outputs(self):
        return [
            VideoOutput("vis", label="检测 / 打码结果（支持播放、逐帧查看与导出 MP4）", height=440.0),
            TableOutput("table", label="人脸检测明细", height=180.0),
        ]

    def _process_frame(
        self,
        det,
        rgb: np.ndarray,
        frame_idx: int,
        show_kps: bool,
        do_mosaic: bool,
        block: int,
    ) -> tuple[np.ndarray, list[dict]]:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        det.setInputSize((w, h))
        _, raw = det.detect(bgr)

        out = np.ascontiguousarray(rgb.copy())
        thick = max(2, int(round(min(w, h) / 260.0)))
        rows: list[dict] = []

        if raw is not None and len(raw) > 0:
            for idx, row in enumerate(raw):
                x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[-1])
                x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
                x2, y2 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))

                if do_mosaic and x2 > x1 + 2 and y2 > y1 + 2:
                    roi = out[y1:y2, x1:x2]
                    sw = max(1, (x2 - x1) // block)
                    sh = max(1, (y2 - y1) // block)
                    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
                    out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)

                cv2.rectangle(out, (x1, y1), (x2, y2), (59, 130, 246), thick)
                cv2.putText(out, f"Face#{idx + 1} {score:.2f}", (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (59, 130, 246), 2, cv2.LINE_AA)

                if show_kps and not do_mosaic and len(row) >= 14:
                    for k in range(5):
                        kx, ky = int(round(float(row[4 + k * 2]))), int(round(float(row[5 + k * 2])))
                        cv2.circle(out, (kx, ky), max(2, thick + 1), (255, 230, 0), -1)

                rows.append({
                    "帧号": frame_idx,
                    "人脸": idx + 1,
                    "置信度": f"{score:.2%}",
                    "位置 (x,y,w,h)": f"{x1}, {y1}, {max(0, x2 - x1)}, {max(0, y2 - y1)}",
                })
        return out, rows

    def run(self, ctx, inputs):
        media = inputs["media"]
        rgb0 = media.get("frame") if isinstance(media, dict) else None
        if rgb0 is None:
            raise ValueError("请先选择一个视频文件或静态图片")

        conf = float(inputs["conf"])
        nms = float(inputs["nms"])
        show_kps = bool(inputs["show_kps"])
        do_mosaic = bool(inputs["mosaic"])
        block = max(4, int(inputs["mosaic_block"]))

        h0, w0 = rgb0.shape[:2]
        det = cv2.FaceDetectorYN.create(ctx.model_path, "", (w0, h0), conf, nms, 500)

        is_video = bool(media.get("is_video", False))
        video_path = str(media.get("path", ""))

        if not is_video or not video_path:
            vis, rows = self._process_frame(det, rgb0, 0, show_kps, do_mosaic, block)
            return {"vis": vis, "table": rows}

        start_f = int(media.get("start_frame", 0))
        end_f = int(media.get("end_frame", start_f))
        if end_f < start_f:
            start_f, end_f = end_f, start_f
        step = max(1, int(inputs["frame_step"]))
        max_frames = max(1, int(inputs["max_frames"]))
        fps = float(media.get("fps", 24.0))

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")

        out_frames: list[np.ndarray] = []
        all_rows: list[dict] = []
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_f))
            cur = start_f
            processed = 0
            while cur <= end_f and processed < max_frames:
                ok_read, bgr = cap.read()
                if not ok_read or bgr is None:
                    break
                if (cur - start_f) % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    vis, rows = self._process_frame(det, rgb, cur, show_kps, do_mosaic, block)
                    out_frames.append(vis)
                    all_rows.extend(rows)
                    processed += 1
                cur += 1
        finally:
            cap.release()

        if not out_frames:
            raise RuntimeError("选定视频片段未能读取到有效帧")

        return {
            "vis": (out_frames, max(1.0, fps / step)),
            "table": all_rows,
        }
