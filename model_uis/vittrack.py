"""ViTTrack 视频/图像单目标跟踪专属 UI."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    ModelUI,
    SteppedSlider,
    TableOutput,
    VideoFrameInput,
    VideoOutput,
)


class ViTTrackUI(ModelUI):
    title = "ViTTrack 视频 / 图像单目标跟踪"
    description = "加载视频文件（或图片），挑选初始帧并框选目标，再设置处理片段的起始帧~结束帧，逐帧跟踪并输出可播放/导出的跟踪视频。"
    needs_ort_session = False

    def build_inputs(self):
        return [
            VideoFrameInput(
                "media",
                label="输入视频（选帧框选目标 + 设置处理片段）或静态图片",
                preview_height=400.0,
                enable_range=True,
                enable_box=True,
                allow_image=True,
            ),
            SteppedSlider("frame_step", label="抽帧步长 (1=逐帧处理)", min_val=1, max_val=10, default=1, step=1, is_int=True),
            SteppedSlider("score_thresh", label="有效跟踪得分阈值", min_val=0.10, max_val=0.95, default=0.38, step=0.05),
            SteppedSlider("max_frames", label="单次最大处理帧数上限", min_val=10, max_val=600, default=180, step=10, is_int=True),
        ]

    def build_outputs(self):
        return [
            VideoOutput("video_out", label="跟踪结果视频 / 画面", height=440.0),
            TableOutput("table", label="逐帧跟踪轨迹与得分明细", height=180.0),
        ]

    def _draw_track_box(self, rgb: np.ndarray, box: tuple[int, int, int, int], score: float, frame_idx: int, ok: bool) -> np.ndarray:
        out = np.ascontiguousarray(rgb.copy())
        h, w = out.shape[:2]
        thick = max(2, int(round(min(w, h) / 260.0)))
        if ok:
            x, y, bw, bh = box
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w - 1, x + bw), min(h - 1, y + bh)
            col = (16, 185, 129) if score >= 0.5 else (245, 158, 11)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
            txt = f"#{frame_idx} score={score:.2f}"
            cv2.putText(out, txt, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        else:
            cv2.putText(out, f"#{frame_idx} LOST ({score:.2f})", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (239, 68, 68), 2, cv2.LINE_AA)
        return out

    def run(self, ctx, inputs):
        media = inputs["media"]
        init_rgb = media.get("frame") if isinstance(media, dict) else None
        if init_rgb is None:
            raise ValueError("请先选择一个视频文件（或静态图片），并在画面上框选要跟踪的目标")

        x, y, w, h = media.get("box", (0, 0, 0, 0))
        if w < 6 or h < 6:
            raise ValueError("初始目标框过小，请拖动框选或打开「大图弹窗」精确框选目标")

        params = cv2.TrackerVit_Params()
        params.net = ctx.model_path
        tracker = cv2.TrackerVit.create(params)

        is_video = bool(media.get("is_video", False))
        video_path = str(media.get("path", ""))
        score_thresh = float(inputs["score_thresh"])

        if not is_video or not video_path:
            # Single-image self-check
            bgr = cv2.cvtColor(init_rgb, cv2.COLOR_RGB2BGR)
            tracker.init(bgr, (int(x), int(y), int(w), int(h)))
            ok, bbox = tracker.update(bgr)
            score = float(tracker.getTrackingScore()) if ok else 0.0
            bx, by, bw, bh = [int(round(float(v))) for v in bbox] if (ok and bbox is not None) else (x, y, w, h)
            vis = self._draw_track_box(init_rgb, (bx, by, bw, bh), score, 0, bool(ok and score >= score_thresh))
            return {
                "video_out": vis,
                "table": [{"帧号": 0, "状态": "锁定" if ok else "丢失", "得分": f"{score:.3f}", "框 (x,y,w,h)": f"{bx},{by},{bw},{bh}"}],
            }

        start_f = int(media.get("start_frame", 0))
        end_f = int(media.get("end_frame", start_f))
        if end_f < start_f:
            start_f, end_f = end_f, start_f
        step = max(1, int(inputs["frame_step"]))
        max_frames = max(1, int(inputs["max_frames"]))
        fps = float(media.get("fps", 24.0))

        # Initialize tracker on the selected preview frame (where the user drew the box)
        tracker.init(cv2.cvtColor(init_rgb, cv2.COLOR_RGB2BGR), (int(x), int(y), int(w), int(h)))

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")

        out_frames: list[np.ndarray] = []
        rows: list[dict] = []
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
                    located, bbox = tracker.update(bgr)
                    score = float(tracker.getTrackingScore()) if located else 0.0
                    valid = bool(located and bbox is not None and score >= score_thresh)
                    bx, by, bw, bh = [int(round(float(v))) for v in bbox] if (located and bbox is not None) else (0, 0, 0, 0)
                    out_frames.append(self._draw_track_box(rgb, (bx, by, bw, bh), score, cur, valid))
                    rows.append({
                        "帧号": cur,
                        "状态": "锁定" if valid else "丢失",
                        "得分": f"{score:.3f}",
                        "框 (x,y,w,h)": f"{bx}, {by}, {bw}, {bh}" if valid else "-",
                    })
                    processed += 1
                cur += 1
        finally:
            cap.release()

        if not out_frames:
            raise RuntimeError("选定视频片段未能读取到有效帧")

        return {
            "video_out": (out_frames, max(1.0, fps / step)),
            "table": rows,
        }
