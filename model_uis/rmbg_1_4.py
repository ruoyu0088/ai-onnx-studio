"""RMBG-1.4 图像/视频前景抠图与分割跟踪专属 UI (VOS)."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    MaskOverlay,
    ModelUI,
    Select,
    SteppedSlider,
    VideoFrameInput,
    VideoOutput,
)


class RMBGVideoMattingUI(ModelUI):
    title = "RMBG-1.4 像素级前景抠图与视频背景替换 (VOS)"
    description = "支持静态图片抠图（透明底/叠加/热力图）与视频片段逐帧前景分割跟踪（背景虚化 / 绿幕替换 / 黑底 / 热力图并导出 MP4）。"

    def build_inputs(self):
        return [
            VideoFrameInput(
                "media",
                label="输入视频/图片",
                preview_height=380.0,
                enable_range=True,
                enable_box=False,
                allow_image=True,
                tooltip="支持静态图片透明抠图，或选择视频片段逐帧背景替换",
            ),
            Select(
                "bg_mode",
                label="背景合成",
                options=["背景虚化 (人像景深)", "绿幕背景 (#00B140)", "纯黑背景", "前景热力图叠加"],
                default=0,
                tooltip="选择抠图后替换的新背景样式",
            ),
            SteppedSlider("frame_step", label="抽帧步长", min_val=1, max_val=10, default=1, step=1, is_int=True, tooltip="视频处理抽帧步长，1 = 逐帧"),
            SteppedSlider("max_frames", label="最大处理帧数", min_val=5, max_val=240, default=60, step=5, is_int=True, tooltip="单次视频分割处理的最大帧数上限"),
        ]

    def build_outputs(self):
        return [
            VideoOutput("video_out", label="视频分割 / 背景替换结果", height=440.0),
            MaskOverlay("mask_vis", label="单帧透明抠图 / 遮罩精细预览", height=400.0),
        ]

    def _predict_mask(self, ctx, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        inp = ctx.spec.inputs[0]
        rs = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        rs = rs - 0.5
        tensor = np.transpose(rs, (2, 0, 1))[None, ...].astype(np.float32)
        out = ctx.ort_session.run(None, {inp.name: tensor})[0]
        m = np.squeeze(out).astype(np.float32)
        lo, hi = float(np.min(m)), float(np.max(m))
        m = (m - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(m)
        return cv2.resize(np.clip(m, 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)

    def _compose_frame(self, rgb: np.ndarray, mask: np.ndarray, bg_mode: str) -> np.ndarray:
        alpha = mask[:, :, None].astype(np.float32)
        fg = rgb.astype(np.float32)
        if "绿幕" in bg_mode:
            bg = np.zeros_like(fg)
            bg[:, :, 1] = 177.0
            bg[:, :, 2] = 64.0
        elif "纯黑" in bg_mode:
            bg = np.zeros_like(fg)
        elif "热力图" in bg_mode:
            heat = cv2.cvtColor(cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            return np.clip(fg * 0.5 + heat.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
        else:
            bg = cv2.GaussianBlur(rgb, (31, 31), 0).astype(np.float32)
        return np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

    def run(self, ctx, inputs):
        media = inputs["media"]
        rgb0 = media.get("frame") if isinstance(media, dict) else None
        if rgb0 is None:
            raise ValueError("请先选择一个视频文件或静态图片")

        bg_mode = str(inputs["bg_mode"])
        is_video = bool(media.get("is_video", False))
        video_path = str(media.get("path", ""))

        if not is_video or not video_path:
            mask = self._predict_mask(ctx, rgb0)
            comp = self._compose_frame(rgb0, mask, bg_mode)
            return {"video_out": comp, "mask_vis": (rgb0, mask)}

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
        first_pair = None
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_f))
            cur = start_f
            while cur <= end_f and len(out_frames) < max_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                if (cur - start_f) % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    mask = self._predict_mask(ctx, rgb)
                    if first_pair is None:
                        first_pair = (rgb, mask)
                    out_frames.append(self._compose_frame(rgb, mask, bg_mode))
                cur += 1
        finally:
            cap.release()

        if not out_frames:
            raise RuntimeError("选定视频片段未能读取到有效帧")

        return {
            "video_out": (out_frames, max(1.0, fps / step)),
            "mask_vis": first_pair,
        }
