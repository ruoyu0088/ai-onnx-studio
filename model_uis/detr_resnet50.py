"""DETR-ResNet50 通用多目标视频跟踪专属 UI (COCO 80 类 + MOT ID 关联与轨迹绘制)."""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    ModelUI,
    SteppedSlider,
    TableOutput,
    TextInput,
    VideoFrameInput,
    VideoOutput,
)

_COLORS = [
    (59, 130, 246),
    (16, 185, 129),
    (245, 158, 11),
    (239, 68, 68),
    (168, 85, 247),
    (6, 182, 212),
]


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ab = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


class DETRMultiObjectTrackUI(ModelUI):
    title = "DETR-ResNet50 多目标检测与视频 ID 跟踪 (MOT)"
    description = "支持 80 类 COCO 通用目标（person, car, dog, cup 等），按类别关键词过滤并为视频中的每个目标分配稳定 ID 与运动轨迹。"

    def build_inputs(self):
        return [
            VideoFrameInput(
                "media",
                label="输入视频/图片",
                preview_height=380.0,
                enable_range=True,
                enable_box=False,
                allow_image=True,
                tooltip="支持视频文件选帧与设定处理片段，也兼容静态图片",
            ),
            TextInput("class_filter", label="类别过滤", default="", hint="如 person, car, dog", tooltip="按英文类别名关键词过滤（逗号分隔），留空检测全部 80 类 COCO 目标"),
            SteppedSlider("conf", label="置信度阈值", min_val=0.20, max_val=0.95, default=0.65, step=0.05, tooltip="低于此置信度的检测框将被过滤"),
            Checkbox("draw_trail", label="绘制轨迹线", default=True, tooltip="在输出视频上绘制每个目标 ID 的运动轨迹"),
            SteppedSlider("frame_step", label="抽帧步长", min_val=1, max_val=10, default=2, step=1, is_int=True, tooltip="1 = 逐帧检测；调大可显著加快长视频处理"),
            SteppedSlider("max_frames", label="最大处理帧数", min_val=5, max_val=300, default=80, step=5, is_int=True, tooltip="单次视频处理的最大帧数上限"),
        ]

    def build_outputs(self):
        return [
            VideoOutput("video_out", label="多目标跟踪视频输出", height=440.0),
            TableOutput("table", label="逐帧目标 ID 与类别明细", height=190.0),
        ]

    def _load_labels(self, ctx) -> dict[int, str]:
        labels = ctx.get_cache("id2label")
        if labels is not None:
            return labels
        labels = {}
        for cand in (ctx.path_in_dir("config.json"), os.path.join(os.path.dirname(ctx.model_dir), "config.json")):
            if os.path.isfile(cand):
                try:
                    data = json.loads(open(cand, encoding="utf-8").read())
                    for k, v in (data.get("id2label") or {}).items():
                        labels[int(k)] = str(v)
                    break
                except Exception:
                    pass
        ctx.set_cache("id2label", labels)
        return labels

    def _detect_one(self, ctx, rgb: np.ndarray, conf: float, labels: dict[int, str], allow_kw: list[str]) -> list[dict]:
        h, w = rgb.shape[:2]
        img = cv2.resize(rgb, (800, 800), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        pv = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32)

        feed = {}
        for inp in ctx.spec.inputs:
            if "mask" in inp.name.lower():
                feed[inp.name] = np.ones((1, 800, 800), dtype=np.int64)
            else:
                feed[inp.name] = pv

        outs = ctx.ort_session.run(None, feed)
        logits = outs[0][0]  # [N, C+1]
        boxes = outs[1][0]   # [N, 4] cx,cy,bw,bh normalized

        # Softmax over classes (last class is "no-object")
        ex = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        cls_ids = np.argmax(probs[:, :-1], axis=-1)
        scores = np.max(probs[:, :-1], axis=-1)

        dets: list[dict] = []
        for cid, sc, b in zip(cls_ids, scores, boxes):
            if float(sc) < conf:
                continue
            cname = labels.get(int(cid), f"cls_{int(cid)}")
            if allow_kw and not any(k in cname.lower() for k in allow_kw):
                continue
            cx, cy, bw, bh = [float(v) for v in b]
            x1 = max(0, int(round((cx - bw * 0.5) * w)))
            y1 = max(0, int(round((cy - bh * 0.5) * h)))
            x2 = min(w - 1, int(round((cx + bw * 0.5) * w)))
            y2 = min(h - 1, int(round((cy + bh * 0.5) * h)))
            if x2 > x1 + 4 and y2 > y1 + 4:
                dets.append({"box": (x1, y1, x2, y2), "label": cname, "score": float(sc)})
        return dets

    def run(self, ctx, inputs):
        media = inputs["media"]
        rgb0 = media.get("frame") if isinstance(media, dict) else None
        if rgb0 is None:
            raise ValueError("请先选择一个视频文件或静态图片")

        conf = float(inputs["conf"])
        draw_trail = bool(inputs["draw_trail"])
        allow_kw = [s.strip().lower() for s in str(inputs["class_filter"]).split(",") if s.strip()]
        labels = self._load_labels(ctx)

        is_video = bool(media.get("is_video", False))
        video_path = str(media.get("path", ""))
        fps = float(media.get("fps", 24.0))
        step = max(1, int(inputs["frame_step"]))
        frames_in: list[tuple[int, np.ndarray]] = []

        if not is_video or not video_path:
            frames_in.append((0, rgb0))
        else:
            start_f = int(media.get("start_frame", 0))
            end_f = int(media.get("end_frame", start_f))
            if end_f < start_f:
                start_f, end_f = end_f, start_f
            max_frames = max(1, int(inputs["max_frames"]))
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"无法打开视频文件: {video_path}")
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_f))
                cur = start_f
                while cur <= end_f and len(frames_in) < max_frames:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    if (cur - start_f) % step == 0:
                        frames_in.append((cur, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    cur += 1
            finally:
                cap.release()

        next_id = 1
        tracks: dict[int, dict] = {}
        out_frames: list[np.ndarray] = []
        rows: list[dict] = []

        for f_idx, rgb in frames_in:
            dets = self._detect_one(ctx, rgb, conf, labels, allow_kw)
            used: set[int] = set()
            out = np.ascontiguousarray(rgb.copy())
            h, w = out.shape[:2]
            thick = max(2, int(round(min(w, h) / 260.0)))

            for d in dets:
                best_tid = -1
                best_iou = 0.25
                for tid, tr in tracks.items():
                    if tid in used or tr["label"] != d["label"]:
                        continue
                    v = _iou(tr["box"], d["box"])
                    if v > best_iou:
                        best_iou = v
                        best_tid = tid
                if best_tid < 0:
                    best_tid = next_id
                    next_id += 1
                    tracks[best_tid] = {"box": d["box"], "label": d["label"], "age": 0, "trail": []}
                used.add(best_tid)
                tracks[best_tid]["box"] = d["box"]
                tracks[best_tid]["age"] = 0
                x1, y1, x2, y2 = d["box"]
                tracks[best_tid]["trail"].append(((x1 + x2) // 2, (y1 + y2) // 2))

                col = _COLORS[(best_tid - 1) % len(_COLORS)]
                if draw_trail and len(tracks[best_tid]["trail"]) >= 2:
                    pts = np.array(tracks[best_tid]["trail"][-30:], dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(out, [pts], False, col, max(2, thick), cv2.LINE_AA)
                cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
                cv2.putText(out, f"{d['label']}#{best_tid} {d['score']:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
                rows.append({
                    "帧号": f_idx,
                    "目标 ID": f"{d['label']}#{best_tid}",
                    "置信度": f"{d['score']:.2%}",
                    "位置 (x,y,w,h)": f"{x1}, {y1}, {x2 - x1}, {y2 - y1}",
                })

            for tid in list(tracks.keys()):
                if tid not in used:
                    tracks[tid]["age"] += 1
                    if tracks[tid]["age"] > 10:
                        tracks.pop(tid, None)
            out_frames.append(out)

        if len(out_frames) == 1:
            return {"video_out": out_frames[0], "table": rows}
        return {"video_out": (out_frames, max(1.0, fps / step)), "table": rows}
