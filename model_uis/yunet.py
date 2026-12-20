"""YuNet 人脸检测与跟踪专属 UI：支持「多目标人脸 ID 跟踪 (MOT)」与「外部人脸照片锁定特定人物跟踪/打码」."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    ImageInput,
    ModelUI,
    Select,
    SteppedSlider,
    TableOutput,
    VideoFrameInput,
    VideoOutput,
)

_ID_COLORS = [
    (59, 130, 246),
    (16, 185, 129),
    (245, 158, 11),
    (239, 68, 68),
    (168, 85, 247),
    (6, 182, 212),
]


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ab = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def _face_signature(bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Compact HSV appearance signature over expanded face+head region."""
    h, w = bgr.shape[:2]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    ex1 = max(0, int(x1 - bw * 0.12))
    ey1 = max(0, int(y1 - bh * 0.25))
    ex2 = min(w, int(x2 + bw * 0.12))
    ey2 = min(h, int(y2 + bh * 0.10))
    patch = bgr[ey1:ey2, ex1:ex2]
    if patch.size == 0:
        return np.zeros((24, 16), dtype=np.float32)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def _sig_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(max(0.0, min(1.0, (cv2.compareHist(a, b, cv2.HISTCMP_CORREL) + 1.0) * 0.5)))


class YuNetFaceUI(ModelUI):
    title = "YuNet 人脸跟踪（多人 ID 跟踪 / 特定人脸照片锁定打码）"
    description = (
        "支持两种模式：① 多人脸 MOT 跟踪：为视频中每张脸分配稳定 ID；"
        "② 锁定特定人脸跟踪：上传目标人物照片（或自动锁定首帧最大人脸），在整段视频中只跟踪/打码该特定人物。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            Select(
                "face_mode",
                label="跟踪模式",
                options=[
                    "检测并跟踪全部人脸 (多人 MOT)",
                    "锁定特定人脸跟踪 (支持外部人脸照片)",
                ],
                default=0,
                tooltip="多人 MOT 为所有脸分配稳定 ID；锁定模式只跟踪/打码指定人物",
            ),
            VideoFrameInput(
                "media",
                label="输入视频/图片",
                preview_height=380.0,
                enable_range=True,
                enable_box=False,
                allow_image=True,
                tooltip="支持视频文件选帧与设定处理片段，也兼容静态图片",
            ),
            ImageInput(
                "ref_face",
                label="参考人脸照片",
                allow_camera=True,
                preview_height=220.0,
                tooltip="锁定特定人脸模式使用；留空则自动锁定视频首帧面积最大的人脸",
            ),
            SteppedSlider("conf", label="检测阈值", min_val=0.10, max_val=0.95, default=0.55, step=0.05, tooltip="人脸检测置信度阈值，调低可检出更小或侧脸"),
            SteppedSlider("match_thresh", label="外观匹配阈值", min_val=0.35, max_val=0.95, default=0.58, step=0.05, tooltip="锁定特定人脸时的外观相似度阈值"),
            Checkbox("show_kps", label="绘制五官关键点", default=True, tooltip="在人脸上标出双眼、鼻尖与嘴角 5 个关键点"),
            Checkbox("mosaic", label="人脸打马赛克", default=False, tooltip="对跟踪到的人脸区域自动打码"),
            SteppedSlider("mosaic_block", label="马赛克块大小", min_val=6, max_val=48, default=16, step=2, is_int=True, tooltip="像素块尺寸，越大打码越粗"),
            SteppedSlider("frame_step", label="抽帧步长", min_val=1, max_val=10, default=1, step=1, is_int=True, tooltip="1 = 逐帧处理；调大可加快预览"),
            SteppedSlider("max_frames", label="最大处理帧数", min_val=10, max_val=600, default=180, step=10, is_int=True, tooltip="单次视频处理的最大帧数上限"),
        ]

    def build_outputs(self):
        return [
            VideoOutput("vis", label="人脸跟踪 / 打码输出（可播放、逐帧查看与导出 MP4）", height=440.0),
            TableOutput("table", label="逐帧人脸跟踪明细", height=190.0),
        ]

    def _detect_faces(self, det, bgr: np.ndarray) -> list[dict]:
        h, w = bgr.shape[:2]
        det.setInputSize((w, h))
        _, raw = det.detect(bgr)
        faces: list[dict] = []
        if raw is not None and len(raw) > 0:
            for row in raw:
                x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
                x2, y2 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
                kps = [(float(row[4 + k * 2]), float(row[5 + k * 2])) for k in range(5)] if len(row) >= 14 else []
                faces.append({
                    "box": (x1, y1, x2, y2),
                    "score": float(row[-1]),
                    "kps": kps,
                    "area": max(1, (x2 - x1) * (y2 - y1)),
                })
        return faces

    def _draw_faces(
        self,
        rgb: np.ndarray,
        tracked: list[dict],
        show_kps: bool,
        do_mosaic: bool,
        block: int,
    ) -> np.ndarray:
        out = np.ascontiguousarray(rgb.copy())
        h, w = out.shape[:2]
        thick = max(2, int(round(min(w, h) / 260.0)))
        for f in tracked:
            x1, y1, x2, y2 = f["box"]
            tid = int(f["id"])
            col = _ID_COLORS[(tid - 1) % len(_ID_COLORS)]
            if do_mosaic and x2 > x1 + 2 and y2 > y1 + 2:
                roi = out[y1:y2, x1:x2]
                sw = max(1, (x2 - x1) // block)
                sh = max(1, (y2 - y1) // block)
                small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
                out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
            label = f"ID#{tid} {f['score']:.2f}"
            if "sim" in f:
                label += f" sim={f['sim']:.2f}"
            cv2.putText(out, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            if show_kps and not do_mosaic:
                for kx, ky in f.get("kps", []):
                    cv2.circle(out, (int(round(kx)), int(round(ky))), max(2, thick + 1), (255, 230, 0), -1)
        return out

    def run(self, ctx, inputs):
        media = inputs["media"]
        rgb0 = media.get("frame") if isinstance(media, dict) else None
        if rgb0 is None:
            raise ValueError("请先选择一个视频文件或静态图片")

        mode = str(inputs["face_mode"])
        lock_specific = "锁定特定人脸" in mode
        conf = float(inputs["conf"])
        match_thresh = float(inputs["match_thresh"])
        show_kps = bool(inputs["show_kps"])
        do_mosaic = bool(inputs["mosaic"])
        block = max(4, int(inputs["mosaic_block"]))

        h0, w0 = rgb0.shape[:2]
        det = cv2.FaceDetectorYN.create(ctx.model_path, "", (w0, h0), conf, 0.30, 500)

        # Build reference face signature if in specific-face lock mode
        ref_sig = None
        if lock_specific:
            ref_rgb = inputs.get("ref_face")
            if ref_rgb is not None:
                ref_bgr = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2BGR)
                ref_faces = self._detect_faces(det, ref_bgr)
                if not ref_faces:
                    raise ValueError("外部参考照片中未检测到人脸，请更换清晰正脸照片或调低置信度阈值")
                biggest = max(ref_faces, key=lambda f: f["area"])
                ref_sig = _face_signature(ref_bgr, *biggest["box"])

        # Collect frames to process
        is_video = bool(media.get("is_video", False))
        video_path = str(media.get("path", ""))
        frames_to_run: list[tuple[int, np.ndarray]] = []
        fps = float(media.get("fps", 24.0))
        step = max(1, int(inputs["frame_step"]))

        if not is_video or not video_path:
            frames_to_run.append((0, rgb0))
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
                while cur <= end_f and len(frames_to_run) < max_frames:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    if (cur - start_f) % step == 0:
                        frames_to_run.append((cur, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                    cur += 1
            finally:
                cap.release()

        if not frames_to_run:
            raise RuntimeError("未能读取到有效画面")

        # Track state
        next_id = 1
        active_tracks: dict[int, dict] = {}  # id -> {"box": ..., "age": 0}
        last_locked_box: tuple[int, int, int, int] | None = None
        out_frames: list[np.ndarray] = []
        rows: list[dict] = []

        total_fr = max(1, len(frames_to_run))
        for idx_f, (f_idx, rgb) in enumerate(frames_to_run):
            ctx.check_cancelled()
            ctx.report_progress(idx_f / total_fr, f"人脸跟踪 {idx_f + 1}/{total_fr}")
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            faces = self._detect_faces(det, bgr)
            tracked: list[dict] = []

            if lock_specific:
                if ref_sig is None and faces:
                    biggest = max(faces, key=lambda f: f["area"])
                    ref_sig = _face_signature(bgr, *biggest["box"])

                best_f = None
                best_metric = -1.0
                if ref_sig is not None:
                    for f in faces:
                        sig = _face_signature(bgr, *f["box"])
                        sim = _sig_sim(ref_sig, sig)
                        iou_bonus = _box_iou(last_locked_box, f["box"]) * 0.25 if last_locked_box is not None else 0.0
                        metric = sim + iou_bonus
                        if sim >= match_thresh and metric > best_metric:
                            best_metric = metric
                            best_f = dict(f)
                            best_f["id"] = 1
                            best_f["sim"] = sim
                if best_f is not None:
                    last_locked_box = best_f["box"]
                    tracked.append(best_f)
            else:
                # Lightweight multi-object IoU + center-distance ID association
                used_tids: set[int] = set()
                for f in faces:
                    best_tid = -1
                    best_iou = 0.20
                    fcx = (f["box"][0] + f["box"][2]) * 0.5
                    fcy = (f["box"][1] + f["box"][3]) * 0.5
                    for tid, tr in active_tracks.items():
                        if tid in used_tids:
                            continue
                        iou = _box_iou(tr["box"], f["box"])
                        tcx = (tr["box"][0] + tr["box"][2]) * 0.5
                        tcy = (tr["box"][1] + tr["box"][3]) * 0.5
                        dist = math.hypot(fcx - tcx, fcy - tcy)
                        ref_sz = max(30.0, max(tr["box"][2] - tr["box"][0], tr["box"][3] - tr["box"][1]))
                        score = iou + max(0.0, 0.35 * (1.0 - dist / (ref_sz * 1.6)))
                        if score > best_iou:
                            best_iou = score
                            best_tid = tid
                    if best_tid < 0:
                        best_tid = next_id
                        next_id += 1
                    used_tids.add(best_tid)
                    active_tracks[best_tid] = {"box": f["box"], "age": 0}
                    item = dict(f)
                    item["id"] = best_tid
                    tracked.append(item)
                # Expire stale tracks
                for tid in list(active_tracks.keys()):
                    if tid not in used_tids:
                        active_tracks[tid]["age"] += 1
                        if active_tracks[tid]["age"] > 12:
                            active_tracks.pop(tid, None)

            out_frames.append(self._draw_faces(rgb, tracked, show_kps, do_mosaic, block))
            for f in tracked:
                x1, y1, x2, y2 = f["box"]
                rows.append({
                    "帧号": f_idx,
                    "目标 ID": f"ID#{f['id']}",
                    "置信度": f"{f['score']:.2%}",
                    "外观相似度": f"{f['sim']:.2%}" if "sim" in f else "-",
                    "位置 (x,y,w,h)": f"{x1}, {y1}, {x2 - x1}, {y2 - y1}",
                })

        if len(out_frames) == 1:
            return {"vis": out_frames[0], "table": rows}
        return {"vis": (out_frames, max(1.0, fps / step)), "table": rows}
