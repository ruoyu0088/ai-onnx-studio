"""ViTTrack 单目标跟踪专属 UI：支持「视频内框选跟踪 (SOT)」与「外部参考图物体 → 视频全局查找跟踪 (跨图)」."""

from __future__ import annotations

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    ImageBoxInput,
    ModelUI,
    Select,
    SteppedSlider,
    TableOutput,
    VideoFrameInput,
    VideoOutput,
)


def _hsv_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def _relocate_template_in_frame(
    frame_bgr: np.ndarray,
    tpl_bgr: np.ndarray,
    tpl_hist: np.ndarray,
    scales: tuple[float, ...] = (0.55, 0.75, 1.0, 1.3, 1.65),
) -> tuple[float, tuple[int, int, int, int]]:
    """Multi-scale global template + HSV appearance relocation on a downscaled search frame."""
    fh, fw = frame_bgr.shape[:2]
    max_edge = 420.0
    ds = min(1.0, max_edge / max(fh, fw))
    s_bgr = cv2.resize(frame_bgr, (max(32, int(fw * ds)), max(32, int(fh * ds)))) if ds < 1.0 else frame_bgr
    sh, sw = s_bgr.shape[:2]

    th0, tw0 = tpl_bgr.shape[:2]
    # Base template size proportional to downscaled search frame
    base_scale = min(1.0, (min(sw, sh) * 0.42) / max(1.0, max(tw0, th0)))

    best_score = -1.0
    best_box = (0, 0, 0, 0)

    for sc in scales:
        tw = int(round(tw0 * base_scale * sc))
        th = int(round(th0 * base_scale * sc))
        if tw < 14 or th < 14 or tw >= sw - 2 or th >= sh - 2:
            continue
        tpl_rs = cv2.resize(tpl_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(s_bgr, tpl_rs, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.25:
            continue
        rx, ry = max_loc
        cand = s_bgr[ry : ry + th, rx : rx + tw]
        if cand.size == 0:
            continue
        h_sim = float(cv2.compareHist(tpl_hist, _hsv_hist(cand), cv2.HISTCMP_CORREL))
        h_sim = max(0.0, min(1.0, (h_sim + 1.0) * 0.5))
        comb = float(max_val) * 0.65 + h_sim * 0.35
        if comb > best_score:
            best_score = comb
            inv = 1.0 / ds
            best_box = (
                max(0, int(round(rx * inv))),
                max(0, int(round(ry * inv))),
                min(fw, max(8, int(round(tw * inv)))),
                min(fh, max(8, int(round(th * inv)))),
            )
    return best_score, best_box


class ViTTrackUI(ModelUI):
    title = "ViTTrack 目标跟踪（视频内框选 / 外部参考图跨图跟踪）"
    description = (
        "支持两种模式：① 视频内框选跟踪 (SOT)：在视频某帧画框并跟踪选定片段；"
        "② 外部参考图跨图跟踪：在外部参考图上框选物体，自动在视频片段中全局查找并持续跟踪（跟丢自动重找）。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            Select(
                "track_mode",
                label="跟踪模式",
                options=[
                    "视频内框选跟踪 (SOT)",
                    "外部参考图 → 视频查找跟踪 (跨图)",
                ],
                default=0,
                tooltip="SOT 在视频当前帧直接画框跟踪；跨图模式从外部参考图框选物体并在视频中全局查找跟踪",
            ),
            VideoFrameInput(
                "media",
                label="目标视频/图片",
                preview_height=380.0,
                enable_range=True,
                enable_box=True,
                allow_image=True,
                tooltip="选择视频文件后可挑帧画框并设定起始~结束处理片段，也兼容静态图片",
            ),
            ImageBoxInput(
                "ref_image",
                label="外部参考图",
                preview_height=320.0,
                tooltip="仅「外部参考图 → 视频查找跟踪」模式需要：选择参考图并框出要查找的物体",
            ),
            SteppedSlider("frame_step", label="抽帧步长", min_val=1, max_val=10, default=1, step=1, is_int=True, tooltip="1 = 逐帧处理；调大可加快长视频预览速度"),
            SteppedSlider("score_thresh", label="锁定阈值", min_val=0.10, max_val=0.95, default=0.38, step=0.05, tooltip="低于此跟踪得分时判定为目标丢失"),
            SteppedSlider("reloc_thresh", label="重定位阈值", min_val=0.35, max_val=0.95, default=0.60, step=0.05, tooltip="跨图查找或跟丢后全局重定位的相似度门槛"),
            Checkbox("auto_reloc", label="跟丢自动重找", default=True, tooltip="目标离开画面或遮挡丢失后，自动在后续帧重新全局搜索"),
            Checkbox("draw_trail", label="绘制轨迹线", default=True, tooltip="在输出视频上绘制目标中心点运动轨迹"),
            SteppedSlider("max_frames", label="最大处理帧数", min_val=10, max_val=600, default=180, step=10, is_int=True, tooltip="单次推理最多处理的帧数上限，防止长视频耗时过久"),
        ]

    def build_outputs(self):
        return [
            VideoOutput("video_out", label="跟踪结果视频 / 画面", height=440.0),
            TableOutput("table", label="逐帧跟踪状态与坐标明细", height=190.0),
        ]

    def _draw_overlay(
        self,
        rgb: np.ndarray,
        box: tuple[int, int, int, int],
        score: float,
        frame_idx: int,
        status: str,
        trail: list[tuple[int, int]],
    ) -> np.ndarray:
        out = np.ascontiguousarray(rgb.copy())
        h, w = out.shape[:2]
        thick = max(2, int(round(min(w, h) / 260.0)))

        if len(trail) >= 2:
            pts = np.array(trail[-40:], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], False, (56, 189, 248), max(2, thick), cv2.LINE_AA)

        if status in ("锁定", "重定位锁定"):
            x, y, bw, bh = box
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w - 1, x + bw), min(h - 1, y + bh)
            col = (16, 185, 129) if status == "锁定" else (245, 158, 11)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
            txt = f"#{frame_idx} {status} ({score:.2f})"
            cv2.putText(out, txt, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)
        else:
            cv2.putText(out, f"#{frame_idx} {status} ({score:.2f})", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (239, 68, 68), 2, cv2.LINE_AA)
        return out

    def _make_tracker(self, model_path: str):
        params = cv2.TrackerVit_Params()
        params.net = model_path
        return cv2.TrackerVit.create(params)

    def run(self, ctx, inputs):
        mode = str(inputs["track_mode"])
        is_cross_img = "外部参考图" in mode
        media = inputs["media"]
        init_rgb = media.get("frame") if isinstance(media, dict) else None
        if init_rgb is None:
            raise ValueError("请先在「目标视频」中选择一个视频文件（或静态图片）")

        score_thresh = float(inputs["score_thresh"])
        reloc_thresh = float(inputs["reloc_thresh"])
        auto_reloc = bool(inputs["auto_reloc"])
        draw_trail = bool(inputs["draw_trail"])

        # Prepare template patch for relocation (either from external ref_image or video preview frame)
        if is_cross_img:
            ref = inputs["ref_image"]
            ref_rgb = ref.get("image") if isinstance(ref, dict) else None
            if ref_rgb is None:
                raise ValueError("跨图模式请先在「外部参考图」中选择一张图片并框选目标物体")
            rx, ry, rw, rh = ref.get("box", (0, 0, 0, 0))
            if rw < 6 or rh < 6:
                raise ValueError("外部参考图上的物体框过小，请重新框选")
            tpl_bgr = cv2.cvtColor(ref_rgb[ry : ry + rh, rx : rx + rw], cv2.COLOR_RGB2BGR)
            tpl_hist = _hsv_hist(tpl_bgr)
        else:
            x, y, w, h = media.get("box", (0, 0, 0, 0))
            if w < 6 or h < 6:
                raise ValueError("初始目标框过小，请拖动框选或点「大图弹窗」精确框选")
            tpl_bgr = cv2.cvtColor(init_rgb[y : y + h, x : x + w], cv2.COLOR_RGB2BGR)
            tpl_hist = _hsv_hist(tpl_bgr)

        is_video = bool(media.get("is_video", False))
        video_path = str(media.get("path", ""))

        # Single-image mode
        if not is_video or not video_path:
            bgr = cv2.cvtColor(init_rgb, cv2.COLOR_RGB2BGR)
            if is_cross_img:
                rscore, rbox = _relocate_template_in_frame(bgr, tpl_bgr, tpl_hist)
                ok = rscore >= reloc_thresh
                st = "重定位锁定" if ok else "未找到目标"
                vis = self._draw_overlay(init_rgb, rbox, rscore, 0, st, [])
                return {
                    "video_out": vis,
                    "table": [{"帧号": 0, "状态": st, "得分": f"{rscore:.3f}", "框 (x,y,w,h)": str(rbox) if ok else "-"}],
                }
            tracker = self._make_tracker(ctx.model_path)
            tracker.init(bgr, (int(x), int(y), int(w), int(h)))
            ok, bbox = tracker.update(bgr)
            score = float(tracker.getTrackingScore()) if ok else 0.0
            bx, by, bw, bh = [int(round(float(v))) for v in bbox] if (ok and bbox is not None) else (x, y, w, h)
            st = "锁定" if (ok and score >= score_thresh) else "丢失"
            vis = self._draw_overlay(init_rgb, (bx, by, bw, bh), score, 0, st, [])
            return {
                "video_out": vis,
                "table": [{"帧号": 0, "状态": st, "得分": f"{score:.3f}", "框 (x,y,w,h)": f"{bx},{by},{bw},{bh}"}],
            }

        # Video segment tracking
        start_f = int(media.get("start_frame", 0))
        end_f = int(media.get("end_frame", start_f))
        if end_f < start_f:
            start_f, end_f = end_f, start_f
        step = max(1, int(inputs["frame_step"]))
        max_frames = max(1, int(inputs["max_frames"]))
        fps = float(media.get("fps", 24.0))

        tracker = None
        locked = False
        if not is_cross_img:
            tracker = self._make_tracker(ctx.model_path)
            tracker.init(cv2.cvtColor(init_rgb, cv2.COLOR_RGB2BGR), (int(x), int(y), int(w), int(h)))
            locked = True

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")

        out_frames: list[np.ndarray] = []
        rows: list[dict] = []
        trail: list[tuple[int, int]] = []
        lost_streak = 0
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_f))
            cur = start_f
            processed = 0
            est_total = max(1, min(max_frames, (end_f - start_f) // step + 1))
            while cur <= end_f and processed < max_frames:
                ctx.check_cancelled()
                ok_read, bgr = cap.read()
                if not ok_read or bgr is None:
                    break
                if (cur - start_f) % step == 0:
                    ctx.report_progress(processed / est_total, f"跟踪帧 {processed + 1}/{est_total}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    status = "搜索中"
                    score = 0.0
                    cur_box = (0, 0, 0, 0)

                    if locked and tracker is not None:
                        located, bbox = tracker.update(bgr)
                        score = float(tracker.getTrackingScore()) if located else 0.0
                        if located and bbox is not None and score >= score_thresh:
                            cur_box = tuple(int(round(float(v))) for v in bbox)  # type: ignore[assignment]
                            status = "锁定"
                            lost_streak = 0
                        else:
                            lost_streak += 1
                            status = "丢失"
                            if auto_reloc and lost_streak >= 3:
                                locked = False

                    if not locked:
                        rscore, rbox = _relocate_template_in_frame(bgr, tpl_bgr, tpl_hist)
                        score = rscore
                        if rscore >= reloc_thresh and rbox[2] >= 8 and rbox[3] >= 8:
                            tracker = self._make_tracker(ctx.model_path)
                            tracker.init(bgr, rbox)
                            locked = True
                            lost_streak = 0
                            cur_box = rbox
                            status = "重定位锁定"
                        else:
                            status = "全局搜索中"

                    if status in ("锁定", "重定位锁定") and draw_trail:
                        trail.append((cur_box[0] + cur_box[2] // 2, cur_box[1] + cur_box[3] // 2))

                    out_frames.append(self._draw_overlay(rgb, cur_box, score, cur, status, trail if draw_trail else []))
                    rows.append({
                        "帧号": cur,
                        "状态": status,
                        "得分": f"{score:.3f}",
                        "框 (x,y,w,h)": f"{cur_box[0]}, {cur_box[1]}, {cur_box[2]}, {cur_box[3]}" if status in ("锁定", "重定位锁定") else "-",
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
