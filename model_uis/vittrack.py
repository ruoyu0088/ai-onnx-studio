"""ViTTrack 单目标跟踪专属 UI (示范脚本)."""

from __future__ import annotations

import cv2

from ui_sdk import (
    DetectionOverlay,
    ImageBoxInput,
    ImageInput,
    JsonOutput,
    ModelUI,
)


class ViTTrackUI(ModelUI):
    title = "ViTTrack 单目标跟踪"
    description = "在模板图上框选目标（支持键盘步进微调框），再在搜索图中定位该目标并给出跟踪置信度。"
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageBoxInput("template", label="1. 模板图与初始目标框"),
            ImageInput("search", label="2. 搜索图（留空则默认在模板图上自测）", allow_camera=True),
        ]

    def build_outputs(self):
        return [
            DetectionOverlay("result", label="目标跟踪定位结果"),
            JsonOutput("meta", label="跟踪得分与边界框"),
        ]

    def run(self, ctx, inputs):
        tpl = inputs["template"]
        tpl_rgb = tpl.get("image") if isinstance(tpl, dict) else None
        if tpl_rgb is None:
            raise ValueError("请先在「模板图」中选择或粘贴一张图片，并框选要跟踪的目标")

        x, y, w, h = tpl.get("box", (0, 0, 0, 0))
        if w < 6 or h < 6:
            raise ValueError("初始目标框过小，请重新框选或使用键盘微调框大小")

        search_rgb = inputs.get("search")
        if search_rgb is None:
            search_rgb = tpl_rgb

        params = cv2.TrackerVit_Params()
        params.net = ctx.model_path
        tracker = cv2.TrackerVit.create(params)

        tpl_bgr = cv2.cvtColor(tpl_rgb, cv2.COLOR_RGB2BGR)
        search_bgr = cv2.cvtColor(search_rgb, cv2.COLOR_RGB2BGR)

        tracker.init(tpl_bgr, (int(x), int(y), int(w), int(h)))
        ok, bbox = tracker.update(search_bgr)
        score = float(tracker.getTrackingScore()) if ok else 0.0

        dets = []
        info = {"found": bool(ok), "score": round(score, 4), "init_box": [x, y, w, h], "tracked_box": None}
        if ok and bbox is not None:
            bx, by, bw, bh = [int(round(float(v))) for v in bbox]
            info["tracked_box"] = [bx, by, bw, bh]
            dets.append({
                "box": (bx, by, bx + bw, by + bh),
                "label": "Tracked",
                "score": score,
            })

        return {"result": (search_rgb, dets), "meta": info}
