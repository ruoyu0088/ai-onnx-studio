"""Rich output visualization widgets for AI ONNX Studio."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import threading
import time
import wave
from typing import Any

import cv2
import numpy as np
from imgui_bundle import imgui
from imgui_kit import (
    DataGrid,
    ImagePreview,
    copy_text,
    current_dialogs,
    current_fonts,
    current_theme,
    danger_button,
    save_rgba_png,
    success_button,
    u32,
    with_alpha,
)

from .base import OutputWidget
from .image_canvas import InteractiveImageCanvas
from .inputs import SteppedSlider


def _rows_to_csv(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    fieldnames: list[str] = []
    for r in rows:
        if isinstance(r, dict):
            for k in r.keys():
                ks = str(k)
                if ks not in fieldnames:
                    fieldnames.append(ks)
    if not fieldnames:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        if isinstance(r, dict):
            writer.writerow({str(k): v for k, v in r.items()})
    return buf.getvalue()


def _save_rows_csv(path: str, rows: list[dict[str, Any]]) -> None:
    if not path or not rows:
        return
    if not path.lower().endswith(".csv"):
        path += ".csv"
    text = _rows_to_csv(rows)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(text)


def _to_rgba(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 2:
        if arr.dtype != np.uint8:
            lo, hi = float(np.min(arr)), float(np.max(arr))
            norm = (arr - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(arr, dtype=np.float32)
            arr = (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3]
        if rgb.dtype != np.uint8:
            if float(np.max(rgb)) <= 1.05:
                rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    else:
        return np.zeros((16, 16, 4), dtype=np.uint8)
    h, w = rgb.shape[:2]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = 255
    return rgba


def _checkerboard_blend(rgba: np.ndarray, tile: int = 12) -> np.ndarray:
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w))
    pat = (((yy // tile) + (xx // tile)) % 2 == 0)
    bg = np.where(pat[:, :, None], 210, 165).astype(np.float32)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg = rgba[:, :, :3].astype(np.float32)
    comp = fg * alpha + bg * (1.0 - alpha)
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(comp, 0, 255).astype(np.uint8)
    out[:, :, 3] = 255
    return out


class ImageOutput(OutputWidget):
    """Displays a single image or a (before, after) comparison pair with Save PNG."""

    def __init__(self, key: str, label: str = "图像输出", *, height: float = 420.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._rgba_primary: np.ndarray | None = None
        self._rgba_before: np.ndarray | None = None
        self._view_mode = 0  # 0=结果, 1=并排对比, 2=卷帘对比
        self._wipe = SteppedSlider(f"wipe_{key}", "卷帘位置", min_val=0.0, max_val=1.0, default=0.5, step=0.05)
        self._prev = InteractiveImageCanvas(f"##img_out_{key}", title=f"大图查看 - {self.label}", placeholder="运行推理后显示图像输出")
        self._prev_before = InteractiveImageCanvas(f"##img_out_b_{key}", title=f"原图大图 - {self.label}", placeholder="原图")

    def set_data(self, data: Any) -> None:
        if data is None:
            self.clear()
            return
        if isinstance(data, tuple) and len(data) == 2:
            self._rgba_before = _to_rgba(data[0])
            self._rgba_primary = _to_rgba(data[1])
            self._prev_before.set_array(self._rgba_before)
            self._view_mode = 1
        else:
            self._rgba_before = None
            self._rgba_primary = _to_rgba(data)
            self._view_mode = 0
        self._refresh_texture()
        self._has_data = True

    def _refresh_texture(self) -> None:
        if self._rgba_primary is None:
            self._prev.clear()
            return
        if self._rgba_before is not None and self._view_mode == 2:
            a = self._rgba_before
            b = self._rgba_primary
            if a.shape[:2] != b.shape[:2]:
                a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
            split_x = int(round(float(self._wipe.get_value()) * b.shape[1]))
            comp = b.copy()
            comp[:, :split_x] = a[:, :split_x]
            if 0 < split_x < b.shape[1]:
                comp[:, max(0, split_x - 1) : min(b.shape[1], split_x + 1), :3] = 255
            self._prev.set_array(comp)
        else:
            self._prev.set_array(self._rgba_primary)

    def clear(self) -> None:
        super().clear()
        self._rgba_primary = None
        self._rgba_before = None
        self._prev.clear()
        self._prev_before.clear()

    def _save_png(self, path: str) -> None:
        if not path or self._rgba_primary is None:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        save_rgba_png(path, self._rgba_primary)

    def render(self) -> None:
        imgui.push_id(f"img_out_{self.key}")
        th = current_theme()
        imgui.text(self.label)
        if self._rgba_primary is not None:
            h, w = self._rgba_primary.shape[:2]
            imgui.same_line()
            imgui.text_colored(th.text_muted, f"({w}×{h})")
            if self._rgba_before is not None:
                imgui.same_line()
                for idx, name in enumerate(("结果", "并排对比", "卷帘对比")):
                    if idx > 0:
                        imgui.same_line()
                    if imgui.radio_button(name, self._view_mode == idx):
                        self._view_mode = idx
                        self._refresh_texture()
            imgui.same_line()
            if imgui.small_button("保存 PNG"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file("保存输出图片", filters=["PNG", "*.png"], callback=self._save_png)

        if self._rgba_before is not None and self._view_mode == 1:
            half_w = max(80.0, (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) * 0.5)
            self._prev.render_toolbar(hint_text="滚轮缩放 / 拖动平移")
            self._prev_before.render_canvas(width=half_w, height=self.height, allow_left_pan=True)
            imgui.same_line()
            self._prev.render_canvas(width=half_w, height=self.height, allow_left_pan=True)
        else:
            if self._rgba_before is not None and self._view_mode == 2:
                if self._wipe.render():
                    self._refresh_texture()
            self._prev.render_toolbar(hint_text="滚轮缩放 / 拖动平移")
            self._prev.render_canvas(width=0.0, height=self.height, allow_left_pan=True)
        self._prev.render_popout_modal(allow_left_pan=True, hint_text="滚轮缩放 | 左/右键拖动平移")
        imgui.pop_id()

    def dispose(self) -> None:
        self._prev.destroy()
        self._prev_before.destroy()


class DetectionOverlay(OutputWidget):
    """Draws bounding boxes, class labels, scores, and optional keypoints on an RGB image."""

    _COLORS = [
        (59, 130, 246),
        (16, 185, 129),
        (245, 158, 11),
        (239, 68, 68),
        (168, 85, 247),
        (6, 182, 212),
    ]

    def __init__(self, key: str, label: str = "检测可视化", *, height: float = 420.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._rgba: np.ndarray | None = None
        self._count: int = 0
        self._prev = InteractiveImageCanvas(f"##det_out_{key}", title=f"检测结果大图 - {self.label}", placeholder="运行推理后显示目标检测结果")

    def set_data(self, data: Any) -> None:
        if data is None:
            self.clear()
            return
        if isinstance(data, tuple) and len(data) == 2:
            img, dets = data
        else:
            img, dets = data, []
        rgba = _to_rgba(img).copy()
        rgb = np.ascontiguousarray(rgba[:, :, :3])
        h, w = rgb.shape[:2]
        dets = list(dets or [])
        self._count = len(dets)

        for idx, d in enumerate(dets):
            box = d.get("box")
            if not box or len(box) < 4:
                continue
            x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
            x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
            x2, y2 = max(0, min(w - 1, x2)), max(0, min(h - 1, y2))
            col = self._COLORS[idx % len(self._COLORS)]
            thick = max(2, int(round(min(w, h) / 260.0)))
            cv2.rectangle(rgb, (x1, y1), (x2, y2), col, thick)

            lbl = str(d.get("label", ""))
            score = d.get("score")
            txt = f"{lbl} {float(score):.2f}" if score is not None else lbl
            if txt.strip():
                font_scale = max(0.45, min(0.85, min(w, h) / 720.0))
                (tw, th_t), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                ty1 = max(0, y1 - th_t - base - 4)
                ty2 = ty1 + th_t + base + 4
                cv2.rectangle(rgb, (x1, ty1), (min(w - 1, x1 + tw + 6), ty2), col, -1)
                cv2.putText(rgb, txt, (x1 + 3, ty2 - base - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

            kps = d.get("keypoints") or []
            for kp in kps:
                if len(kp) >= 2:
                    kx, ky = int(round(float(kp[0]))), int(round(float(kp[1])))
                    cv2.circle(rgb, (kx, ky), max(2, thick + 1), (255, 230, 0), -1)

        rgba[:, :, :3] = rgb
        self._rgba = rgba
        self._prev.set_array(rgba)
        self._has_data = True

    def clear(self) -> None:
        super().clear()
        self._rgba = None
        self._count = 0
        self._prev.clear()

    def _save_png(self, path: str) -> None:
        if not path or self._rgba is None:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        save_rgba_png(path, self._rgba)

    def render(self) -> None:
        imgui.push_id(f"det_out_{self.key}")
        imgui.text(self.label)
        if self._has_data:
            imgui.same_line()
            imgui.text_colored(current_theme().green, f"检测到 {self._count} 个目标")
            imgui.same_line()
            if imgui.small_button("保存 PNG"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file("保存检测结果", filters=["PNG", "*.png"], callback=self._save_png)
        self._prev.render_toolbar(hint_text="滚轮缩放 / 拖动平移")
        self._prev.render_canvas(width=0.0, height=self.height, allow_left_pan=True)
        self._prev.render_popout_modal(allow_left_pan=True, hint_text="滚轮缩放 | 左/右键拖动平移")
        imgui.pop_id()

    def dispose(self) -> None:
        self._prev.destroy()


class MaskOverlay(OutputWidget):
    """Visualizes segmentation masks, alpha mattes, or depth maps with Overlay / Cutout / Heatmap modes."""

    def __init__(self, key: str, label: str = "遮罩 / 深度图输出", *, height: float = 420.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._rgb: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._cutout_rgba: np.ndarray | None = None
        self._mode = 0  # 0=叠加, 1=透明抠图, 2=伪彩色热力图, 3=原图
        self._opacity = SteppedSlider(f"op_{key}", "叠加透明度", min_val=0.0, max_val=1.0, default=0.55, step=0.05)
        self._prev = InteractiveImageCanvas(f"##mask_out_{key}", title=f"遮罩/深度图大图 - {self.label}", placeholder="运行推理后显示遮罩 / 抠图 / 深度图")

    def set_data(self, data: Any) -> None:
        if data is None:
            self.clear()
            return
        if isinstance(data, tuple) and len(data) == 2:
            img, mask = data
            self._rgb = _to_rgba(img)[:, :, :3]
            m = np.asarray(mask, dtype=np.float32)
            if m.ndim == 3:
                m = m[:, :, 0]
            lo, hi = float(np.min(m)), float(np.max(m))
            if hi > 1.05 or lo < -0.05:
                m = (m - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(m)
            m = np.clip(m, 0.0, 1.0)
            if m.shape[:2] != self._rgb.shape[:2]:
                m = cv2.resize(m, (self._rgb.shape[1], self._rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            self._mask = m
        else:
            m = np.asarray(data, dtype=np.float32)
            if m.ndim == 3:
                m = m[:, :, 0]
            lo, hi = float(np.min(m)), float(np.max(m))
            m = (m - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(m)
            self._mask = np.clip(m, 0.0, 1.0)
            self._rgb = None
            self._mode = 2
        self._rebuild_preview()
        self._has_data = True

    def _rebuild_preview(self) -> None:
        if self._mask is None:
            self._prev.clear()
            return
        mask_u8 = (self._mask * 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(mask_u8, cv2.COLORMAP_INFERNO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        if self._rgb is None or self._mode == 2:
            self._cutout_rgba = _to_rgba(heat_rgb)
            self._prev.set_array(self._cutout_rgba)
        elif self._mode == 3:
            self._cutout_rgba = _to_rgba(self._rgb)
            self._prev.set_array(self._cutout_rgba)
        elif self._mode == 1:
            h, w = self._rgb.shape[:2]
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = self._rgb
            rgba[:, :, 3] = mask_u8
            self._cutout_rgba = rgba
            self._prev.set_array(_checkerboard_blend(rgba))
        else:
            alpha = float(self._opacity.get_value())
            blend = (self._rgb.astype(np.float32) * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha)
            self._cutout_rgba = _to_rgba(np.clip(blend, 0, 255).astype(np.uint8))
            self._prev.set_array(self._cutout_rgba)

    def clear(self) -> None:
        super().clear()
        self._rgb = None
        self._mask = None
        self._cutout_rgba = None
        self._prev.clear()

    def _save_png(self, path: str) -> None:
        if not path or self._cutout_rgba is None:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        save_rgba_png(path, self._cutout_rgba)

    def render(self) -> None:
        imgui.push_id(f"mask_out_{self.key}")
        imgui.text(self.label)
        if self._has_data:
            imgui.same_line()
            for idx, name in enumerate(("叠加", "透明抠图", "热力图", "原图")):
                if idx > 0:
                    imgui.same_line()
                if imgui.radio_button(name, self._mode == idx):
                    self._mode = idx
                    self._rebuild_preview()
            imgui.same_line()
            if imgui.small_button("保存 PNG"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file("保存结果图", filters=["PNG", "*.png"], callback=self._save_png)
            if self._mode == 0 and self._rgb is not None:
                if self._opacity.render():
                    self._rebuild_preview()
        self._prev.render_toolbar(hint_text="滚轮缩放 / 拖动平移")
        self._prev.render_canvas(width=0.0, height=self.height, allow_left_pan=True)
        self._prev.render_popout_modal(allow_left_pan=True, hint_text="滚轮缩放 | 左/右键拖动平移")
        imgui.pop_id()

    def dispose(self) -> None:
        self._prev.destroy()


class TopKBarOutput(OutputWidget):
    """Horizontal bar chart for classification Top-K probabilities."""

    def __init__(self, key: str, label: str = "Top-K 分类结果") -> None:
        super().__init__(key, label)
        self._items: list[tuple[str, float]] = []

    def set_data(self, data: Any) -> None:
        self._items = [(str(k), float(v)) for k, v in (data or [])]
        self._has_data = bool(self._items)

    def clear(self) -> None:
        super().clear()
        self._items.clear()

    def render(self) -> None:
        imgui.push_id(f"topk_{self.key}")
        th = current_theme()
        imgui.text(self.label)
        if not self._items:
            imgui.text_colored(th.text_muted, "暂无分类结果")
            imgui.pop_id()
            return
        for idx, (name, score) in enumerate(self._items):
            frac = float(np.clip(score, 0.0, 1.0))
            imgui.text(f"{idx + 1}. {name}")
            imgui.push_style_color(imgui.Col_.plot_histogram, th.accent if idx == 0 else th.cyan)
            imgui.progress_bar(frac, imgui.ImVec2(-1.0, 18.0), f"{frac * 100:.2f}%")
            imgui.pop_style_color()
        imgui.pop_id()


class TextOutput(OutputWidget):
    def __init__(self, key: str, label: str = "文本输出", *, height: float = 150.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._text = ""

    def set_data(self, data: Any) -> None:
        self._text = "" if data is None else str(data)
        self._has_data = bool(self._text)

    def clear(self) -> None:
        super().clear()
        self._text = ""

    def render(self) -> None:
        imgui.push_id(f"txt_out_{self.key}")
        imgui.text(self.label)
        if self._text:
            imgui.same_line()
            if imgui.small_button("复制文本"):
                copy_text(self._text)
        imgui.input_text_multiline(
            "##ro",
            self._text,
            imgui.ImVec2(-1.0, self.height),
            imgui.InputTextFlags_.read_only,
        )
        imgui.pop_id()


def _repair_svg_xml(svg_str: str) -> str:
    """Best-effort repair for truncated LLM-generated SVG so valid prefix paths can still render."""
    import re

    s = (svg_str or "").strip()
    if "<svg" not in s:
        return s
    s = s[s.index("<svg"):]
    # Strip any trailing </svg> that was blindly appended inside an unclosed tag/quote
    if s.endswith("</svg>"):
        before = s[:-6].rstrip()
        if before.count('"') % 2 == 1 or before.rfind("<") > before.rfind(">"):
            s = before
        else:
            s = s[: s.rindex("</svg>") + 6]

    # Handle an incomplete trailing tag (e.g. `<path d="M86.4,...c1.1`)
    last_lt = s.rfind("<")
    last_gt = s.rfind(">")
    if last_lt > last_gt:
        tail_tag = s[last_lt:]
        if tail_tag.startswith("<path") and 'd="' in tail_tag:
            # Trim incomplete trailing command fragment (e.g. `c1.1`) back to last space/comma/digit-complete segment
            cleaned_tail = re.sub(r"[a-zA-Z][^a-zA-Z]*$", "", tail_tag).rstrip(" ,-")
            if cleaned_tail.count('"') % 2 == 1:
                cleaned_tail += '"'
            s = s[:last_lt] + cleaned_tail + "/>"
        else:
            s = s[:last_lt]

    # Close any unclosed container tags (simple stack)
    stack: list[str] = []
    for m in re.finditer(r"<(/?)([a-zA-Z][\w:-]*)([^>]*?)(/?)>", s):
        is_close, tag, _attrs, is_self = m.group(1) == "/", m.group(2), m.group(3), m.group(4) == "/"
        if is_self:
            continue
        if is_close:
            if tag in stack:
                while stack:
                    popped = stack.pop()
                    if popped == tag:
                        break
        else:
            stack.append(tag)
    while stack:
        s += f"</{stack.pop()}>"
    return s


def _make_checkerboard_rgba(w: int, h: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    pat = (((yy // cell) + (xx // cell)) & 1).astype(np.uint8)
    bg = np.empty((h, w, 4), dtype=np.uint8)
    c1, c2 = 228, 198
    gray = np.where(pat == 0, c1, c2).astype(np.uint8)
    bg[:, :, 0] = gray
    bg[:, :, 1] = gray
    bg[:, :, 2] = gray
    bg[:, :, 3] = 255
    return bg


class SvgOutput(OutputWidget):
    """Interactive visual SVG preview (zoom/pan/popout via resvg_py) + Save SVG/PNG + Copy source."""

    def __init__(self, key: str, label: str = "SVG 矢量图预览", *, height: float = 340.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._svg: str = ""
        self._status: str = ""
        self._render_err: str = ""
        self._white_bg: bool = True
        self._rgba_raw: np.ndarray | None = None
        self._canvas = InteractiveImageCanvas(
            f"##svg_canvas_{key}",
            title=f"大图查看 SVG - {label}",
            placeholder="暂无有效 SVG 矢量预览",
        )

    def _rerender_svg(self, size: int = 2048) -> None:
        self._render_err = ""
        self._rgba_raw = None
        if not self._svg.strip():
            self._canvas.clear()
            return
        try:
            import resvg_py
            from PIL import Image
            try:
                png = resvg_py.svg_to_bytes(svg_string=self._svg, width=size, height=size, dpi=96.0)
            except Exception as first_err:
                repaired = _repair_svg_xml(self._svg)
                try:
                    png = resvg_py.svg_to_bytes(svg_string=repaired, width=size, height=size, dpi=96.0)
                    self._render_err = f"原 SVG 存在截断/语法不完整，已自动修复预览 ({str(first_err)[:60]})"
                except Exception as second_err:
                    self._render_err = f"SVG 渲染失败: {second_err}"
                    self._canvas.clear()
                    return
            im = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
            self._rgba_raw = np.asarray(im, dtype=np.uint8)
            if not np.any(self._rgba_raw[:, :, 3] > 0) and not self._render_err:
                self._render_err = "SVG 画布为空白（模型可能陷入复读或未闭合路径，可调高「防复读惩罚」或换「随机种子」重试）"
            self._update_canvas_bg()
        except Exception as exc:
            self._render_err = f"SVG 渲染异常: {exc}"
            self._canvas.clear()

    def _update_canvas_bg(self) -> None:
        if self._rgba_raw is None:
            self._canvas.clear()
            return
        h, w = self._rgba_raw.shape[:2]
        alpha = self._rgba_raw[:, :, 3:4].astype(np.float32) / 255.0
        fg = self._rgba_raw[:, :, :3].astype(np.float32)
        if self._white_bg:
            bg = np.full((h, w, 3), 255.0, dtype=np.float32)
        else:
            cell = max(16, min(48, max(h, w) // 40))
            bg = _make_checkerboard_rgba(w, h, cell=cell)[:, :, :3].astype(np.float32)
        comp = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        out = np.concatenate([comp, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)
        self._canvas.set_array(out)

    def set_data(self, data: Any) -> None:
        self._svg = "" if data is None else str(data)
        self._has_data = bool(self._svg.strip())
        self._status = f"{len(self._svg):,} 字符" if self._has_data else ""
        self._rerender_svg(size=2048)
        self._canvas.reset_view()

    def clear(self) -> None:
        super().clear()
        self._svg = ""
        self._status = ""
        self._render_err = ""
        self._rgba_raw = None
        self._canvas.clear()

    def dispose(self) -> None:
        self._canvas.destroy()

    def _save_svg(self, path: str) -> None:
        if not path or not self._svg:
            return
        if not path.lower().endswith(".svg"):
            path = path + ".svg"
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._svg)
            self._status = f"已保存 {os.path.basename(path)}"
        except Exception as exc:
            self._status = f"保存失败: {exc}"

    def _save_png_hd(self, path: str) -> None:
        if not path or not self._svg:
            return
        if not path.lower().endswith(".png"):
            path = path + ".png"
        try:
            import resvg_py
            png = resvg_py.svg_to_bytes(svg_string=_repair_svg_xml(self._svg), width=2048, height=2048, dpi=96.0)
            with open(path, "wb") as f:
                f.write(bytes(png))
            self._status = f"已导出高清 PNG: {os.path.basename(path)}"
        except Exception as exc:
            self._status = f"导出 PNG 失败: {exc}"

    def render(self) -> None:
        imgui.push_id(f"svg_out_{self.key}")
        try:
            th = current_theme()
            imgui.text(self.label)
            if self._status:
                imgui.same_line()
                imgui.text_colored(th.text_muted, self._status)
            if self._svg:
                imgui.same_line()
                with success_button(th):
                    if imgui.small_button("保存 SVG"):
                        dialogs = current_dialogs()
                        if dialogs is not None:
                            dialogs.save_file(
                                "保存 SVG 矢量图",
                                filters=["SVG 矢量图", "*.svg"],
                                callback=self._save_svg,
                            )
                imgui.same_line()
                if imgui.small_button("导出高清 PNG"):
                    dialogs = current_dialogs()
                    if dialogs is not None:
                        dialogs.save_file(
                            "导出 1024px 高清 PNG",
                            filters=["PNG 图像", "*.png"],
                            callback=self._save_png_hd,
                        )
                imgui.same_line()
                if imgui.small_button("复制源码"):
                    copy_text(self._svg)
                    self._status = "已复制 SVG 源码"
                imgui.same_line()
                bg_lbl = "底色: 白底" if self._white_bg else "底色: 透明格"
                if imgui.small_button(bg_lbl):
                    self._white_bg = not self._white_bg
                    self._update_canvas_bg()

            if self._render_err:
                imgui.text_colored(th.amber, f"! {self._render_err}")

            if self._rgba_raw is not None:
                self._canvas.render_toolbar(hint_text="滚轮缩放 | 左键平移 | 大图查看")
                self._canvas.render_canvas(width=0.0, height=self.height, allow_left_pan=True)
                self._canvas.render_popout_modal(allow_left_pan=True, hint_text="滚轮缩放 | 左键/右键平移")
            elif self._has_data and not self._render_err:
                imgui.text_colored(th.text_muted, "未能渲染出可见图形")

            if self._svg and imgui.tree_node("查看 SVG 矢量源码"):
                imgui.input_text_multiline(
                    "##svg_ro",
                    self._svg,
                    imgui.ImVec2(-1.0, 160.0),
                    imgui.InputTextFlags_.read_only,
                )
                imgui.tree_pop()
        finally:
            imgui.pop_id()


class SubtitleOutput(OutputWidget):
    """Timestamped ASR subtitle list with Copy Text / Copy SRT."""

    def __init__(self, key: str, label: str = "语音识别字幕", *, height: float = 200.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._rows: list[dict[str, Any]] = []
        self._grid = DataGrid(f"##sub_grid_{key}", [], empty_text="暂无识别结果")

    def set_data(self, data: Any) -> None:
        rows: list[dict[str, Any]] = []
        for it in data or []:
            s = float(it.get("start", 0.0))
            e = float(it.get("end", 0.0))
            rows.append({
                "开始": f"{s:.2f}s",
                "结束": f"{e:.2f}s",
                "文本": str(it.get("text", "")),
            })
        self._rows = rows
        self._grid.set_data(rows)
        self._has_data = bool(rows)

    def clear(self) -> None:
        super().clear()
        self._rows.clear()
        self._grid.set_data([])

    def render(self) -> None:
        imgui.push_id(f"sub_out_{self.key}")
        imgui.text(self.label)
        if self._rows:
            imgui.same_line()
            if imgui.small_button("复制全文"):
                copy_text("\n".join(r["文本"] for r in self._rows))
            imgui.same_line()
            if imgui.small_button("复制 CSV"):
                copy_text(_rows_to_csv(self._rows))
            imgui.same_line()
            if imgui.small_button("保存 CSV"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file(
                        "保存字幕表格为 CSV",
                        filters=["CSV", "*.csv"],
                        callback=lambda p: _save_rows_csv(p, self._rows),
                    )
        self._grid.render(height=self.height)
        imgui.pop_id()


class AudioOutput(OutputWidget):
    """Interactive zoomable audio waveform output matching AudioInput, with region playback and WAV/MP3 export."""

    def __init__(self, key: str, label: str = "音频输出") -> None:
        super().__init__(key, label)
        self._samples: np.ndarray | None = None
        self._sr: int = 16000
        self._status: str = ""

        # Playback state
        self._playing: bool = False
        self._play_wall_start: float = 0.0
        self._play_from_s: float = 0.0
        self._play_to_s: float = 0.0

        # Waveform zoom/pan & selection state
        self._view_start: float = 0.0
        self._view_span: float = 1.0
        self._panning: bool = False
        self._pan_mouse_x: float = 0.0
        self._pan_start_view: float = 0.0
        self._selecting: bool = False
        self._sel_anchor_s: float = 0.0
        self._sel_start_s: float | None = None
        self._sel_end_s: float | None = None
        self._sel_s_slider = SteppedSlider(f"{key}_osel_s", "选区起点 (秒)", min_val=0.0, max_val=10.0, default=0.0, step=0.1, fmt="%.2f")
        self._sel_e_slider = SteppedSlider(f"{key}_osel_e", "选区终点 (秒)", min_val=0.0, max_val=10.0, default=10.0, step=0.1, fmt="%.2f")

    @property
    def _duration_s(self) -> float:
        if self._samples is None or len(self._samples) == 0:
            return 0.0
        return len(self._samples) / float(max(1, self._sr))

    @property
    def has_selection(self) -> bool:
        return (
            self._sel_start_s is not None
            and self._sel_end_s is not None
            and (self._sel_end_s - self._sel_start_s) >= 0.05
        )

    @property
    def is_playing(self) -> bool:
        if not self._playing:
            return False
        elapsed = time.perf_counter() - self._play_wall_start
        if elapsed >= max(0.05, self._play_to_s - self._play_from_s):
            self._playing = False
            return False
        return True

    def _reset_view_and_selection(self) -> None:
        self._stop_playback()
        self._view_start = 0.0
        self._view_span = 1.0
        self._sel_start_s = None
        self._sel_end_s = None
        dur = max(0.1, self._duration_s)
        self._sel_s_slider.max_val = dur
        self._sel_e_slider.max_val = dur
        self._sel_s_slider.set_value(0.0)
        self._sel_e_slider.set_value(dur)

    def set_data(self, data: Any) -> None:
        if isinstance(data, tuple) and len(data) == 2:
            self._samples = np.asarray(data[0], dtype=np.float32).ravel()
            self._sr = max(8000, int(data[1]))
            self._has_data = len(self._samples) > 0
            self._reset_view_and_selection()
            self._status = f"{self._duration_s:.2f}s @ {self._sr}Hz" if self._has_data else ""
        else:
            self.clear()

    def clear(self) -> None:
        super().clear()
        self._stop_playback()
        self._samples = None
        self._status = ""

    def dispose(self) -> None:
        self._stop_playback()

    def _active_slice(self) -> tuple[np.ndarray | None, float, float]:
        if self._samples is None or len(self._samples) == 0:
            return None, 0.0, 0.0
        dur = self._duration_s
        if self.has_selection:
            s_s = max(0.0, min(dur, float(self._sel_start_s)))  # type: ignore[arg-type]
            e_s = max(s_s, min(dur, float(self._sel_end_s)))    # type: ignore[arg-type]
            i0 = max(0, min(len(self._samples), int(round(s_s * self._sr))))
            i1 = max(i0, min(len(self._samples), int(round(e_s * self._sr))))
            return self._samples[i0:i1], s_s, e_s
        return self._samples, 0.0, dur

    def _play_audio(self) -> None:
        sl, s_s, e_s = self._active_slice()
        if sl is None or len(sl) == 0:
            return
        try:
            import sounddevice as sd
            sd.stop()
            sd.play(sl, self._sr)
            self._playing = True
            self._play_wall_start = time.perf_counter()
            self._play_from_s = s_s
            self._play_to_s = e_s
        except Exception as exc:
            self._playing = False
            self._status = f"播放失败: {exc}"

    def _stop_playback(self) -> None:
        if self._playing:
            self._playing = False
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass

    def _fmt_sec(self, sec: float) -> str:
        m = int(max(0.0, sec) // 60)
        s = max(0.0, sec) - m * 60
        return f"{m:02d}:{s:04.1f}"

    def _apply_zoom(self, factor: float, anchor_frac: float = 0.5) -> None:
        new_span = float(np.clip(self._view_span / factor, 1.0 / 32.0, 1.0))
        center_pos = self._view_start + anchor_frac * self._view_span
        new_start = center_pos - anchor_frac * new_span
        self._view_span = new_span
        self._view_start = float(np.clip(new_start, 0.0, max(0.0, 1.0 - new_span)))

    def _save_wav(self, path: str) -> None:
        sl, _s, _e = self._active_slice()
        if not path or sl is None or len(sl) == 0:
            return
        if not path.lower().endswith(".wav"):
            path = path + ".wav"
        try:
            pcm = np.clip(sl, -1.0, 1.0)
            pcm16 = (pcm * 32767.0).astype(np.int16)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(max(8000, int(self._sr)))
                wf.writeframes(pcm16.tobytes())
            self._status = f"已保存 {os.path.basename(path)}"
        except Exception as exc:
            self._status = f"保存 WAV 失败: {exc}"

    def _save_mp3(self, path: str) -> None:
        sl, _s, _e = self._active_slice()
        if not path or sl is None or len(sl) == 0:
            return
        if not path.lower().endswith(".mp3"):
            path = path + ".mp3"
        sr = max(8000, int(self._sr))
        pcm16 = (np.clip(sl, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        self._status = f"正在编码 {os.path.basename(path)}..."

        def _encode_worker() -> None:
            try:
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "s16le", "-ar", str(sr), "-ac", "1",
                    "-i", "pipe:0",
                    "-codec:a", "libmp3lame", "-q:a", "2",
                    path,
                ]
                proc = subprocess.run(cmd, input=pcm16, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
                if proc.returncode != 0:
                    err = proc.stderr.decode("utf-8", errors="ignore").strip()
                    self._status = f"保存 MP3 失败: {err[:100]}"
                else:
                    self._status = f"已保存 {os.path.basename(path)}"
            except Exception as exc:
                self._status = f"保存 MP3 失败: {exc}"

        threading.Thread(target=_encode_worker, daemon=True).start()

    def render(self) -> None:
        imgui.push_id(f"aud_out_{self.key}")
        try:
            th = current_theme()
            playing = self.is_playing
            dur = self._duration_s

            imgui.text(self.label)
            if self._status:
                imgui.same_line()
                imgui.text_colored(th.text_muted, self._status)

            if self._samples is None or len(self._samples) == 0:
                imgui.text_colored(th.text_muted, "暂无音频输出")
                return

            # Row 1: Play/Stop + Save WAV + Save MP3
            if not playing:
                with success_button(th):
                    lbl = "播放选区###aud_out_play" if self.has_selection else "播放全部###aud_out_play"
                    if imgui.button(lbl):
                        self._play_audio()
            else:
                cur_s = min(self._play_to_s, self._play_from_s + (time.perf_counter() - self._play_wall_start))
                with danger_button(th):
                    if imgui.button(f"停止播放 ({self._fmt_sec(cur_s)})###aud_out_play"):
                        self._stop_playback()

            imgui.same_line()
            wav_lbl = "保存选区 WAV" if self.has_selection else "保存 WAV"
            if imgui.button(wav_lbl):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file(
                        "保存音频为 WAV",
                        filters=["WAV 音频", "*.wav"],
                        callback=self._save_wav,
                    )
            imgui.same_line()
            mp3_lbl = "保存选区 MP3" if self.has_selection else "保存 MP3"
            if imgui.button(mp3_lbl):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file(
                        "保存音频为 MP3",
                        filters=["MP3 音频", "*.mp3"],
                        callback=self._save_mp3,
                    )

            # Row 2: Waveform zoom & selection toolbar (matching AudioInput)
            if imgui.small_button("-##owzout"):
                self._apply_zoom(1.0 / 1.4, 0.5)
            imgui.same_line(0.0, 3.0)
            zoom_pct = int(round((1.0 / max(1e-4, self._view_span)) * 100))
            imgui.text_colored(th.text_muted, f"{zoom_pct}%")
            imgui.same_line(0.0, 3.0)
            if imgui.small_button("+##owzin"):
                self._apply_zoom(1.4, 0.5)
            imgui.same_line(0.0, 6.0)
            if imgui.small_button("全部(1x)"):
                self._view_start = 0.0
                self._view_span = 1.0
            if self.has_selection:
                imgui.same_line(0.0, 8.0)
                if imgui.small_button("清除选区"):
                    self._sel_start_s = None
                    self._sel_end_s = None
                imgui.same_line(0.0, 6.0)
                s_s, e_s = float(self._sel_start_s), float(self._sel_end_s)  # type: ignore[arg-type]
                imgui.text_colored(th.amber, f"已选: {self._fmt_sec(s_s)} ~ {self._fmt_sec(e_s)} ({e_s - s_s:.2f}s)")
            else:
                imgui.same_line(0.0, 8.0)
                imgui.text_colored(th.text_muted, "左键拖选片段 | 滚轮缩放 | 右键平移")

            # Interactive Waveform Canvas (identical visual style to AudioInput)
            avail_w = max(140.0, imgui.get_content_region_avail().x)
            h = 104.0
            ruler_h = 18.0
            p0 = imgui.get_cursor_screen_pos()
            p1 = imgui.ImVec2(p0.x + avail_w, p0.y + h)
            dl = imgui.get_window_draw_list()

            imgui.invisible_button(
                f"##owave_hit_{self.key}",
                imgui.ImVec2(avail_w, h),
                imgui.ButtonFlags_.mouse_button_left
                | imgui.ButtonFlags_.mouse_button_right
                | imgui.ButtonFlags_.mouse_button_middle,
            )
            hovered = imgui.is_item_hovered()

            if dur > 0.0:
                if hovered:
                    wheel = imgui.get_io().mouse_wheel
                    if abs(wheel) > 1e-4:
                        mp = imgui.get_mouse_pos()
                        frac = float(np.clip((mp.x - p0.x) / avail_w, 0.0, 1.0))
                        self._apply_zoom(1.25 if wheel > 0 else (1.0 / 1.25), frac)

                pan_down = imgui.is_mouse_down(imgui.MouseButton_.right) or imgui.is_mouse_down(imgui.MouseButton_.middle)
                pan_click = imgui.is_mouse_clicked(imgui.MouseButton_.right) or imgui.is_mouse_clicked(imgui.MouseButton_.middle)
                if hovered and pan_click:
                    self._panning = True
                    self._pan_mouse_x = imgui.get_mouse_pos().x
                    self._pan_start_view = self._view_start
                if self._panning:
                    if pan_down:
                        dx_frac = (imgui.get_mouse_pos().x - self._pan_mouse_x) / avail_w
                        self._view_start = float(np.clip(self._pan_start_view - dx_frac * self._view_span, 0.0, max(0.0, 1.0 - self._view_span)))
                    else:
                        self._panning = False

                if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
                    mp = imgui.get_mouse_pos()
                    fx = float(np.clip((mp.x - p0.x) / avail_w, 0.0, 1.0))
                    t_s = (self._view_start + fx * self._view_span) * dur
                    self._selecting = True
                    self._sel_anchor_s = t_s
                    self._sel_start_s = t_s
                    self._sel_end_s = t_s
                if self._selecting:
                    if imgui.is_mouse_down(imgui.MouseButton_.left):
                        mp = imgui.get_mouse_pos()
                        fx = float(np.clip((mp.x - p0.x) / avail_w, 0.0, 1.0))
                        t_s = (self._view_start + fx * self._view_span) * dur
                        self._sel_start_s = min(self._sel_anchor_s, t_s)
                        self._sel_end_s = max(self._sel_anchor_s, t_s)
                        self._sel_s_slider.set_value(self._sel_start_s)
                        self._sel_e_slider.set_value(self._sel_end_s)
                    else:
                        self._selecting = False
                        if self._sel_start_s is not None and self._sel_end_s is not None and (self._sel_end_s - self._sel_start_s) < 0.05:
                            self._sel_start_s = None
                            self._sel_end_s = None

            # Draw background, ruler, and center axis
            dl.add_rect_filled(p0, p1, u32(th.surface_alt), 4.0)
            dl.add_rect_filled(p0, imgui.ImVec2(p1.x, p0.y + ruler_h), u32(with_alpha(th.card_bg, 0.85)), 4.0)
            dl.add_rect(p0, p1, u32(th.border), 4.0, 1.0)
            wave_top = p0.y + ruler_h
            wave_h = h - ruler_h
            mid_y = wave_top + wave_h * 0.5
            dl.add_line(imgui.ImVec2(p0.x, mid_y), imgui.ImVec2(p1.x, mid_y), u32(with_alpha(th.border, 0.6)), 1.0)

            # Time ruler labels
            if dur > 0.0:
                v0_s = self._view_start * dur
                v1_s = (self._view_start + self._view_span) * dur
                n_ticks = max(3, min(7, int(avail_w // 85)))
                for ti in range(n_ticks):
                    frac = ti / max(1, n_ticks - 1)
                    tx = p0.x + frac * (avail_w - 42.0) + 4.0
                    ts = v0_s + frac * (v1_s - v0_s)
                    dl.add_text(imgui.ImVec2(tx, p0.y + 2.0), u32(th.text_muted), self._fmt_sec(ts))

            # Draw symmetrical peak-amplitude waveform bars
            s_i0 = int(round(self._view_start * len(self._samples)))
            s_i1 = max(s_i0 + 1, int(round((self._view_start + self._view_span) * len(self._samples))))
            vis_samples = self._samples[s_i0:s_i1]
            if len(vis_samples) > 0:
                n_bars = max(40, min(260, int(avail_w // 2.5)))
                step = max(1, len(vis_samples) // n_bars)
                bar_w = avail_w / n_bars
                col_main = u32(th.accent)
                for i in range(n_bars):
                    seg = vis_samples[i * step : (i + 1) * step]
                    if len(seg) == 0:
                        break
                    amp = float(np.max(np.abs(seg)))
                    bh = max(1.0, min(wave_h * 0.44, amp * wave_h * 0.44))
                    x = p0.x + i * bar_w + bar_w * 0.5
                    dl.add_line(imgui.ImVec2(x, mid_y - bh), imgui.ImVec2(x, mid_y + bh), col_main, 1.5)

            # Draw selection highlight overlay
            if self.has_selection and dur > 0.0:
                v0_s = self._view_start * dur
                v_dur = max(1e-4, self._view_span * dur)
                sx0 = p0.x + float(np.clip((float(self._sel_start_s) - v0_s) / v_dur, 0.0, 1.0)) * avail_w  # type: ignore[arg-type]
                sx1 = p0.x + float(np.clip((float(self._sel_end_s) - v0_s) / v_dur, 0.0, 1.0)) * avail_w    # type: ignore[arg-type]
                if sx1 > sx0 + 1.0:
                    dl.add_rect_filled(imgui.ImVec2(sx0, wave_top), imgui.ImVec2(sx1, p1.y), u32(with_alpha(th.amber, 0.24)), 0.0)
                    dl.add_line(imgui.ImVec2(sx0, wave_top), imgui.ImVec2(sx0, p1.y), u32(th.amber), 2.0)
                    dl.add_line(imgui.ImVec2(sx1, wave_top), imgui.ImVec2(sx1, p1.y), u32(th.amber), 2.0)

            # Draw live playhead cursor
            if playing and dur > 0.0:
                cur_s = min(self._play_to_s, self._play_from_s + (time.perf_counter() - self._play_wall_start))
                v0_s = self._view_start * dur
                v_dur = max(1e-4, self._view_span * dur)
                frac = (cur_s - v0_s) / v_dur
                if 0.0 <= frac <= 1.0:
                    px = p0.x + frac * avail_w
                    dl.add_line(imgui.ImVec2(px, wave_top), imgui.ImVec2(px, p1.y), u32(th.red), 2.0)

            # Keyboard-friendly fine-tuning for selection range
            if dur > 0.1:
                if imgui.tree_node("精确选区时间微调（键盘步进）"):
                    if self._sel_s_slider.render():
                        s_v = float(self._sel_s_slider.get_value())
                        e_v = max(s_v + 0.1, float(self._sel_e_slider.get_value()))
                        self._sel_e_slider.set_value(min(dur, e_v))
                        self._sel_start_s = s_v
                        self._sel_end_s = float(self._sel_e_slider.get_value())
                    if self._sel_e_slider.render():
                        e_v = float(self._sel_e_slider.get_value())
                        s_v = min(e_v - 0.1, float(self._sel_s_slider.get_value()))
                        self._sel_s_slider.set_value(max(0.0, s_v))
                        self._sel_start_s = float(self._sel_s_slider.get_value())
                        self._sel_end_s = e_v
                    imgui.tree_pop()
        finally:
            imgui.pop_id()


class TableOutput(OutputWidget):
    def __init__(self, key: str, label: str = "表格输出", *, height: float = 190.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._rows: list[dict[str, Any]] = []
        self._grid = DataGrid(f"##tbl_out_{key}", [], empty_text="暂无表格数据")

    def set_data(self, data: Any) -> None:
        rows = list(data or [])
        self._rows = [r for r in rows if isinstance(r, dict)]
        self._grid.set_data(rows)
        self._has_data = bool(rows)

    def clear(self) -> None:
        super().clear()
        self._rows.clear()
        self._grid.set_data([])

    def render(self) -> None:
        imgui.push_id(f"tbl_out_{self.key}")
        imgui.text(self.label)
        if self._rows:
            imgui.same_line()
            if imgui.small_button("复制 CSV"):
                copy_text(_rows_to_csv(self._rows))
            imgui.same_line()
            if imgui.small_button("保存 CSV"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file(
                        "保存表格为 CSV",
                        filters=["CSV", "*.csv"],
                        callback=lambda p: _save_rows_csv(p, self._rows),
                    )
        self._grid.render(height=self.height)
        imgui.pop_id()


class JsonOutput(OutputWidget):
    def __init__(self, key: str, label: str = "JSON 输出", *, height: float = 160.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._text = ""

    def set_data(self, data: Any) -> None:
        if data is None:
            self.clear()
            return
        try:
            self._text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
        except Exception:
            self._text = str(data)
        self._has_data = True

    def clear(self) -> None:
        super().clear()
        self._text = ""

    def render(self) -> None:
        imgui.push_id(f"json_out_{self.key}")
        imgui.text(self.label)
        if self._text:
            imgui.same_line()
            if imgui.small_button("复制 JSON"):
                copy_text(self._text)
        fonts = current_fonts()
        if fonts is not None:
            with fonts.use_mono():
                imgui.input_text_multiline("##ro", self._text, imgui.ImVec2(-1.0, self.height), imgui.InputTextFlags_.read_only)
        else:
            imgui.input_text_multiline("##ro", self._text, imgui.ImVec2(-1.0, self.height), imgui.InputTextFlags_.read_only)
        imgui.pop_id()


class TensorStatsOutput(OutputWidget):
    """Displays tensor shapes, dtypes, min/max/mean/std, preview slice, and Save .npy."""

    def __init__(self, key: str, label: str = "输出张量统计") -> None:
        super().__init__(key, label)
        self._tensors: dict[str, np.ndarray] = {}
        self._rows: list[dict[str, Any]] = []
        self._grid = DataGrid(f"##ts_grid_{key}", [], empty_text="运行推理后显示输出张量统计")

    def set_data(self, data: Any) -> None:
        self._tensors.clear()
        self._rows.clear()
        if data is None:
            self.clear()
            return
        if isinstance(data, dict):
            items = list(data.items())
        elif isinstance(data, (list, tuple)):
            items = [(f"output_{i}", v) for i, v in enumerate(data)]
        else:
            items = [("output", data)]

        for name, val in items:
            arr = np.asarray(val)
            self._tensors[str(name)] = arr
            flat = arr.ravel()
            if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                mn = f"{float(np.min(arr)):.4g}"
                mx = f"{float(np.max(arr)):.4g}"
                mean = f"{float(np.mean(arr)):.4g}"
                std = f"{float(np.std(arr)):.4g}"
            else:
                mn = mx = mean = std = "-"
            preview = ", ".join(f"{x:.3g}" if isinstance(x, (float, np.floating)) else str(x) for x in flat[:6])
            self._rows.append({
                "名称": str(name),
                "Shape": str(list(arr.shape)),
                "DType": str(arr.dtype),
                "Min": mn,
                "Max": mx,
                "Mean": mean,
                "Std": std,
                "前6项": preview,
            })
        self._grid.set_data(self._rows)
        self._has_data = bool(self._rows)

    def clear(self) -> None:
        super().clear()
        self._tensors.clear()
        self._rows.clear()
        self._grid.set_data([])

    def _save_npz(self, path: str) -> None:
        if not path or not self._tensors:
            return
        if not path.lower().endswith(".npz"):
            path += ".npz"
        np.savez(path, **self._tensors)

    def render(self) -> None:
        imgui.push_id(f"tstat_{self.key}")
        imgui.text(self.label)
        if self._tensors:
            imgui.same_line()
            if imgui.small_button("复制 CSV"):
                copy_text(_rows_to_csv(self._rows))
            imgui.same_line()
            if imgui.small_button("保存 CSV"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file(
                        "保存张量统计为 CSV",
                        filters=["CSV", "*.csv"],
                        callback=lambda p: _save_rows_csv(p, self._rows),
                    )
            imgui.same_line()
            if imgui.small_button("导出 .npz"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.save_file("导出张量 (.npz)", filters=["NumPy Archive", "*.npz"], callback=self._save_npz)
        self._grid.render(height=180.0)
        imgui.pop_id()


class VideoOutput(OutputWidget):
    """Interactive video segment player with Play/Pause, keyboard-stepped scrubber, zoom/pan, popout, and Export MP4."""

    def __init__(self, key: str, label: str = "视频处理输出", *, height: float = 420.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._frames_rgb: list[np.ndarray] = []
        self._fps: float = 24.0
        self._playing: bool = False
        self._last_tick: float = 0.0
        self._cur_idx: int = 0
        self._scrubber = SteppedSlider(f"vout_{key}", "输出帧号 (方向键逐帧查看)", min_val=0, max_val=0, default=0, step=1, is_int=True)
        self._canvas = InteractiveImageCanvas(
            f"##vid_out_{key}",
            title=f"视频结果大图 - {self.label}",
            placeholder="运行推理后显示处理后的视频片段或图像",
        )

    @property
    def is_playing(self) -> bool:
        return self._playing and len(self._frames_rgb) > 1

    def set_data(self, data: Any) -> None:
        self._playing = False
        self._frames_rgb.clear()
        if data is None:
            self.clear()
            return
        if isinstance(data, tuple) and len(data) == 2 and isinstance(data[0], list):
            frames, fps = data
            self._frames_rgb = [np.ascontiguousarray(_to_rgba(f)[:, :, :3], dtype=np.uint8) for f in frames if f is not None]
            self._fps = max(1.0, float(fps or 24.0))
        elif isinstance(data, list):
            self._frames_rgb = [np.ascontiguousarray(_to_rgba(f)[:, :, :3], dtype=np.uint8) for f in data if f is not None]
            self._fps = 24.0
        elif isinstance(data, np.ndarray):
            self._frames_rgb = [np.ascontiguousarray(_to_rgba(data)[:, :, :3], dtype=np.uint8)]
            self._fps = 24.0
        else:
            self.clear()
            return

        if not self._frames_rgb:
            self.clear()
            return

        self._cur_idx = 0
        self._scrubber.max_val = max(0, len(self._frames_rgb) - 1)
        self._scrubber.set_value(0)
        self._show_frame(0)
        self._canvas.reset_view()
        self._has_data = True

    def _show_frame(self, idx: int) -> None:
        if not self._frames_rgb:
            return
        idx = max(0, min(len(self._frames_rgb) - 1, idx))
        self._cur_idx = idx
        self._scrubber.set_value(idx)
        self._canvas.set_array(_to_rgba(self._frames_rgb[idx]))

    def clear(self) -> None:
        super().clear()
        self._playing = False
        self._frames_rgb.clear()
        self._cur_idx = 0
        self._canvas.clear()

    def _export_mp4(self, path: str) -> None:
        if not path or not self._frames_rgb:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        h, w = self._frames_rgb[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, self._fps, (w, h))
        try:
            for rgb in self._frames_rgb:
                if rgb.shape[:2] != (h, w):
                    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()

    def _save_current_png(self, path: str) -> None:
        if not path or not self._frames_rgb:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        rgba = _to_rgba(self._frames_rgb[self._cur_idx])
        save_rgba_png(path, rgba)

    def render(self) -> None:
        imgui.push_id(f"vid_out_{self.key}")
        try:
            th = current_theme()
            if self._playing and len(self._frames_rgb) > 1:
                now = time.perf_counter()
                interval = 1.0 / max(1.0, self._fps)
                if now - self._last_tick >= interval:
                    self._last_tick = now
                    nxt = (self._cur_idx + 1) % len(self._frames_rgb)
                    self._show_frame(nxt)

            imgui.text(self.label)
            if self._frames_rgb:
                imgui.same_line()
                imgui.text_colored(th.text_muted, f"({len(self._frames_rgb)} 帧 @ {self._fps:.1f}fps)")
                if len(self._frames_rgb) > 1:
                    imgui.same_line()
                    with success_button(th):
                        lbl = "暂停###play_vout" if self._playing else "播放###play_vout"
                        if imgui.small_button(lbl):
                            self._playing = not self._playing
                            self._last_tick = time.perf_counter()
                    imgui.same_line()
                    if imgui.small_button("导出 MP4"):
                        dialogs = current_dialogs()
                        if dialogs is not None:
                            dialogs.save_file("导出处理后视频", filters=["MP4 Video", "*.mp4"], callback=self._export_mp4)
                imgui.same_line()
                if imgui.small_button("保存当前帧 PNG"):
                    dialogs = current_dialogs()
                    if dialogs is not None:
                        dialogs.save_file("保存当前帧", filters=["PNG", "*.png"], callback=self._save_current_png)

            self._canvas.render_toolbar(hint_text="滚轮缩放 / 拖动平移")
            self._canvas.render_canvas(width=0.0, height=self.height, allow_left_pan=True)
            self._canvas.render_popout_modal(allow_left_pan=True, hint_text="滚轮缩放 | 左/右键拖动平移")

            if len(self._frames_rgb) > 1:
                if self._scrubber.render():
                    self._playing = False
                    self._show_frame(int(self._scrubber.get_value()))
        finally:
            imgui.pop_id()

    def dispose(self) -> None:
        self._playing = False
        self._canvas.destroy()


class TranscriptOutput(OutputWidget):
    """Word-wrapped dialogue transcript with click-to-play audio for each utterance."""

    def __init__(self, key: str, label: str = "对话纪要（点击任意一段播放对应语音）", *, height: float = 460.0) -> None:
        super().__init__(key, label)
        self.height = height
        self._segments: list[dict[str, Any]] = []
        self._samples: np.ndarray | None = None
        self._sr: int = 16000
        self._playing_idx: int = -1
        self._play_wall_start: float = 0.0
        self._play_dur_s: float = 0.0

    @property
    def is_playing(self) -> bool:
        if self._playing_idx >= 0:
            if (time.perf_counter() - self._play_wall_start) >= self._play_dur_s:
                self._playing_idx = -1
        return self._playing_idx >= 0

    def set_data(self, data: Any) -> None:
        self._stop_play()
        self._segments.clear()
        self._samples = None
        if data is None:
            self.clear()
            return
        if isinstance(data, dict):
            self._segments = list(data.get("segments") or [])
            s = data.get("samples")
            if s is not None:
                self._samples = np.asarray(s, dtype=np.float32).ravel()
            self._sr = int(data.get("sample_rate", 16000) or 16000)
        elif isinstance(data, list):
            self._segments = list(data)
        self._has_data = bool(self._segments)

    def clear(self) -> None:
        super().clear()
        self._stop_play()
        self._segments.clear()
        self._samples = None

    def _stop_play(self) -> None:
        if self._playing_idx >= 0:
            self._playing_idx = -1
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass

    def _play_segment(self, idx: int) -> None:
        if self._samples is None or len(self._samples) == 0 or not (0 <= idx < len(self._segments)):
            return
        if self._playing_idx == idx:
            self._stop_play()
            return
        seg = self._segments[idx]
        rs = float(seg.get("rel_start", seg.get("start", 0.0)))
        re = float(seg.get("rel_end", seg.get("end", rs)))
        i0 = max(0, min(len(self._samples), int(round(rs * self._sr))))
        i1 = max(i0, min(len(self._samples), int(round(re * self._sr))))
        chunk = self._samples[i0:i1]
        if len(chunk) == 0:
            return
        try:
            import sounddevice as sd
            sd.stop()
            sd.play(chunk, self._sr)
            self._playing_idx = idx
            self._play_wall_start = time.perf_counter()
            self._play_dur_s = len(chunk) / float(max(1, self._sr))
        except Exception:
            self._playing_idx = -1

    def _fmt_time(self, sec: float) -> str:
        sec = max(0.0, float(sec))
        m = int(sec // 60)
        s = sec - m * 60
        return f"{m:02d}:{s:05.2f}"

    def _speaker_color(self, speaker: str, th: Any) -> Any:
        palette = [th.accent, th.green, th.amber, th.purple, th.cyan, th.teal]
        # Deterministic color per speaker name
        h = sum(ord(c) for c in speaker)
        return palette[h % len(palette)]

    def render(self) -> None:
        imgui.push_id(f"tr_out_{self.key}")
        try:
            th = current_theme()
            playing = self.is_playing

            imgui.text(self.label)
            if self._segments:
                imgui.same_line()
                imgui.text_colored(th.text_muted, f"({len(self._segments)} 段)")
                imgui.same_line()
                if imgui.small_button("复制全部对话"):
                    lines = []
                    for seg in self._segments:
                        spk = str(seg.get("speaker", ""))
                        s_t = float(seg.get("start", 0.0))
                        e_t = float(seg.get("end", 0.0))
                        txt = str(seg.get("text", ""))
                        prefix = f"[{self._fmt_time(s_t)} - {self._fmt_time(e_t)}] "
                        lines.append(f"{prefix}{spk}: {txt}" if spk else f"{prefix}{txt}")
                    copy_text("\n".join(lines))
                if playing:
                    imgui.same_line()
                    with danger_button(th):
                        if imgui.small_button("停止播放###tr_stop"):
                            self._stop_play()

            if imgui.begin_child("##tr_scroll", imgui.ImVec2(0.0, self.height), imgui.ChildFlags_.borders):
                if not self._segments:
                    imgui.text_colored(th.text_muted, "运行推理后在此显示自动换行的对话内容，点击任意一段即可播放对应语音")
                else:
                    can_play = self._samples is not None and len(self._samples) > 0
                    dl = imgui.get_window_draw_list()
                    avail_w = max(120.0, imgui.get_content_region_avail().x)

                    for idx, seg in enumerate(self._segments):
                        spk = str(seg.get("speaker", f"段落 #{idx + 1}"))
                        s_t = float(seg.get("start", 0.0))
                        e_t = float(seg.get("end", 0.0))
                        dur = max(0.0, e_t - s_t)
                        txt = str(seg.get("text", ""))
                        is_cur = (self._playing_idx == idx)
                        col = self._speaker_color(spk, th)

                        imgui.push_id(idx)
                        row_p0 = imgui.get_cursor_screen_pos()
                        bg_col = with_alpha(col, 0.16) if is_cur else with_alpha(th.surface_alt, 0.72)
                        border_col = col if is_cur else with_alpha(th.border, 0.8)

                        # Use auto-resizing child card so wrapped text measures cleanly and whole card is clickable
                        imgui.push_style_color(imgui.Col_.child_bg, bg_col)
                        imgui.push_style_color(imgui.Col_.border, border_col)
                        cflags = imgui.ChildFlags_.borders | imgui.ChildFlags_.auto_resize_y
                        wflags = imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse
                        if imgui.begin_child(f"##seg_{idx}", imgui.ImVec2(avail_w, 0.0), cflags, wflags):
                            # Header: Speaker + Time + Play indicator
                            play_icon = "[播放中] " if is_cur else ("▶ " if can_play else "")
                            imgui.text_colored(col, f"{play_icon}{spk}")
                            imgui.same_line()
                            imgui.text_colored(th.text_muted, f"[{self._fmt_time(s_t)} - {self._fmt_time(e_t)}] ({dur:.1f}s)")
                            if can_play:
                                imgui.same_line()
                                imgui.text_colored(th.text_muted, "· 点击播放" if not is_cur else "· 点击停止")

                            # Wrapped dialogue text (full width auto-wrap!)
                            imgui.push_text_wrap_pos(0.0)
                            imgui.text_unformatted(txt)
                            imgui.pop_text_wrap_pos()

                            if can_play and imgui.is_window_hovered() and imgui.is_mouse_clicked(imgui.MouseButton_.left):
                                self._play_segment(idx)
                        imgui.end_child()
                        imgui.pop_style_color(2)
                        imgui.spacing()
                        imgui.pop_id()
            imgui.end_child()
        finally:
            imgui.pop_id()

    def dispose(self) -> None:
        self._stop_play()
