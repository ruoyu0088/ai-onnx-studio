"""Ergonomic, keyboard-friendly declarative input widgets for AI ONNX Studio."""

from __future__ import annotations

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
    ColorPickerButton,
    PathPicker,
    accent_button,
    current_dialogs,
    current_theme,
    danger_button,
    success_button,
    tooltip as kit_tooltip,
    u32,
    with_alpha,
)

from .base import InputWidget
from .image_canvas import InteractiveImageCanvas


def _clamp(val: float, lo: float | None, hi: float | None) -> float:
    if lo is not None and val < lo:
        val = lo
    if hi is not None and val > hi:
        val = hi
    return val


def _handle_keyboard_step(
    val: float,
    step: float,
    min_val: float | None,
    max_val: float | None,
    is_int: bool,
) -> tuple[bool, float]:
    """Allow Left/Right or Up/Down arrow keys to nudge focused numeric controls."""
    if not (imgui.is_item_focused() or imgui.is_item_hovered()):
        return False, val
    if imgui.is_item_active():
        # Let text input handle left/right cursor movement while typing
        return False, val
    io = imgui.get_io()
    delta = 0
    if imgui.is_key_pressed(imgui.Key.right_arrow) or imgui.is_key_pressed(imgui.Key.up_arrow):
        delta = 1
    elif imgui.is_key_pressed(imgui.Key.left_arrow) or imgui.is_key_pressed(imgui.Key.down_arrow):
        delta = -1
    if delta == 0:
        return False, val
    mult = 10.0 if io.key_shift else (0.1 if io.key_ctrl and not is_int else 1.0)
    eff_step = max(1.0, round(step * mult)) if is_int else (step * mult)
    nv = _clamp(val + delta * eff_step, min_val, max_val)
    if is_int:
        nv = float(int(round(nv)))
    return nv != val, nv


class SteppedSlider(InputWidget):
    """Ergonomic composite slider: Slider + Direct Numeric Input + [-] / [+] buttons + Arrow-key stepping.

    Designed to eliminate pure mouse-dragging fatigue.
    """

    def __init__(
        self,
        key: str,
        label: str = "",
        *,
        min_val: float = 0.0,
        max_val: float = 1.0,
        default: float = 0.5,
        step: float = 0.05,
        is_int: bool = False,
        fmt: str = "%.2f",
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self.min_val = int(min_val) if is_int else float(min_val)
        self.max_val = int(max_val) if is_int else float(max_val)
        self.step = max(1, int(step)) if is_int else float(step)
        self.is_int = is_int
        self.fmt = "%d" if is_int else fmt
        self._val: float = float(int(round(default)) if is_int else float(default))

    def get_value(self) -> int | float:
        return int(round(self._val)) if self.is_int else float(self._val)

    def set_value(self, value: Any) -> None:
        v = _clamp(float(value), float(self.min_val), float(self.max_val))
        self._val = float(int(round(v))) if self.is_int else v

    def render(self) -> bool:
        changed = False
        imgui.push_id(f"stepped_slider_{self.key}")
        imgui.text(self.label)
        hint = self.tooltip or "支持拖动滑块、右侧直接输入数值、点击 -/+ 或聚焦后按方向键微调（Shift=10x，Ctrl=0.1x）"
        if imgui.is_item_hovered():
            kit_tooltip(hint)

        avail = max(160.0, imgui.get_content_region_avail().x)
        btn_w = imgui.get_frame_height()
        input_w = min(84.0, max(62.0, avail * 0.24))
        sp = imgui.get_style().item_spacing.x
        slider_w = max(60.0, avail - input_w - btn_w * 2 - sp * 3)

        # 1. Slider
        imgui.set_next_item_width(slider_w)
        if self.is_int:
            c, nv = imgui.slider_int("##sl", int(round(self._val)), int(self.min_val), int(self.max_val))
            if c:
                self._val = float(nv)
                changed = True
        else:
            c, nv = imgui.slider_float("##sl", float(self._val), float(self.min_val), float(self.max_val), self.fmt)
            if c:
                self._val = float(nv)
                changed = True
        kc, kv = _handle_keyboard_step(self._val, float(self.step), float(self.min_val), float(self.max_val), self.is_int)
        if kc:
            self._val = kv
            changed = True

        # 2. [-] button
        imgui.same_line()
        io = imgui.get_io()
        mult = 10.0 if io.key_shift else (0.1 if io.key_ctrl and not self.is_int else 1.0)
        eff_step = max(1.0, round(self.step * mult)) if self.is_int else (self.step * mult)
        if imgui.button("-##dec", imgui.ImVec2(btn_w, 0.0)):
            nv = _clamp(self._val - eff_step, float(self.min_val), float(self.max_val))
            self._val = float(int(round(nv))) if self.is_int else nv
            changed = True
        if imgui.is_item_hovered():
            kit_tooltip(f"减少 {eff_step:g} (Shift: 10x)")

        # 3. Direct numeric input
        imgui.same_line()
        imgui.set_next_item_width(input_w)
        if self.is_int:
            c, nv = imgui.input_int("##num", int(round(self._val)), 0, 0)
            if c:
                self._val = float(_clamp(float(nv), float(self.min_val), float(self.max_val)))
                changed = True
        else:
            c, nv = imgui.input_float("##num", float(self._val), 0.0, 0.0, self.fmt)
            if c:
                self._val = float(_clamp(float(nv), float(self.min_val), float(self.max_val)))
                changed = True
        kc, kv = _handle_keyboard_step(self._val, float(self.step), float(self.min_val), float(self.max_val), self.is_int)
        if kc:
            self._val = kv
            changed = True

        # 4. [+] button
        imgui.same_line()
        if imgui.button("+##inc", imgui.ImVec2(btn_w, 0.0)):
            nv = _clamp(self._val + eff_step, float(self.min_val), float(self.max_val))
            self._val = float(int(round(nv))) if self.is_int else nv
            changed = True
        if imgui.is_item_hovered():
            kit_tooltip(f"增加 {eff_step:g} (Shift: 10x)")

        imgui.pop_id()
        return changed


class NumberInput(InputWidget):
    """Direct numeric input with [-] / [+] step buttons and keyboard arrow support."""

    def __init__(
        self,
        key: str,
        label: str = "",
        *,
        default: float = 0.0,
        min_val: float | None = None,
        max_val: float | None = None,
        step: float = 1.0,
        is_int: bool = False,
        fmt: str = "%.3f",
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self.min_val = min_val
        self.max_val = max_val
        self.step = max(1, int(step)) if is_int else float(step)
        self.is_int = is_int
        self.fmt = "%d" if is_int else fmt
        self._val = float(int(round(default)) if is_int else float(default))

    def get_value(self) -> int | float:
        return int(round(self._val)) if self.is_int else float(self._val)

    def set_value(self, value: Any) -> None:
        v = _clamp(float(value), self.min_val, self.max_val)
        self._val = float(int(round(v))) if self.is_int else v

    def render(self) -> bool:
        changed = False
        imgui.push_id(f"num_in_{self.key}")
        imgui.text(self.label)
        if self.tooltip and imgui.is_item_hovered():
            kit_tooltip(self.tooltip)
        avail = max(120.0, imgui.get_content_region_avail().x)
        imgui.set_next_item_width(avail)
        if self.is_int:
            c, nv = imgui.input_int("##v", int(round(self._val)), int(self.step), int(self.step * 10))
            if c:
                self._val = float(_clamp(float(nv), self.min_val, self.max_val))
                changed = True
        else:
            c, nv = imgui.input_float("##v", float(self._val), float(self.step), float(self.step * 10), self.fmt)
            if c:
                self._val = float(_clamp(float(nv), self.min_val, self.max_val))
                changed = True
        kc, kv = _handle_keyboard_step(self._val, float(self.step), self.min_val, self.max_val, self.is_int)
        if kc:
            self._val = kv
            changed = True
        imgui.pop_id()
        return changed


class Checkbox(InputWidget):
    def __init__(self, key: str, label: str = "", *, default: bool = False, tooltip: str = "") -> None:
        super().__init__(key, label, tooltip)
        self._val = bool(default)

    def get_value(self) -> bool:
        return self._val

    def set_value(self, value: Any) -> None:
        self._val = bool(value)

    def render(self) -> bool:
        c, nv = imgui.checkbox(f"{self.label}##chk_{self.key}", self._val)
        if self.tooltip and imgui.is_item_hovered():
            kit_tooltip(self.tooltip)
        if c:
            self._val = nv
        return c


class Select(InputWidget):
    def __init__(
        self,
        key: str,
        label: str = "",
        *,
        options: list[str] | None = None,
        default: int | str = 0,
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self.options = list(options or ["默认"])
        if isinstance(default, str) and default in self.options:
            self._idx = self.options.index(default)
        else:
            self._idx = max(0, min(len(self.options) - 1, int(default) if isinstance(default, int) else 0))

    def get_value(self) -> str:
        return self.options[self._idx] if self.options else ""

    def set_value(self, value: Any) -> None:
        if isinstance(value, str) and value in self.options:
            self._idx = self.options.index(value)
        elif isinstance(value, int) and 0 <= value < len(self.options):
            self._idx = value

    def render(self) -> bool:
        changed = False
        imgui.push_id(f"sel_{self.key}")
        imgui.text(self.label)
        if self.tooltip and imgui.is_item_hovered():
            kit_tooltip(self.tooltip)
        imgui.set_next_item_width(-1.0)
        preview = self.options[self._idx] if self.options else ""
        if imgui.begin_combo("##cmb", preview):
            for i, opt in enumerate(self.options):
                is_sel = i == self._idx
                if imgui.selectable(opt, is_sel)[0]:
                    self._idx = i
                    changed = True
                if is_sel:
                    imgui.set_item_default_focus()
            imgui.end_combo()
        imgui.pop_id()
        return changed


class TextInput(InputWidget):
    def __init__(
        self,
        key: str,
        label: str = "",
        *,
        default: str = "",
        hint: str = "",
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self._val = str(default)
        self.hint = hint

    def get_value(self) -> str:
        return self._val

    def set_value(self, value: Any) -> None:
        self._val = str(value)

    def render(self) -> bool:
        imgui.push_id(f"txt_{self.key}")
        imgui.text(self.label)
        if self.tooltip and imgui.is_item_hovered():
            kit_tooltip(self.tooltip)
        imgui.set_next_item_width(-1.0)
        c, nv = imgui.input_text_with_hint("##in", self.hint, self._val)
        if c:
            self._val = nv
        imgui.pop_id()
        return c


class MultilineTextInput(InputWidget):
    def __init__(
        self,
        key: str,
        label: str = "",
        *,
        default: str = "",
        hint: str = "",
        height: float = 110.0,
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self._val = str(default)
        self.hint = hint
        self.height = height

    def get_value(self) -> str:
        return self._val

    def set_value(self, value: Any) -> None:
        self._val = str(value)

    def render(self) -> bool:
        imgui.push_id(f"mtxt_{self.key}")
        imgui.text(self.label)
        if self.tooltip and imgui.is_item_hovered():
            kit_tooltip(self.tooltip)
        c, nv = imgui.input_text_multiline("##in", self._val, imgui.ImVec2(-1.0, self.height))
        if c:
            self._val = nv
        imgui.pop_id()
        return c


class FileInput(InputWidget):
    def __init__(
        self,
        key: str,
        label: str = "",
        *,
        default: str = "",
        mode: str = "file",
        filters: list[str] | None = None,
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self._picker = PathPicker(
            f"##file_{key}",
            value=default,
            mode=mode,  # type: ignore[arg-type]
            label=label or key,
            filters=filters,
            show_open_btn=True,
        )

    def get_value(self) -> str:
        return self._picker.value

    def set_value(self, value: Any) -> None:
        self._picker.value = str(value or "")

    def render(self) -> bool:
        return self._picker.render()


class ColorInput(InputWidget):
    def __init__(self, key: str, label: str = "", *, default: str = "#3B82F6", tooltip: str = "") -> None:
        super().__init__(key, label, tooltip)
        self._picker = ColorPickerButton(f"##col_{key}", color=default, label=label or key, show_hex=True)

    def get_value(self) -> str:
        return self._picker.hex

    def set_value(self, value: Any) -> None:
        if isinstance(value, str) and value.startswith("#"):
            self._picker = ColorPickerButton(f"##col_{self.key}", color=value, label=self.label, show_hex=True)

    def render(self) -> bool:
        prev = self._picker.hex
        self._picker.render()
        return self._picker.hex != prev


def _load_image_rgb(path: str) -> np.ndarray | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        from PIL import Image
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return np.array(rgb, dtype=np.uint8)
    except Exception:
        data = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _grab_clipboard_rgb() -> np.ndarray | None:
    try:
        from PIL import Image, ImageGrab
        grabbed = ImageGrab.grabclipboard()
        if isinstance(grabbed, Image.Image):
            return np.array(grabbed.convert("RGB"), dtype=np.uint8)
        if isinstance(grabbed, list):
            for p in grabbed:
                if isinstance(p, str) and os.path.isfile(p):
                    img = _load_image_rgb(p)
                    if img is not None:
                        return img
    except Exception:
        pass
    return None


def _rgb_to_rgba(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = 255
    return rgba


class ImageInput(InputWidget):
    """Image input supporting file picker, clipboard paste (Ctrl+V), and camera snapshot."""

    def __init__(
        self,
        key: str,
        label: str = "输入图片",
        *,
        allow_camera: bool = True,
        preview_height: float = 380.0,
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self.allow_camera = allow_camera
        self.preview_height = preview_height
        self._rgb: np.ndarray | None = None
        self._source_desc: str = ""
        self._canvas = InteractiveImageCanvas(
            f"##img_in_{key}",
            title=f"大图查看 - {self.label}",
            placeholder="未选择图片（支持选择文件 / 粘贴剪贴板 / 摄像头抓拍）",
        )

    def get_value(self) -> np.ndarray | None:
        return self._rgb

    def set_value(self, value: Any) -> None:
        if value is None:
            self._rgb = None
            self._source_desc = ""
            self._canvas.clear()
        elif isinstance(value, str):
            rgb = _load_image_rgb(value)
            if rgb is not None:
                self._set_rgb(rgb, os.path.basename(value))
        elif isinstance(value, np.ndarray) and value.ndim == 3:
            rgb = value[:, :, :3].astype(np.uint8)
            self._set_rgb(rgb, f"{rgb.shape[1]}x{rgb.shape[0]}")

    def _set_rgb(self, rgb: np.ndarray, desc: str) -> None:
        self._rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._source_desc = f"{desc} ({self._rgb.shape[1]}×{self._rgb.shape[0]})"
        self._canvas.set_array(_rgb_to_rgba(self._rgb))
        self._canvas.reset_view()

    def paste_from_clipboard(self) -> bool:
        rgb = _grab_clipboard_rgb()
        if rgb is not None:
            self._set_rgb(rgb, "剪贴板")
            return True
        return False

    def _capture_camera(self) -> bool:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return False
        try:
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self._set_rgb(rgb, "摄像头抓拍")
                return True
        finally:
            cap.release()
        return False

    def render(self) -> bool:
        changed = False
        imgui.push_id(f"img_in_{self.key}")
        try:
            imgui.text(self.label)
            if self._source_desc:
                imgui.same_line()
                imgui.text_colored(current_theme().text_muted, self._source_desc)

            if imgui.button("选择图片"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.open_file(
                        "选择图片",
                        filters=["Images", "*.png *.jpg *.jpeg *.bmp *.webp", "All Files", "*"],
                        callback=lambda p: self.set_value(p) if p else None,
                    )
            imgui.same_line()
            if imgui.button("粘贴剪贴板"):
                if self.paste_from_clipboard():
                    changed = True
            if self.allow_camera:
                imgui.same_line()
                if imgui.button("摄像头抓拍"):
                    if self._capture_camera():
                        changed = True
            if self._rgb is not None:
                imgui.same_line()
                if imgui.button("清空"):
                    self.set_value(None)
                    changed = True

            self._canvas.render_toolbar(hint_text="滚轮缩放 / 拖动平移")
            self._canvas.render_canvas(width=0.0, height=self.preview_height, allow_left_pan=True)
            self._canvas.render_popout_modal(allow_left_pan=True, hint_text="滚轮缩放 | 左/右键拖动平移")
        finally:
            imgui.pop_id()
        return changed

    def dispose(self) -> None:
        self._canvas.destroy()


class ImageBoxInput(InputWidget):
    """Image + bounding box selector with zoom/pan, top-layer box drawing, popout modal, and keyboard stepping."""

    def __init__(self, key: str, label: str = "输入图片与目标框", *, preview_height: float = 380.0) -> None:
        super().__init__(key, label)
        self._img_in = ImageInput(f"{key}_img", label=label, preview_height=1.0)
        self.preview_height = preview_height
        # Normalized box [nx, ny, nw, nh]
        self._nx = SteppedSlider(f"{key}_nx", "框 X (归一化)", min_val=0.0, max_val=0.95, default=0.30, step=0.02)
        self._ny = SteppedSlider(f"{key}_ny", "框 Y (归一化)", min_val=0.0, max_val=0.95, default=0.25, step=0.02)
        self._nw = SteppedSlider(f"{key}_nw", "框 宽 W", min_val=0.04, max_val=1.0, default=0.40, step=0.02)
        self._nh = SteppedSlider(f"{key}_nh", "框 高 H", min_val=0.04, max_val=1.0, default=0.45, step=0.02)
        self._canvas = InteractiveImageCanvas(
            f"##box_prev_{key}",
            title=f"大图精确框选 - {self.label}",
            placeholder="请先选择图片（左键画框 / 右键平移 / 大图弹窗）",
        )
        self._dragging = False
        self._drag_start = (0.0, 0.0)
        self._box_changed_frame = False

    def get_value(self) -> dict[str, Any]:
        rgb = self._img_in.get_value()
        nx = float(self._nx.get_value())
        ny = float(self._ny.get_value())
        nw = min(1.0 - nx, float(self._nw.get_value()))
        nh = min(1.0 - ny, float(self._nh.get_value()))
        if rgb is not None:
            h, w = rgb.shape[:2]
            box = (int(round(nx * w)), int(round(ny * h)), max(4, int(round(nw * w))), max(4, int(round(nh * h))))
        else:
            box = (0, 0, 0, 0)
        return {"image": rgb, "box": box, "norm_box": (nx, ny, nw, nh)}

    def set_value(self, value: Any) -> None:
        if isinstance(value, dict):
            if "image" in value:
                self._img_in.set_value(value["image"])
                self._sync_preview()
            if "norm_box" in value:
                nx, ny, nw, nh = value["norm_box"]
                self._nx.set_value(nx)
                self._ny.set_value(ny)
                self._nw.set_value(nw)
                self._nh.set_value(nh)
        elif isinstance(value, (str, np.ndarray)):
            self._img_in.set_value(value)
            self._sync_preview()

    def _sync_preview(self) -> None:
        rgb = self._img_in.get_value()
        if rgb is None:
            self._canvas.clear()
        else:
            self._canvas.set_array(_rgb_to_rgba(rgb))
            self._canvas.reset_view()

    def _draw_box_overlay(self, dl: Any, ox: float, oy: float, dw: float, dh: float, hovered: bool) -> None:
        rgb = self._img_in.get_value()
        if rgb is None:
            return
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
            mp = imgui.get_mouse_pos()
            self._dragging = True
            self._drag_start = (
                float(np.clip((mp.x - ox) / max(1.0, dw), 0.0, 1.0)),
                float(np.clip((mp.y - oy) / max(1.0, dh), 0.0, 1.0)),
            )
        if self._dragging:
            if imgui.is_mouse_down(imgui.MouseButton_.left):
                mp = imgui.get_mouse_pos()
                ex = float(np.clip((mp.x - ox) / max(1.0, dw), 0.0, 1.0))
                ey = float(np.clip((mp.y - oy) / max(1.0, dh), 0.0, 1.0))
                x0, y0 = min(self._drag_start[0], ex), min(self._drag_start[1], ey)
                w0, h0 = max(0.02, abs(ex - self._drag_start[0])), max(0.02, abs(ey - self._drag_start[1]))
                self._nx.set_value(x0)
                self._ny.set_value(y0)
                self._nw.set_value(w0)
                self._nh.set_value(h0)
                self._box_changed_frame = True
            else:
                self._dragging = False

        nx, ny = float(self._nx.get_value()), float(self._ny.get_value())
        nw, nh = float(self._nw.get_value()), float(self._nh.get_value())
        x1 = ox + nx * dw
        y1 = oy + ny * dh
        x2 = ox + min(1.0, nx + nw) * dw
        y2 = oy + min(1.0, ny + nh) * dh
        p0 = imgui.ImVec2(x1, y1)
        p1 = imgui.ImVec2(x2, y2)

        th = current_theme()
        # Semi-transparent fill + high-contrast double border + corner handles ON TOP of image
        dl.add_rect_filled(p0, p1, u32(with_alpha(th.accent, 0.20)), 2.0)
        dl.add_rect(imgui.ImVec2(x1 - 1, y1 - 1), imgui.ImVec2(x2 + 1, y2 + 1), u32(imgui.ImVec4(0.0, 0.0, 0.0, 0.75)), 2.0, 3.0)
        dl.add_rect(p0, p1, u32(th.amber), 2.0, 2.2)
        for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            dl.add_circle_filled(imgui.ImVec2(cx, cy), 4.0, u32(th.amber))

        ih, iw = rgb.shape[:2]
        px_w = max(1, int(round(nw * iw)))
        px_h = max(1, int(round(nh * ih)))
        tag = f"({int(round(nx * iw))}, {int(round(ny * ih))}) {px_w}x{px_h}"
        tsz = imgui.calc_text_size(tag)
        ty = max(oy, y1 - tsz.y - 6.0)
        dl.add_rect_filled(
            imgui.ImVec2(x1, ty),
            imgui.ImVec2(x1 + tsz.x + 8.0, ty + tsz.y + 4.0),
            u32(imgui.ImVec4(0.0, 0.0, 0.0, 0.78)),
            3.0,
        )
        dl.add_text(imgui.ImVec2(x1 + 4.0, ty + 2.0), u32(th.amber), tag)

    def _render_box_footer_compact(self) -> None:
        avail_w = imgui.get_content_region_avail().x
        col_w = max(140.0, (avail_w - 18.0) * 0.25)
        for idx, sl in enumerate((self._nx, self._ny, self._nw, self._nh)):
            if idx > 0:
                imgui.same_line()
            imgui.begin_group()
            imgui.push_item_width(col_w)
            imgui.begin_child(f"##bf_{idx}_{self.key}", imgui.ImVec2(col_w, 54.0), imgui.ChildFlags_.none)
            if sl.render():
                self._box_changed_frame = True
            imgui.end_child()
            imgui.pop_item_width()
            imgui.end_group()

    def render(self) -> bool:
        self._box_changed_frame = False
        changed = False
        imgui.push_id(f"img_box_{self.key}")
        try:
            imgui.text(self.label)
            if imgui.button("选择图片"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.open_file(
                        "选择图片",
                        filters=["Images", "*.png *.jpg *.jpeg *.bmp *.webp", "All Files", "*"],
                        callback=lambda p: self.set_value(p) if p else None,
                    )
            imgui.same_line()
            if imgui.button("粘贴剪贴板"):
                if self._img_in.paste_from_clipboard():
                    self._sync_preview()
                    changed = True

            self._canvas.render_toolbar(hint_text="左键画框 / 右键平移 / 滚轮缩放")
            self._canvas.render_canvas(
                width=0.0,
                height=self.preview_height,
                allow_left_pan=False,
                on_overlay=self._draw_box_overlay,
            )
            self._canvas.render_popout_modal(
                allow_left_pan=False,
                hint_text="左键拖动画框 | 右键/中键拖动平移 | 滚轮缩放",
                on_overlay=self._draw_box_overlay,
                footer_fn=self._render_box_footer_compact,
            )

            # Keyboard-friendly fine-tuning controls
            if imgui.tree_node("精确坐标微调（键盘步进）"):
                changed |= self._nx.render()
                changed |= self._ny.render()
                changed |= self._nw.render()
                changed |= self._nh.render()
                imgui.tree_pop()
        finally:
            imgui.pop_id()
        return changed or self._box_changed_frame

    def dispose(self) -> None:
        self._img_in.dispose()
        self._canvas.destroy()


class ImagePointInput(InputWidget):
    """Image + interactive foreground(left-click) / background(Shift+left-click) prompt points with zoom/pan & popout."""

    def __init__(self, key: str, label: str = "输入图片与提示点", *, preview_height: float = 380.0) -> None:
        super().__init__(key, label)
        self._img_in = ImageInput(f"{key}_img", label=label, preview_height=1.0)
        self._canvas = InteractiveImageCanvas(
            f"##pt_prev_{key}",
            title=f"大图精确标点 - {self.label}",
            placeholder="选图后：左键前景点(绿)，Shift+左键背景点(红)，右键拖动平移",
        )
        self.preview_height = preview_height
        self._points: list[tuple[float, float, int]] = []  # normalized (nx, ny, label)
        self._pt_changed_frame = False

    def get_value(self) -> dict[str, Any]:
        rgb = self._img_in.get_value()
        pts_px: list[tuple[int, int, int]] = []
        if rgb is not None:
            h, w = rgb.shape[:2]
            pts_px = [(int(round(nx * w)), int(round(ny * h)), lbl) for nx, ny, lbl in self._points]
        return {"image": rgb, "points": pts_px}

    def set_value(self, value: Any) -> None:
        if isinstance(value, (str, np.ndarray)):
            self._img_in.set_value(value)
            rgb = self._img_in.get_value()
            if rgb is not None:
                self._canvas.set_array(_rgb_to_rgba(rgb))
                self._canvas.reset_view()
            else:
                self._canvas.clear()

    def _draw_points_overlay(self, dl: Any, ox: float, oy: float, dw: float, dh: float, hovered: bool) -> None:
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
            mp = imgui.get_mouse_pos()
            nx = (mp.x - ox) / max(1.0, dw)
            ny = (mp.y - oy) / max(1.0, dh)
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                lbl = 0 if imgui.get_io().key_shift else 1
                self._points.append((float(nx), float(ny), lbl))
                self._pt_changed_frame = True
        th = current_theme()
        for nx, ny, lbl in self._points:
            cx, cy = ox + nx * dw, oy + ny * dh
            col = u32(th.green if lbl == 1 else th.red)
            dl.add_circle_filled(imgui.ImVec2(cx, cy), 5.5, col)
            dl.add_circle(imgui.ImVec2(cx, cy), 6.5, u32(th.text_on_accent), 12, 1.5)

    def render(self) -> bool:
        self._pt_changed_frame = False
        changed = False
        imgui.push_id(f"img_pt_{self.key}")
        try:
            imgui.text(self.label)
            if imgui.button("选择图片"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.open_file(
                        "选择图片",
                        filters=["Images", "*.png *.jpg *.jpeg *.bmp *.webp", "All Files", "*"],
                        callback=lambda p: self.set_value(p) if p else None,
                    )
            imgui.same_line()
            if imgui.button("撤销点") and self._points:
                self._points.pop()
                changed = True
            imgui.same_line()
            if imgui.button("清空点") and self._points:
                self._points.clear()
                changed = True

            self._canvas.render_toolbar(hint_text="左键前景(绿) / Shift+左键背景(红) / 右键平移")
            self._canvas.render_canvas(
                width=0.0,
                height=self.preview_height,
                allow_left_pan=False,
                on_overlay=self._draw_points_overlay,
            )
            self._canvas.render_popout_modal(
                allow_left_pan=False,
                hint_text="左键前景点(绿) | Shift+左键背景点(红) | 右键拖动平移 | 滚轮缩放",
                on_overlay=self._draw_points_overlay,
            )
        finally:
            imgui.pop_id()
        return changed or self._pt_changed_frame

    def dispose(self) -> None:
        self._img_in.dispose()
        self._canvas.destroy()


class VideoFrameInput(InputWidget):
    """Video or image loader with frame picker, optional video segment range [start, end], and optional target box."""

    def __init__(
        self,
        key: str,
        label: str = "视频 / 图像输入",
        *,
        preview_height: float = 380.0,
        enable_range: bool = True,
        enable_box: bool = False,
        allow_image: bool = True,
    ) -> None:
        super().__init__(key, label)
        self.preview_height = preview_height
        self.enable_range = enable_range
        self.enable_box = enable_box
        self.allow_image = allow_image
        self._path = ""
        self._is_video = False
        self._total_frames = 0
        self._fps = 30.0
        self._frame_rgb: np.ndarray | None = None
        self._frame_slider = SteppedSlider(f"{key}_f", "当前预览帧 (方向键逐帧步进)", min_val=0, max_val=100, default=0, step=1, is_int=True)
        self._start_slider = SteppedSlider(f"{key}_s", "处理片段起始帧", min_val=0, max_val=100, default=0, step=1, is_int=True)
        self._end_slider = SteppedSlider(f"{key}_e", "处理片段结束帧", min_val=0, max_val=100, default=100, step=1, is_int=True)
        self._nx = SteppedSlider(f"{key}_nx", "框 X (归一化)", min_val=0.0, max_val=0.95, default=0.30, step=0.02)
        self._ny = SteppedSlider(f"{key}_ny", "框 Y (归一化)", min_val=0.0, max_val=0.95, default=0.25, step=0.02)
        self._nw = SteppedSlider(f"{key}_nw", "框 宽 W", min_val=0.04, max_val=1.0, default=0.40, step=0.02)
        self._nh = SteppedSlider(f"{key}_nh", "框 高 H", min_val=0.04, max_val=1.0, default=0.45, step=0.02)
        self._dragging = False
        self._drag_start = (0.0, 0.0)
        self._box_changed_frame = False
        self._canvas = InteractiveImageCanvas(
            f"##vid_prev_{key}",
            title=f"大图精确操作 - {self.label}",
            placeholder="请选择视频文件" + ("或静态图片" if allow_image else ""),
        )

    def _open_video(self, path: str) -> None:
        if not path or not os.path.isfile(path):
            return
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return
        self._path = path
        self._is_video = True
        self._total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self._fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.release()
        last_idx = max(0, self._total_frames - 1)
        self._frame_slider.max_val = last_idx
        self._start_slider.max_val = last_idx
        self._end_slider.max_val = last_idx
        self._frame_slider.set_value(0)
        self._start_slider.set_value(0)
        # Default segment: up to first 5 seconds so first run is snappy
        default_end = min(last_idx, max(1, int(round(self._fps * 5.0))))
        self._end_slider.set_value(default_end)
        self._read_frame(0)
        self._canvas.reset_view()

    def _open_image(self, path: str) -> None:
        rgb = _load_image_rgb(path)
        if rgb is None:
            return
        self._path = path
        self._is_video = False
        self._total_frames = 1
        self._fps = 30.0
        self._frame_rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._canvas.set_array(_rgb_to_rgba(self._frame_rgb))
        self._canvas.reset_view()

    def _paste_image(self) -> bool:
        rgb = _grab_clipboard_rgb()
        if rgb is None:
            return False
        self._path = ""
        self._is_video = False
        self._total_frames = 1
        self._fps = 30.0
        self._frame_rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._canvas.set_array(_rgb_to_rgba(self._frame_rgb))
        self._canvas.reset_view()
        return True

    def _read_frame(self, idx: int) -> None:
        if not self._path or not self._is_video:
            return
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            return
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                self._frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self._canvas.set_array(_rgb_to_rgba(self._frame_rgb))
        finally:
            cap.release()

    def get_value(self) -> dict[str, Any]:
        s_idx = int(self._start_slider.get_value()) if self._is_video else 0
        e_idx = int(self._end_slider.get_value()) if self._is_video else 0
        if e_idx < s_idx:
            s_idx, e_idx = e_idx, s_idx
        nx = float(self._nx.get_value())
        ny = float(self._ny.get_value())
        nw = min(1.0 - nx, float(self._nw.get_value()))
        nh = min(1.0 - ny, float(self._nh.get_value()))
        if self._frame_rgb is not None:
            h, w = self._frame_rgb.shape[:2]
            box = (int(round(nx * w)), int(round(ny * h)), max(4, int(round(nw * w))), max(4, int(round(nh * h))))
        else:
            box = (0, 0, 0, 0)
        return {
            "frame": self._frame_rgb,
            "is_video": self._is_video,
            "frame_idx": int(self._frame_slider.get_value()) if self._is_video else 0,
            "start_frame": s_idx,
            "end_frame": e_idx,
            "fps": self._fps,
            "path": self._path,
            "total_frames": self._total_frames,
            "box": box,
            "norm_box": (nx, ny, nw, nh),
        }

    def set_value(self, value: Any) -> None:
        if isinstance(value, str):
            low = value.lower()
            if low.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                self._open_image(value)
            else:
                self._open_video(value)
        elif isinstance(value, np.ndarray) and value.ndim == 3:
            self._path = ""
            self._is_video = False
            self._total_frames = 1
            self._frame_rgb = np.ascontiguousarray(value[:, :, :3], dtype=np.uint8)
            self._canvas.set_array(_rgb_to_rgba(self._frame_rgb))
            self._canvas.reset_view()

    def _draw_box_overlay(self, dl: Any, ox: float, oy: float, dw: float, dh: float, hovered: bool) -> None:
        if self._frame_rgb is None or not self.enable_box:
            return
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
            mp = imgui.get_mouse_pos()
            self._dragging = True
            self._drag_start = (
                float(np.clip((mp.x - ox) / max(1.0, dw), 0.0, 1.0)),
                float(np.clip((mp.y - oy) / max(1.0, dh), 0.0, 1.0)),
            )
        if self._dragging:
            if imgui.is_mouse_down(imgui.MouseButton_.left):
                mp = imgui.get_mouse_pos()
                ex = float(np.clip((mp.x - ox) / max(1.0, dw), 0.0, 1.0))
                ey = float(np.clip((mp.y - oy) / max(1.0, dh), 0.0, 1.0))
                x0, y0 = min(self._drag_start[0], ex), min(self._drag_start[1], ey)
                w0, h0 = max(0.02, abs(ex - self._drag_start[0])), max(0.02, abs(ey - self._drag_start[1]))
                self._nx.set_value(x0)
                self._ny.set_value(y0)
                self._nw.set_value(w0)
                self._nh.set_value(h0)
                self._box_changed_frame = True
            else:
                self._dragging = False

        nx, ny = float(self._nx.get_value()), float(self._ny.get_value())
        nw, nh = float(self._nw.get_value()), float(self._nh.get_value())
        x1, y1 = ox + nx * dw, oy + ny * dh
        x2, y2 = ox + min(1.0, nx + nw) * dw, oy + min(1.0, ny + nh) * dh
        p0, p1 = imgui.ImVec2(x1, y1), imgui.ImVec2(x2, y2)
        th = current_theme()
        dl.add_rect_filled(p0, p1, u32(with_alpha(th.accent, 0.20)), 2.0)
        dl.add_rect(imgui.ImVec2(x1 - 1, y1 - 1), imgui.ImVec2(x2 + 1, y2 + 1), u32(imgui.ImVec4(0.0, 0.0, 0.0, 0.75)), 2.0, 3.0)
        dl.add_rect(p0, p1, u32(th.amber), 2.0, 2.2)
        for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            dl.add_circle_filled(imgui.ImVec2(cx, cy), 4.0, u32(th.amber))

        ih, iw = self._frame_rgb.shape[:2]
        tag = f"({int(round(nx * iw))}, {int(round(ny * ih))}) {max(1, int(round(nw * iw)))}x{max(1, int(round(nh * ih)))}"
        tsz = imgui.calc_text_size(tag)
        ty = max(oy, y1 - tsz.y - 6.0)
        dl.add_rect_filled(imgui.ImVec2(x1, ty), imgui.ImVec2(x1 + tsz.x + 8.0, ty + tsz.y + 4.0), u32(imgui.ImVec4(0.0, 0.0, 0.0, 0.78)), 3.0)
        dl.add_text(imgui.ImVec2(x1 + 4.0, ty + 2.0), u32(th.amber), tag)

    def _render_popout_footer(self) -> None:
        if self._is_video and self._total_frames > 1:
            if self._frame_slider.render():
                self._read_frame(int(self._frame_slider.get_value()))
        if self.enable_box:
            avail_w = imgui.get_content_region_avail().x
            col_w = max(140.0, (avail_w - 18.0) * 0.25)
            for idx, sl in enumerate((self._nx, self._ny, self._nw, self._nh)):
                if idx > 0:
                    imgui.same_line()
                imgui.begin_group()
                imgui.begin_child(f"##vbf_{idx}_{self.key}", imgui.ImVec2(col_w, 54.0), imgui.ChildFlags_.none)
                if sl.render():
                    self._box_changed_frame = True
                imgui.end_child()
                imgui.end_group()

    def render(self) -> bool:
        self._box_changed_frame = False
        changed = False
        th = current_theme()
        imgui.push_id(f"vid_in_{self.key}")
        try:
            imgui.text(self.label)
            if self._path:
                imgui.same_line()
                if self._is_video:
                    dur = self._total_frames / max(1.0, self._fps)
                    imgui.text_colored(th.text_muted, f"{os.path.basename(self._path)} ({self._total_frames} 帧, {self._fps:.1f}fps, {dur:.1f}s)")
                elif self._frame_rgb is not None:
                    imgui.text_colored(th.text_muted, f"{os.path.basename(self._path)} ({self._frame_rgb.shape[1]}×{self._frame_rgb.shape[0]})")

            with accent_button(th):
                if imgui.button("选择视频文件"):
                    dialogs = current_dialogs()
                    if dialogs is not None:
                        dialogs.open_file(
                            "选择视频文件",
                            filters=["Videos", "*.mp4 *.avi *.mov *.mkv *.webm", "All Files", "*"],
                            callback=lambda p: self._open_video(p) if p else None,
                        )
            if self.allow_image:
                imgui.same_line()
                if imgui.button("选择图片"):
                    dialogs = current_dialogs()
                    if dialogs is not None:
                        dialogs.open_file(
                            "选择图片",
                            filters=["Images", "*.png *.jpg *.jpeg *.bmp *.webp", "All Files", "*"],
                            callback=lambda p: self._open_image(p) if p else None,
                        )
                imgui.same_line()
                if imgui.button("粘贴剪贴板"):
                    if self._paste_image():
                        changed = True

            hint = "左键画框 / 右键平移 / 滚轮缩放" if self.enable_box else "滚轮缩放 / 拖动平移"
            self._canvas.render_toolbar(hint_text=hint)
            self._canvas.render_canvas(
                width=0.0,
                height=self.preview_height,
                allow_left_pan=not self.enable_box,
                on_overlay=self._draw_box_overlay if self.enable_box else None,
            )
            self._canvas.render_popout_modal(
                allow_left_pan=not self.enable_box,
                hint_text="左键画框 | 右键平移 | 滚轮缩放" if self.enable_box else "滚轮缩放 | 左/右键拖动平移",
                on_overlay=self._draw_box_overlay if self.enable_box else None,
                footer_fn=self._render_popout_footer if (self.enable_box or (self._is_video and self._total_frames > 1)) else None,
            )

            if self._is_video and self._total_frames > 1:
                if self._frame_slider.render():
                    self._read_frame(int(self._frame_slider.get_value()))
                    changed = True
                if self.enable_range:
                    cur_f = int(self._frame_slider.get_value())
                    if imgui.small_button("设为片段起点"):
                        self._start_slider.set_value(cur_f)
                        if int(self._end_slider.get_value()) < cur_f:
                            self._end_slider.set_value(cur_f)
                        changed = True
                    imgui.same_line()
                    if imgui.small_button("设为片段终点"):
                        self._end_slider.set_value(cur_f)
                        if int(self._start_slider.get_value()) > cur_f:
                            self._start_slider.set_value(cur_f)
                        changed = True
                    imgui.same_line()
                    s_f = int(self._start_slider.get_value())
                    e_f = int(self._end_slider.get_value())
                    span_f = abs(e_f - s_f) + 1
                    span_s = span_f / max(1.0, self._fps)
                    imgui.text_colored(th.accent, f"处理范围: 帧 {min(s_f, e_f)} ~ {max(s_f, e_f)} ({span_f} 帧 / {span_s:.2f}s)")

                    if self._start_slider.render():
                        self._read_frame(int(self._start_slider.get_value()))
                        self._frame_slider.set_value(int(self._start_slider.get_value()))
                        changed = True
                    if self._end_slider.render():
                        changed = True

            if self.enable_box and self._frame_rgb is not None:
                if imgui.tree_node("精确目标框坐标微调（键盘步进）"):
                    changed |= self._nx.render()
                    changed |= self._ny.render()
                    changed |= self._nw.render()
                    changed |= self._nh.render()
                    imgui.tree_pop()
        finally:
            imgui.pop_id()
        return changed or self._box_changed_frame

    def dispose(self) -> None:
        self._canvas.destroy()


class AudioInput(InputWidget):
    """Audio input supporting WAV/PCM file selection AND one-click microphone recording."""

    def __init__(self, key: str, label: str = "音频输入", *, sample_rate: int = 16000) -> None:
        super().__init__(key, label)
        self.sample_rate = sample_rate
        self._samples: np.ndarray | None = None
        self._path: str = ""
        self._recording = False
        self._rec_chunks: list[np.ndarray] = []
        self._rec_start = 0.0
        self._stream: Any = None
        self._lock = threading.Lock()
        self._status = ""

    def get_value(self) -> dict[str, Any]:
        return {"samples": self._samples, "sample_rate": self.sample_rate, "path": self._path}

    def set_value(self, value: Any) -> None:
        if isinstance(value, str):
            self._load_audio_file(value)
        elif isinstance(value, np.ndarray):
            self._samples = value.astype(np.float32).ravel()
            self._status = f"内存音频 ({len(self._samples) / self.sample_rate:.2f}s)"

    def _load_audio_file(self, path: str) -> None:
        if not path or not os.path.isfile(path):
            return
        low = path.lower()
        try:
            if low.endswith(".pcm"):
                raw = np.fromfile(path, dtype=np.int16)
                self._samples = raw.astype(np.float32) / 32768.0
                self._path = path
            elif low.endswith(".wav"):
                with wave.open(path, "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    raw = wf.readframes(wf.getnframes())
                if sw == 2:
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                elif sw == 4:
                    arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
                else:
                    arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                if sr != self.sample_rate and len(arr) > 0:
                    new_len = int(round(len(arr) * self.sample_rate / sr))
                    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
                    arr = np.interp(x_new, x_old, arr).astype(np.float32)
                self._samples = arr
                self._path = path
            else:
                cmd = [
                    "ffmpeg", "-v", "error", "-i", path,
                    "-vn", "-ac", "1", "-ar", str(self.sample_rate),
                    "-f", "s16le", "pipe:1",
                ]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
                if proc.returncode != 0 or not proc.stdout:
                    err = proc.stderr.decode("utf-8", errors="ignore").strip()
                    self._status = f"ffmpeg 解码失败（请确认已安装 ffmpeg）: {err[:120]}"
                    return
                raw = np.frombuffer(proc.stdout, dtype=np.int16)
                self._samples = raw.astype(np.float32) / 32768.0
                self._path = path
            dur = len(self._samples) / max(1, self.sample_rate)
            self._status = f"{os.path.basename(path)} ({dur:.2f}s @ {self.sample_rate}Hz)"
        except Exception as exc:
            self._status = f"加载失败: {exc}"

    @property
    def is_recording(self) -> bool:
        return self._recording

    def _start_recording(self) -> None:
        try:
            import sounddevice as sd
            self._rec_chunks.clear()
            self._rec_start = time.time()
            self._recording = True

            def _cb(indata: np.ndarray, _frames: int, _t: Any, _status: Any) -> None:
                if not self._recording:
                    return
                with self._lock:
                    self._rec_chunks.append(indata[:, 0].copy())

            self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", callback=_cb)
            self._stream.start()
            self._status = "正在录音..."
        except Exception as exc:
            self._status = f"无法启动麦克风: {exc}"
            self._recording = False

    def _stop_recording(self) -> None:
        self._recording = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._lock:
            if self._rec_chunks:
                self._samples = np.concatenate(self._rec_chunks).astype(np.float32)
                self._path = ""
                dur = len(self._samples) / max(1, self.sample_rate)
                self._status = f"麦克风录音 ({dur:.2f}s @ {self.sample_rate}Hz)"
            else:
                self._status = "录音为空"

    def _play_audio(self) -> None:
        if self._samples is None or len(self._samples) == 0:
            return
        try:
            import sounddevice as sd
            sd.stop()
            sd.play(self._samples, self.sample_rate)
        except Exception as exc:
            self._status = f"播放失败: {exc}"

    def render(self) -> bool:
        changed = False
        imgui.push_id(f"aud_in_{self.key}")
        th = current_theme()
        imgui.text(self.label)
        if self._status:
            imgui.same_line()
            imgui.text_colored(th.text_muted, self._status)

        if imgui.button("选择音频 / 视频文件"):
            dialogs = current_dialogs()
            if dialogs is not None:
                dialogs.open_file(
                    "选择音频或视频文件",
                    filters=["Audio/Video", "*.wav *.mp3 *.m4a *.flac *.ogg *.pcm *.mp4 *.mkv *.mov", "All Files", "*"],
                    callback=lambda p: self._load_audio_file(p) if p else None,
                )
        imgui.same_line()
        if not self._recording:
            with accent_button(th):
                if imgui.button("开始录音###rec_toggle"):
                    self._start_recording()
        else:
            elapsed = time.time() - self._rec_start
            with danger_button(th):
                if imgui.button(f"停止录音 ({elapsed:.1f}s)###rec_toggle"):
                    self._stop_recording()
                    changed = True
        if self._samples is not None and len(self._samples) > 0:
            imgui.same_line()
            with success_button(th):
                if imgui.button("试听"):
                    self._play_audio()

        # Simple waveform strip
        avail_w = max(120.0, imgui.get_content_region_avail().x)
        h = 54.0
        p0 = imgui.get_cursor_screen_pos()
        p1 = imgui.ImVec2(p0.x + avail_w, p0.y + h)
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled(p0, p1, u32(th.surface_alt), 4.0)
        dl.add_rect(p0, p1, u32(th.border), 4.0, 1.0)
        mid_y = p0.y + h * 0.5
        dl.add_line(imgui.ImVec2(p0.x, mid_y), imgui.ImVec2(p1.x, mid_y), u32(with_alpha(th.border, 0.7)), 1.0)

        samples = self._samples
        if self._recording:
            with self._lock:
                if self._rec_chunks:
                    samples = np.concatenate(self._rec_chunks[-16:])
        if samples is not None and len(samples) > 0:
            n_bars = max(32, min(180, int(avail_w // 3)))
            step = max(1, len(samples) // n_bars)
            col = u32(th.red if self._recording else th.accent)
            bar_w = avail_w / n_bars
            for i in range(n_bars):
                seg = samples[i * step : (i + 1) * step]
                if len(seg) == 0:
                    break
                amp = float(np.max(np.abs(seg)))
                bh = max(1.0, min(h * 0.45, amp * h * 0.45))
                x = p0.x + i * bar_w + bar_w * 0.5
                dl.add_line(imgui.ImVec2(x, mid_y - bh), imgui.ImVec2(x, mid_y + bh), col, 1.5)
        imgui.dummy(imgui.ImVec2(avail_w, h))
        imgui.pop_id()
        return changed

    def dispose(self) -> None:
        if self._recording:
            self._stop_recording()


class RawTensorInput(InputWidget):
    """Generic tensor generator/loader for arbitrary ONNX inputs."""

    _DTYPE_MAP = {
        "float32": np.float32,
        "float": np.float32,
        "float16": np.float16,
        "float64": np.float64,
        "double": np.float64,
        "int64": np.int64,
        "int32": np.int32,
        "int16": np.int16,
        "int8": np.int8,
        "uint8": np.uint8,
        "bool": np.bool_,
    }

    def __init__(
        self,
        key: str,
        label: str = "",
        *,
        shape: list[int] | None = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__(key, label or key)
        self._shape_str = ", ".join(str(d) for d in (shape or [1, 16]))
        self._dtype = dtype
        self._modes = ["随机值 (0~1)", "全 0 (Zeros)", "全 1 (Ones)", "JSON 数组", ".npy 文件"]
        self._mode_idx = 0
        self._json_text = "[[0.0, 1.0]]"
        self._npy_path = ""

    def _parse_shape(self) -> list[int]:
        parts = [p.strip() for p in self._shape_str.replace("[", "").replace("]", "").split(",") if p.strip()]
        out: list[int] = []
        for p in parts:
            try:
                out.append(max(1, int(p)))
            except ValueError:
                out.append(1)
        return out or [1]

    def get_value(self) -> np.ndarray:
        np_dt = self._DTYPE_MAP.get(self._dtype.lower(), np.float32)
        shape = self._parse_shape()
        if self._mode_idx == 1:
            return np.zeros(shape, dtype=np_dt)
        if self._mode_idx == 2:
            return np.ones(shape, dtype=np_dt)
        if self._mode_idx == 3:
            data = json.loads(self._json_text)
            return np.array(data, dtype=np_dt)
        if self._mode_idx == 4 and self._npy_path and os.path.isfile(self._npy_path):
            return np.load(self._npy_path).astype(np_dt)
        # random
        if np.issubdtype(np_dt, np.floating):
            return np.random.rand(*shape).astype(np_dt)
        if np_dt is np.bool_:
            return (np.random.rand(*shape) > 0.5).astype(np_dt)
        return np.random.randint(0, 10, size=shape).astype(np_dt)

    def set_value(self, value: Any) -> None:
        if isinstance(value, np.ndarray):
            self._shape_str = ", ".join(str(d) for d in value.shape)
            self._dtype = str(value.dtype)

    def render(self) -> bool:
        changed = False
        imgui.push_id(f"raw_t_{self.key}")
        th = current_theme()
        imgui.text(f"{self.label}")
        imgui.same_line()
        imgui.text_colored(th.text_muted, f"({self._dtype})")

        imgui.set_next_item_width(-1.0)
        if imgui.begin_combo("##mode", self._modes[self._mode_idx]):
            for i, m in enumerate(self._modes):
                if imgui.selectable(m, i == self._mode_idx)[0]:
                    self._mode_idx = i
                    changed = True
            imgui.end_combo()

        if self._mode_idx in (0, 1, 2):
            imgui.set_next_item_width(-1.0)
            c, ns = imgui.input_text_with_hint("##shape", "Shape，如 1, 3, 224, 224", self._shape_str)
            if c:
                self._shape_str = ns
                changed = True
        elif self._mode_idx == 3:
            c, nt = imgui.input_text_multiline("##json", self._json_text, imgui.ImVec2(-1.0, 72.0))
            if c:
                self._json_text = nt
                changed = True
        elif self._mode_idx == 4:
            if imgui.button("选择 .npy 文件"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.open_file(
                        "选择 NumPy .npy 文件",
                        filters=["NumPy", "*.npy", "All Files", "*"],
                        callback=lambda p: setattr(self, "_npy_path", p) if p else None,
                    )
            if self._npy_path:
                imgui.same_line()
                imgui.text_colored(th.text_muted, os.path.basename(self._npy_path))

        imgui.pop_id()
        return changed


class ModelPicker(InputWidget):
    """Selects a local ONNX model from the registry (for multi-model pipelines)."""

    def __init__(
        self,
        key: str,
        label: str = "选择模型",
        *,
        default_key: str = "",
        filter_task: str = "",
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self._val: str = default_key
        self.filter_task = filter_task.lower().strip()

    def get_value(self) -> str:
        return self._val

    def set_value(self, value: Any) -> None:
        self._val = str(value or "")

    def render(self) -> bool:
        from core.registry import get_registry

        changed = False
        th = current_theme()
        imgui.push_id(f"mpick_{self.key}")
        try:
            models = [
                m for m in get_registry().list_models()
                if not m.is_pipeline and (not self.filter_task or self.filter_task in (m.task or "").lower())
            ]
            cur = get_registry().get(self._val) if self._val else None
            ok = bool(cur is not None and cur.exists)

            imgui.text(self.label)
            imgui.same_line()
            if ok:
                imgui.text_colored(th.green, "[已就绪]")
            else:
                imgui.text_colored(th.amber, f"[未下载: 请到「模型探索 (HF)」下载 {self._val or ''}]")

            preview = f"{cur.name} ({cur.key})" if ok and cur is not None else (f"未找到 ({self._val})" if self._val else "（请选择本地模型）")
            imgui.set_next_item_width(-1.0)
            if imgui.begin_combo("##mp_cmb", preview):
                for m in models:
                    if not m.exists:
                        continue
                    is_sel = m.key == self._val
                    if imgui.selectable(f"{m.name} ({m.key})##{m.key}", is_sel)[0]:
                        self._val = m.key
                        changed = True
                    if is_sel:
                        imgui.set_item_default_focus()
                imgui.end_combo()
        finally:
            imgui.pop_id()
        return changed
