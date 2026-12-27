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
    trim_label,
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


def _render_inline_label(label: str, hint: str = "", *, label_frac: float = 0.25) -> float:
    """Render a frame-aligned left label on the same row and return remaining width for the control.

    Falls back to stacked layout only if the container is very narrow (< 260 px).
    """
    avail = max(120.0, imgui.get_content_region_avail().x)
    if avail < 260.0:
        imgui.text(label)
        if (hint or label) and imgui.is_item_hovered():
            kit_tooltip(hint or label)
        return avail

    label_w = max(96.0, min(160.0, avail * label_frac))
    start_x = imgui.get_cursor_pos_x()
    imgui.align_text_to_frame_padding()
    shown = trim_label(label, label_w - 8.0)
    imgui.text(shown)
    if imgui.is_item_hovered():
        full_tip = f"{label}\n{hint}" if (hint and shown != label) else (hint or (label if shown != label else ""))
        if full_tip:
            kit_tooltip(full_tip)
    imgui.same_line()
    imgui.set_cursor_pos_x(start_x + label_w)
    return max(100.0, avail - label_w)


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
        hint = self.tooltip or "支持拖动滑块、右侧直接输入数值、点击 -/+ 或聚焦后按方向键微调（Shift=10x，Ctrl=0.1x）"
        ctrl_w = _render_inline_label(self.label, hint)

        btn_w = imgui.get_frame_height()
        input_w = min(76.0, max(54.0, ctrl_w * 0.24))
        sp = imgui.get_style().item_spacing.x
        slider_w = max(48.0, ctrl_w - input_w - btn_w * 2 - sp * 3)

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
        ctrl_w = _render_inline_label(self.label, self.tooltip)
        imgui.set_next_item_width(ctrl_w)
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
        ctrl_w = _render_inline_label(self.label, self.tooltip)
        imgui.set_next_item_width(ctrl_w)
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
        ctrl_w = _render_inline_label(self.label, self.tooltip)
        imgui.set_next_item_width(ctrl_w)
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
        min_height: float = 64.0,
        max_height: float = 520.0,
        word_wrap: bool = True,
        resizable: bool = True,
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
        self._val = str(default)
        self.hint = hint
        self.height = float(height)
        self.min_height = float(min_height)
        self.max_height = float(max_height)
        self.word_wrap = bool(word_wrap)
        self.resizable = bool(resizable)

    def get_value(self) -> str:
        return self._val

    def set_value(self, value: Any) -> None:
        self._val = str(value)

    def render(self) -> bool:
        imgui.push_id(f"mtxt_{self.key}")
        imgui.text(self.label)
        if self.tooltip and imgui.is_item_hovered():
            kit_tooltip(self.tooltip)

        flags = int(imgui.InputTextFlags_.word_wrap) if self.word_wrap else 0
        c, nv = imgui.input_text_multiline("##in", self._val, imgui.ImVec2(-1.0, self.height), flags)
        if c:
            self._val = nv

        if self.resizable:
            # Subtle draggable resize grip right under the multiline box
            p_min = imgui.get_cursor_screen_pos()
            avail_w = max(60.0, imgui.get_content_region_avail().x)
            grip_h = 8.0
            imgui.invisible_button("##resize_h", imgui.ImVec2(avail_w, grip_h))
            hovered = imgui.is_item_hovered()
            active = imgui.is_item_active()
            if hovered or active:
                imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ns)
            if active:
                dy = float(imgui.get_io().mouse_delta.y)
                if dy != 0.0:
                    self.height = _clamp(self.height + dy, self.min_height, self.max_height)
            if hovered and not active:
                kit_tooltip(f"上下拖动调节输入框高度（当前 {int(round(self.height))} px）")

            th = current_theme()
            dl = imgui.get_window_draw_list()
            mid_x = p_min.x + avail_w * 0.5
            mid_y = p_min.y + grip_h * 0.5
            bar_w = 42.0 if (hovered or active) else 28.0
            bar_col = th.accent if active else (with_alpha(th.accent, 0.85) if hovered else with_alpha(th.text_muted, 0.45))
            dl.add_rect_filled(
                imgui.ImVec2(mid_x - bar_w * 0.5, mid_y - 1.5),
                imgui.ImVec2(mid_x + bar_w * 0.5, mid_y + 1.5),
                u32(bar_col),
                1.5,
            )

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
        changed = self._picker.render()
        if self.tooltip and imgui.is_item_hovered():
            kit_tooltip(self.tooltip)
        return changed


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


def _pil_to_rgb_white_bg(im: Any) -> np.ndarray:
    from PIL import Image
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return np.array(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
    return np.array(im.convert("RGB"), dtype=np.uint8)


def _load_image_rgb(path: str) -> np.ndarray | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        from PIL import Image
        with Image.open(path) as im:
            return _pil_to_rgb_white_bg(im)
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
            return _pil_to_rgb_white_bg(grabbed)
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
        self._path: str = ""
        self._source_desc: str = ""
        self._loading: bool = False
        self._pending_cam_rgb: np.ndarray | None = None
        self._cam_lock = threading.Lock()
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
            self._path = ""
            self._source_desc = ""
            self._canvas.clear()
        elif isinstance(value, str):
            rgb = _load_image_rgb(value)
            if rgb is not None:
                self._path = value
                self._set_rgb(rgb, os.path.basename(value))
        elif isinstance(value, np.ndarray) and value.ndim == 3:
            self._path = ""
            rgb = value[:, :, :3].astype(np.uint8)
            self._set_rgb(rgb, f"{rgb.shape[1]}x{rgb.shape[0]}")

    def get_preset_state(self) -> Any:
        return {"path": self._path} if self._path else None

    def apply_preset_state(self, state: Any) -> None:
        if isinstance(state, dict) and state.get("path") and os.path.isfile(str(state["path"])):
            self.set_value(str(state["path"]))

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

    @property
    def is_loading(self) -> bool:
        return self._loading

    def _capture_camera(self) -> None:
        if self._loading:
            return
        self._loading = True
        self._source_desc = "正在打开摄像头..."

        def _cam_worker() -> None:
            try:
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    try:
                        ok, bgr = cap.read()
                        if ok and bgr is not None:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            with self._cam_lock:
                                self._pending_cam_rgb = rgb
                            return
                    finally:
                        cap.release()
                self._source_desc = "未检测到可用摄像头"
            except Exception as exc:
                self._source_desc = f"摄像头打开失败: {exc}"
            finally:
                self._loading = False

        threading.Thread(target=_cam_worker, daemon=True).start()

    def render(self) -> bool:
        changed = False
        with self._cam_lock:
            cam_rgb = self._pending_cam_rgb
            self._pending_cam_rgb = None
        if cam_rgb is not None:
            self._set_rgb(cam_rgb, "摄像头抓拍")
            changed = True

        imgui.push_id(f"img_in_{self.key}")
        try:
            imgui.text(self.label)
            if self.tooltip and imgui.is_item_hovered():
                kit_tooltip(self.tooltip)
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
                imgui.begin_disabled(self._loading)
                if imgui.button("打开摄像头中..." if self._loading else "摄像头抓拍"):
                    self._capture_camera()
                imgui.end_disabled()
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

    def __init__(self, key: str, label: str = "输入图片与目标框", *, preview_height: float = 380.0, tooltip: str = "") -> None:
        super().__init__(key, label, tooltip)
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

    def get_preset_state(self) -> Any:
        return {
            "path": self._img_in._path,
            "norm_box": [
                float(self._nx.get_value()),
                float(self._ny.get_value()),
                float(self._nw.get_value()),
                float(self._nh.get_value()),
            ],
        }

    def apply_preset_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            return
        if state.get("path") and os.path.isfile(str(state["path"])):
            self.set_value(str(state["path"]))
        if isinstance(state.get("norm_box"), (list, tuple)) and len(state["norm_box"]) == 4:
            self.set_value({"norm_box": state["norm_box"]})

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
            if self.tooltip and imgui.is_item_hovered():
                kit_tooltip(self.tooltip)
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

    def __init__(self, key: str, label: str = "输入图片与提示点", *, preview_height: float = 380.0, tooltip: str = "") -> None:
        super().__init__(key, label, tooltip)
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
            if self.tooltip and imgui.is_item_hovered():
                kit_tooltip(self.tooltip)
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


class ImageMaskPaintInput(InputWidget):
    """Interactive image + brush-painted binary mask (0/255) with zoom/pan, popout modal, Undo, and auto watermark mask."""

    def __init__(self, key: str, label: str = "输入图片与修复遮罩", *, preview_height: float = 380.0, tooltip: str = "") -> None:
        super().__init__(key, label, tooltip)
        self._img_in = ImageInput(f"{key}_img", label=label, preview_height=1.0)
        self.preview_height = preview_height
        self._mask: np.ndarray | None = None  # uint8 (H, W) 0 or 255
        self._undo_stack: list[np.ndarray] = []
        self._brush = SteppedSlider(f"{key}_br", "画笔半径 (px)", min_val=3, max_val=120, default=22, step=3, is_int=True)
        self._auto_sens = SteppedSlider(f"{key}_sens", "自动提取半透明水印灵敏度", min_val=5, max_val=80, default=22, step=2, is_int=True)
        self._painting = False
        self._last_pt: tuple[int, int] | None = None
        self._mask_changed_frame = False
        self._canvas = InteractiveImageCanvas(
            f"##mask_paint_{key}",
            title=f"大图精确涂抹遮罩 - {self.label}",
            placeholder="请先选择图片（左键涂抹红区 / Shift+左键擦除 / 右键平移 / 大图弹窗）",
        )

    def get_value(self) -> dict[str, Any]:
        return {"image": self._img_in.get_value(), "mask": self._mask}

    def set_value(self, value: Any) -> None:
        if isinstance(value, dict):
            if "image" in value:
                self._img_in.set_value(value["image"])
                self._reset_mask()
            if "mask" in value and value["mask"] is not None:
                self._mask = (np.asarray(value["mask"]) > 127).astype(np.uint8) * 255
                self._refresh_composite()
        elif isinstance(value, (str, np.ndarray)):
            self._img_in.set_value(value)
            self._reset_mask()

    def _reset_mask(self) -> None:
        rgb = self._img_in.get_value()
        self._undo_stack.clear()
        if rgb is None:
            self._mask = None
            self._canvas.clear()
        else:
            self._mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
            self._refresh_composite()
            self._canvas.reset_view()

    def _push_undo(self) -> None:
        if self._mask is not None:
            self._undo_stack.append(self._mask.copy())
            if len(self._undo_stack) > 15:
                self._undo_stack.pop(0)

    def _refresh_composite(self) -> None:
        rgb = self._img_in.get_value()
        if rgb is None:
            self._canvas.clear()
            return
        if self._mask is None or self._mask.shape[:2] != rgb.shape[:2]:
            self._mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        comp = rgb.copy()
        sel = self._mask > 127
        if np.any(sel):
            # Tint masked region with translucent bright red so user sees underlying watermark clearly
            comp[sel] = (comp[sel].astype(np.float32) * 0.45 + np.array([245.0, 50.0, 65.0]) * 0.55).astype(np.uint8)
        self._canvas.set_array(_rgb_to_rgba(comp))

    def auto_extract_watermark_mask(self, *, dark_mode: bool = False) -> None:
        """Heuristic local morphological top-hat / black-hat detector for tiled semi-transparent watermarks."""
        rgb = self._img_in.get_value()
        if rgb is None:
            return
        self._push_undo()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Morphological top-hat (light watermark) or black-hat (dark watermark) isolates thin text/logo strokes
        ksize = max(11, int(round(min(rgb.shape[:2]) * 0.025)) | 1)
        ksize = min(35, ksize)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        op = cv2.MORPH_BLACKHAT if dark_mode else cv2.MORPH_TOPHAT
        resp = cv2.morphologyEx(gray, op, kernel)
        thresh = int(self._auto_sens.get_value())
        mask = (resp >= thresh).astype(np.uint8) * 255
        # Remove tiny 1-2px noise, then slightly dilate so edges of semi-transparent strokes are covered
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
        self._mask = mask
        self._refresh_composite()
        self._mask_changed_frame = True

    def _draw_paint_overlay(self, dl: Any, ox: float, oy: float, dw: float, dh: float, hovered: bool) -> None:
        rgb = self._img_in.get_value()
        if rgb is None or self._mask is None:
            return
        ih, iw = rgb.shape[:2]
        mp = imgui.get_mouse_pos()
        radius_px = int(self._brush.get_value())
        radius_scr = max(2.0, radius_px * (dw / max(1.0, float(iw))))
        erasing = bool(imgui.get_io().key_shift)

        if hovered:
            th = current_theme()
            col = u32(th.cyan if erasing else th.red)
            dl.add_circle(mp, radius_scr, col, 24, 1.8)

        if hovered and imgui.is_mouse_clicked(imgui.MouseButton_.left):
            self._push_undo()
            self._painting = True
            self._last_pt = None

        if self._painting:
            if imgui.is_mouse_down(imgui.MouseButton_.left):
                nx = (mp.x - ox) / max(1.0, dw)
                ny = (mp.y - oy) / max(1.0, dh)
                px = int(round(nx * iw))
                py = int(round(ny * ih))
                val = 0 if erasing else 255
                if self._last_pt is not None:
                    cv2.line(self._mask, self._last_pt, (px, py), val, max(1, radius_px * 2))
                else:
                    cv2.circle(self._mask, (px, py), radius_px, val, -1)
                self._last_pt = (px, py)
                self._refresh_composite()
                self._mask_changed_frame = True
            else:
                self._painting = False
                self._last_pt = None

    def _render_popout_footer(self) -> None:
        self._brush.render()
        if imgui.small_button("自动提取浅色水印 Mask"):
            self.auto_extract_watermark_mask(dark_mode=False)
        imgui.same_line()
        if imgui.small_button("自动提取深色水印 Mask"):
            self.auto_extract_watermark_mask(dark_mode=True)
        imgui.same_line()
        if imgui.small_button("撤销") and self._undo_stack:
            self._mask = self._undo_stack.pop()
            self._refresh_composite()
        imgui.same_line()
        if imgui.small_button("清空遮罩") and self._mask is not None:
            self._push_undo()
            self._mask.fill(0)
            self._refresh_composite()

    def render(self) -> bool:
        self._mask_changed_frame = False
        changed = False
        th = current_theme()
        imgui.push_id(f"img_mp_{self.key}")
        try:
            imgui.text(self.label)
            if self.tooltip and imgui.is_item_hovered():
                kit_tooltip(self.tooltip)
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
                    self._reset_mask()
                    changed = True
            if self._mask is not None:
                imgui.same_line()
                if imgui.button("撤销") and self._undo_stack:
                    self._mask = self._undo_stack.pop()
                    self._refresh_composite()
                    changed = True
                imgui.same_line()
                if imgui.button("清空遮罩"):
                    self._push_undo()
                    self._mask.fill(0)
                    self._refresh_composite()
                    changed = True

            if self._mask is not None:
                with accent_button(th):
                    if imgui.small_button("自动提取浅色半透明水印 Mask"):
                        self.auto_extract_watermark_mask(dark_mode=False)
                imgui.same_line()
                if imgui.small_button("自动提取深色水印 Mask"):
                    self.auto_extract_watermark_mask(dark_mode=True)

            self._canvas.render_toolbar(hint_text="左键涂抹 / Shift+左键擦除 / 右键平移")
            self._canvas.render_canvas(
                width=0.0,
                height=self.preview_height,
                allow_left_pan=False,
                on_overlay=self._draw_paint_overlay,
            )
            self._canvas.render_popout_modal(
                allow_left_pan=False,
                hint_text="左键涂抹红区 | Shift+左键擦除 | 右键拖动平移 | 滚轮缩放",
                on_overlay=self._draw_paint_overlay,
                footer_fn=self._render_popout_footer,
            )

            changed |= self._brush.render()
            changed |= self._auto_sens.render()
        finally:
            imgui.pop_id()
        return changed or self._mask_changed_frame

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
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label, tooltip)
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

    def get_preset_state(self) -> Any:
        return {
            "path": self._path,
            "is_video": self._is_video,
            "frame_idx": int(self._frame_slider.get_value()),
            "start_frame": int(self._start_slider.get_value()),
            "end_frame": int(self._end_slider.get_value()),
            "norm_box": [
                float(self._nx.get_value()),
                float(self._ny.get_value()),
                float(self._nw.get_value()),
                float(self._nh.get_value()),
            ],
        }

    def apply_preset_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            return
        p = str(state.get("path") or "")
        if p and os.path.isfile(p):
            self.set_value(p)
            if self._is_video:
                if "start_frame" in state:
                    self._start_slider.set_value(int(state["start_frame"]))
                if "end_frame" in state:
                    self._end_slider.set_value(int(state["end_frame"]))
                if "frame_idx" in state:
                    fi = int(state["frame_idx"])
                    self._frame_slider.set_value(fi)
                    self._read_frame(fi)
        nb = state.get("norm_box")
        if isinstance(nb, (list, tuple)) and len(nb) == 4:
            self._nx.set_value(nb[0])
            self._ny.set_value(nb[1])
            self._nw.set_value(nb[2])
            self._nh.set_value(nb[3])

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
            if self.tooltip and imgui.is_item_hovered():
                kit_tooltip(self.tooltip)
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
    """Audio input with file/video audio loading, mic recording, Play/Stop, zoomable waveform, and region selection.

    When a time range is selected on the waveform, playback and get_value()['samples'] operate ONLY on that segment.
    """

    def __init__(self, key: str, label: str = "音频输入", *, sample_rate: int = 16000, tooltip: str = "") -> None:
        super().__init__(key, label, tooltip)
        self.sample_rate = sample_rate
        self._samples: np.ndarray | None = None
        self._path: str = ""
        self._recording = False
        self._rec_chunks: list[np.ndarray] = []
        self._rec_start = 0.0
        self._stream: Any = None
        self._lock = threading.Lock()
        self._status = ""
        self._loading = False
        self._pending_loaded: tuple[np.ndarray, str, str] | None = None

        # Playback state
        self._playing = False
        self._play_wall_start = 0.0
        self._play_from_s = 0.0
        self._play_to_s = 0.0

        # Waveform zoom/pan (normalized 0..1)
        self._view_start = 0.0
        self._view_span = 1.0
        self._panning = False
        self._pan_mouse_x = 0.0
        self._pan_start_view = 0.0

        # Region selection (in seconds; None = full audio)
        self._sel_start_s: float | None = None
        self._sel_end_s: float | None = None
        self._selecting = False
        self._sel_anchor_s = 0.0
        self._sel_s_slider = SteppedSlider(f"{key}_ss", "选区起点 (秒)", min_val=0.0, max_val=10.0, default=0.0, step=0.1, fmt="%.2f")
        self._sel_e_slider = SteppedSlider(f"{key}_se", "选区终点 (秒)", min_val=0.0, max_val=10.0, default=10.0, step=0.1, fmt="%.2f")

    @property
    def _duration_s(self) -> float:
        if self._samples is None or len(self._samples) == 0:
            return 0.0
        return len(self._samples) / float(max(1, self.sample_rate))

    @property
    def has_selection(self) -> bool:
        return (
            self._sel_start_s is not None
            and self._sel_end_s is not None
            and (self._sel_end_s - self._sel_start_s) >= 0.05
        )

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_loading(self) -> bool:
        return self._loading

    @property
    def is_playing(self) -> bool:
        if self._playing:
            cur = self._play_from_s + (time.perf_counter() - self._play_wall_start)
            if cur >= self._play_to_s:
                self._playing = False
        return self._playing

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

    def _active_slice(self) -> tuple[np.ndarray | None, float, float]:
        """Returns (samples_slice, start_s, end_s)."""
        if self._samples is None or len(self._samples) == 0:
            return None, 0.0, 0.0
        dur = self._duration_s
        if self.has_selection:
            s_s = max(0.0, min(dur, float(self._sel_start_s)))  # type: ignore[arg-type]
            e_s = max(s_s, min(dur, float(self._sel_end_s)))    # type: ignore[arg-type]
            i0 = max(0, min(len(self._samples), int(round(s_s * self.sample_rate))))
            i1 = max(i0, min(len(self._samples), int(round(e_s * self.sample_rate))))
            return self._samples[i0:i1], s_s, e_s
        return self._samples, 0.0, dur

    def get_value(self) -> dict[str, Any]:
        sl, s_s, e_s = self._active_slice()
        return {
            "samples": sl,
            "full_samples": self._samples,
            "sample_rate": self.sample_rate,
            "path": self._path,
            "selection_start": s_s,
            "selection_end": e_s,
            "has_selection": self.has_selection,
        }

    def set_value(self, value: Any) -> None:
        if isinstance(value, str):
            self._load_audio_file(value)
        elif isinstance(value, np.ndarray):
            self._samples = value.astype(np.float32).ravel()
            self._reset_view_and_selection()
            self._status = f"内存音频 ({self._duration_s:.2f}s)"

    def get_preset_state(self) -> Any:
        return {
            "path": self._path,
            "sel_start": self._sel_start_s,
            "sel_end": self._sel_end_s,
        }

    def apply_preset_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            return
        p = str(state.get("path") or "")
        if p and os.path.isfile(p):
            self._pending_preset_sel = (state.get("sel_start"), state.get("sel_end"))
            self._load_audio_file(p)
        elif self._samples is not None:
            ss, se = state.get("sel_start"), state.get("sel_end")
            if ss is not None and se is not None:
                self._sel_start_s = float(ss)
                self._sel_end_s = float(se)
                self._sel_s_slider.set_value(self._sel_start_s)
                self._sel_e_slider.set_value(self._sel_end_s)

    def _load_audio_file(self, path: str) -> None:
        if not path or not os.path.isfile(path) or self._loading:
            return
        self._stop_playback()
        self._loading = True
        self._status = f"正在后台解码 {os.path.basename(path)}..."

        def _decode_worker() -> None:
            low = path.lower()
            try:
                if low.endswith(".pcm"):
                    raw = np.fromfile(path, dtype=np.int16)
                    arr = raw.astype(np.float32) / 32768.0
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
                else:
                    cmd = [
                        "ffmpeg", "-v", "error", "-i", path,
                        "-vn", "-ac", "1", "-ar", str(self.sample_rate),
                        "-f", "s16le", "pipe:1",
                    ]
                    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
                    if proc.returncode != 0 or not proc.stdout:
                        err = proc.stderr.decode("utf-8", errors="ignore").strip()
                        self._status = f"ffmpeg 解码失败（请确认已安装 ffmpeg）: {err[:120]}"
                        return
                    raw = np.frombuffer(proc.stdout, dtype=np.int16)
                    arr = raw.astype(np.float32) / 32768.0
                dur = len(arr) / float(max(1, self.sample_rate))
                status_txt = f"{os.path.basename(path)} ({dur:.2f}s @ {self.sample_rate}Hz)"
                with self._lock:
                    self._pending_loaded = (arr, path, status_txt)
            except Exception as exc:
                self._status = f"加载失败: {exc}"
            finally:
                self._loading = False

        threading.Thread(target=_decode_worker, daemon=True).start()

    def _start_recording(self) -> None:
        self._stop_playback()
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
                self._reset_view_and_selection()
                self._status = f"麦克风录音 ({self._duration_s:.2f}s @ {self.sample_rate}Hz)"
            else:
                self._status = "录音为空"

    def _play_audio(self) -> None:
        sl, s_s, e_s = self._active_slice()
        if sl is None or len(sl) == 0:
            return
        try:
            import sounddevice as sd
            sd.stop()
            sd.play(sl, self.sample_rate)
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

    def render(self) -> bool:
        changed = False
        with self._lock:
            loaded = self._pending_loaded
            self._pending_loaded = None
        if loaded is not None:
            arr, path, st = loaded
            self._samples = arr
            self._path = path
            if path and os.path.isfile(path):
                try:
                    from core.presets import record_recent_audio
                    record_recent_audio(path)
                except Exception:
                    pass
            self._reset_view_and_selection()
            self._status = st
            psel = getattr(self, "_pending_preset_sel", None)
            if psel is not None:
                self._pending_preset_sel = None
                ss, se = psel
                if ss is not None and se is not None:
                    dur = self._duration_s
                    self._sel_start_s = max(0.0, min(dur, float(ss)))
                    self._sel_end_s = max(self._sel_start_s, min(dur, float(se)))
                    self._sel_s_slider.set_value(self._sel_start_s)
                    self._sel_e_slider.set_value(self._sel_end_s)
            changed = True

        imgui.push_id(f"aud_in_{self.key}")
        try:
            th = current_theme()
            playing = self.is_playing  # also auto-resets when finished

            imgui.text(self.label)
            if self.tooltip and imgui.is_item_hovered():
                kit_tooltip(self.tooltip)
            if self._status:
                imgui.same_line()
                imgui.text_colored(th.text_muted, self._status)

            # Row 1: File / Record / Play-Stop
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

            if self._samples is not None and len(self._samples) > 0 and not self._recording:
                imgui.same_line()
                if not playing:
                    with success_button(th):
                        lbl = "试听选区###aud_play_toggle" if self.has_selection else "试听全部###aud_play_toggle"
                        if imgui.button(lbl):
                            self._play_audio()
                else:
                    cur_s = min(self._play_to_s, self._play_from_s + (time.perf_counter() - self._play_wall_start))
                    with danger_button(th):
                        if imgui.button(f"停止试听 ({self._fmt_sec(cur_s)})###aud_play_toggle"):
                            self._stop_playback()

            # Row 1.5: Recent reference audio quick switcher
            try:
                from core.presets import list_recent_audio
                recent_list = list_recent_audio()
            except Exception:
                recent_list = []
            if recent_list:
                avail_w = max(160.0, imgui.get_content_region_avail().x)
                imgui.align_text_to_frame_padding()
                imgui.text_colored(th.text_muted, "历史参考:")
                if imgui.is_item_hovered():
                    kit_tooltip("快速切换之前使用过的参考音频（自动记住最近使用的文件）")
                imgui.same_line()
                imgui.set_next_item_width(max(120.0, avail_w - 72.0))
                cur_preview = os.path.basename(self._path) if self._path else "选择最近使用过的音频..."
                if imgui.begin_combo("##recent_audio_cmb", cur_preview):
                    cur_low = self._path.lower() if self._path else ""
                    for r_idx, rp in enumerate(recent_list):
                        is_sel = bool(cur_low and rp.lower() == cur_low)
                        lbl = f"{os.path.basename(rp)}##ra_{r_idx}"
                        if imgui.selectable(lbl, is_sel)[0]:
                            self._load_audio_file(rp)
                            changed = True
                        if imgui.is_item_hovered():
                            kit_tooltip(rp)
                        if is_sel:
                            imgui.set_item_default_focus()
                    imgui.end_combo()

            # Row 2: Waveform zoom & selection toolbar
            dur = self._duration_s
            if self._samples is not None and len(self._samples) > 0 and not self._recording:
                if imgui.small_button("-##wzout"):
                    self._apply_zoom(1.0 / 1.4, 0.5)
                imgui.same_line(0.0, 3.0)
                zoom_pct = int(round((1.0 / max(1e-4, self._view_span)) * 100))
                imgui.text_colored(th.text_muted, f"{zoom_pct}%")
                imgui.same_line(0.0, 3.0)
                if imgui.small_button("+##wzin"):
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
                        changed = True
                    imgui.same_line(0.0, 6.0)
                    s_s, e_s = float(self._sel_start_s), float(self._sel_end_s)  # type: ignore[arg-type]
                    imgui.text_colored(th.amber, f"已选: {self._fmt_sec(s_s)} ~ {self._fmt_sec(e_s)} ({e_s - s_s:.2f}s，仅处理此段)")
                else:
                    imgui.same_line(0.0, 8.0)
                    imgui.text_colored(th.text_muted, "左键拖选片段 | 滚轮缩放 | 右键平移")

            # Interactive Waveform Canvas
            avail_w = max(140.0, imgui.get_content_region_avail().x)
            h = 92.0
            ruler_h = 18.0
            p0 = imgui.get_cursor_screen_pos()
            p1 = imgui.ImVec2(p0.x + avail_w, p0.y + h)
            dl = imgui.get_window_draw_list()

            imgui.invisible_button(
                f"##wave_hit_{self.key}",
                imgui.ImVec2(avail_w, h),
                imgui.ButtonFlags_.mouse_button_left
                | imgui.ButtonFlags_.mouse_button_right
                | imgui.ButtonFlags_.mouse_button_middle,
            )
            hovered = imgui.is_item_hovered()

            # Interaction: wheel zoom, right/middle pan, left drag select
            if self._samples is not None and dur > 0.0 and not self._recording:
                if hovered:
                    wheel = imgui.get_io().mouse_wheel
                    if abs(wheel) > 1e-4:
                        mp = imgui.get_mouse_pos()
                        frac = float(np.clip((mp.x - p0.x) / avail_w, 0.0, 1.0))
                        self._apply_zoom(1.25 if wheel > 0 else (1.0 / 1.25), frac)

                # Right/middle drag pan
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

                # Left drag select time range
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
                        changed = True
                    else:
                        self._selecting = False
                        if self._sel_start_s is not None and self._sel_end_s is not None and (self._sel_end_s - self._sel_start_s) < 0.05:
                            # Single click without drag clears selection
                            self._sel_start_s = None
                            self._sel_end_s = None

            # Draw background & ruler
            dl.add_rect_filled(p0, p1, u32(th.surface_alt), 4.0)
            dl.add_rect_filled(p0, imgui.ImVec2(p1.x, p0.y + ruler_h), u32(with_alpha(th.card_bg, 0.85)), 4.0)
            dl.add_rect(p0, p1, u32(th.border), 4.0, 1.0)
            wave_top = p0.y + ruler_h
            wave_h = h - ruler_h
            mid_y = wave_top + wave_h * 0.5
            dl.add_line(imgui.ImVec2(p0.x, mid_y), imgui.ImVec2(p1.x, mid_y), u32(with_alpha(th.border, 0.6)), 1.0)

            # Time ruler labels
            if dur > 0.0 and not self._recording:
                v0_s = self._view_start * dur
                v1_s = (self._view_start + self._view_span) * dur
                n_ticks = max(3, min(7, int(avail_w // 85)))
                for ti in range(n_ticks):
                    frac = ti / max(1, n_ticks - 1)
                    tx = p0.x + frac * (avail_w - 42.0) + 4.0
                    ts = v0_s + frac * (v1_s - v0_s)
                    dl.add_text(imgui.ImVec2(tx, p0.y + 2.0), u32(th.text_muted), self._fmt_sec(ts))

            # Draw waveform bars for visible window
            samples = self._samples
            if self._recording:
                with self._lock:
                    if self._rec_chunks:
                        samples = np.concatenate(self._rec_chunks[-16:])
            if samples is not None and len(samples) > 0:
                if self._recording:
                    vis_samples = samples
                else:
                    s_i0 = int(round(self._view_start * len(samples)))
                    s_i1 = max(s_i0 + 1, int(round((self._view_start + self._view_span) * len(samples))))
                    vis_samples = samples[s_i0:s_i1]

                n_bars = max(40, min(260, int(avail_w // 2.5)))
                step = max(1, len(vis_samples) // n_bars)
                bar_w = avail_w / n_bars
                col_main = u32(th.red if self._recording else th.accent)
                for i in range(n_bars):
                    seg = vis_samples[i * step : (i + 1) * step]
                    if len(seg) == 0:
                        break
                    amp = float(np.max(np.abs(seg)))
                    bh = max(1.0, min(wave_h * 0.44, amp * wave_h * 0.44))
                    x = p0.x + i * bar_w + bar_w * 0.5
                    dl.add_line(imgui.ImVec2(x, mid_y - bh), imgui.ImVec2(x, mid_y + bh), col_main, 1.5)

            # Draw selection highlight overlay
            if self.has_selection and dur > 0.0 and not self._recording:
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
            if self._samples is not None and dur > 0.1 and not self._recording:
                if imgui.tree_node("精确选区时间微调（键盘步进）"):
                    if self._sel_s_slider.render():
                        s_v = float(self._sel_s_slider.get_value())
                        e_v = max(s_v + 0.1, float(self._sel_e_slider.get_value()))
                        self._sel_e_slider.set_value(min(dur, e_v))
                        self._sel_start_s = s_v
                        self._sel_end_s = float(self._sel_e_slider.get_value())
                        changed = True
                    if self._sel_e_slider.render():
                        e_v = float(self._sel_e_slider.get_value())
                        s_v = min(e_v - 0.1, float(self._sel_s_slider.get_value()))
                        self._sel_s_slider.set_value(max(0.0, s_v))
                        self._sel_start_s = float(self._sel_s_slider.get_value())
                        self._sel_end_s = e_v
                        changed = True
                    imgui.tree_pop()
        finally:
            imgui.pop_id()
        return changed

    def dispose(self) -> None:
        self._stop_playback()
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
        tooltip: str = "",
    ) -> None:
        super().__init__(key, label or key, tooltip)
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

    def get_preset_state(self) -> Any:
        return {
            "mode_idx": self._mode_idx,
            "shape_str": self._shape_str,
            "json_text": self._json_text,
            "npy_path": self._npy_path,
        }

    def apply_preset_state(self, state: Any) -> None:
        if not isinstance(state, dict):
            return
        if "mode_idx" in state:
            self._mode_idx = max(0, min(len(self._modes) - 1, int(state["mode_idx"])))
        if "shape_str" in state:
            self._shape_str = str(state["shape_str"])
        if "json_text" in state:
            self._json_text = str(state["json_text"])
        if "npy_path" in state:
            self._npy_path = str(state["npy_path"])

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

            status_tip = "已就绪" if ok else f"未下载: 请到「模型探索 (HF)」下载 {self._val or ''}"
            badge_prefix = "● " if ok else "○ "
            avail = max(120.0, imgui.get_content_region_avail().x)
            if avail < 260.0:
                imgui.text_colored(th.green if ok else th.amber, badge_prefix)
                imgui.same_line(0.0, 2.0)
                imgui.text(self.label)
                ctrl_w = -1.0
            else:
                label_w = max(96.0, min(160.0, avail * 0.25))
                start_x = imgui.get_cursor_pos_x()
                imgui.align_text_to_frame_padding()
                imgui.text_colored(th.green if ok else th.amber, badge_prefix)
                imgui.same_line(0.0, 2.0)
                shown = trim_label(self.label, label_w - 22.0)
                imgui.text(shown)
                if imgui.is_item_hovered():
                    tip_lines = [self.label]
                    if self.tooltip:
                        tip_lines.append(self.tooltip)
                    tip_lines.append(f"状态: {status_tip}")
                    kit_tooltip("\n".join(tip_lines))
                imgui.same_line()
                imgui.set_cursor_pos_x(start_x + label_w)
                ctrl_w = max(100.0, avail - label_w)

            preview = f"{cur.name} ({cur.key})" if ok and cur is not None else (f"未下载 ({self._val})" if self._val else "（请选择本地模型）")
            imgui.set_next_item_width(ctrl_w)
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
