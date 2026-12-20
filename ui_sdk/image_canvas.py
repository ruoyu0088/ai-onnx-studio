"""Interactive zoom/pan image canvas with top-layer overlays and large-view popout modal."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from imgui_bundle import ImVec2, imgui
from imgui_kit import (
    GLTexture,
    accent_button,
    center_next_modal,
    current_theme,
    tooltip,
    u32,
    with_alpha,
)


class InteractiveImageCanvas:
    """Zoomable, pannable image canvas backed by GLTexture with top-layer overlay rendering and popout modal.

    - Supports mouse wheel zoom around cursor + ergonomic [-], [+], 适应, 1:1 buttons.
    - Pan: left/middle/right drag in view mode; right/middle drag in box/point annotation modes.
    - Overlays are drawn INSIDE the child window AFTER add_image, so boxes/points always appear on top.
    - Built-in popout large modal (~88% viewport) shares the same texture and annotation state.
    """

    def __init__(
        self,
        id: str,
        *,
        title: str = "图像大图查看",
        placeholder: str = "暂无图像",
        nearest: bool = False,
        padding: float = 8.0,
    ) -> None:
        self.id = id
        self.title = title
        self.placeholder = placeholder
        self.nearest = nearest
        self.padding = padding
        self._tex: GLTexture | None = None
        self.zoom: float = 1.0  # multiplier on fit-scale
        self.pan_x: float = 0.0  # screen-pixel offset from center
        self.pan_y: float = 0.0
        self._popout_open_req: bool = False
        self._panning: bool = False
        self._pan_start_mouse: tuple[float, float] = (0.0, 0.0)
        self._pan_start_offset: tuple[float, float] = (0.0, 0.0)

    def _ensure_tex(self) -> GLTexture:
        if self._tex is None:
            self._tex = GLTexture(nearest=self.nearest)
        return self._tex

    @property
    def has_image(self) -> bool:
        return bool(self._tex is not None and self._tex.tex_id and self._tex.width > 0 and self._tex.height > 0)

    @property
    def image_size(self) -> tuple[int, int]:
        if not self.has_image or self._tex is None:
            return 0, 0
        return int(self._tex.width), int(self._tex.height)

    def set_array(self, rgba_arr: np.ndarray) -> bool:
        return self._ensure_tex().update_from_array(rgba_arr)

    def clear(self) -> None:
        if self._tex is not None:
            self._tex.destroy()
            self._tex = None
        self.reset_view()

    def destroy(self) -> None:
        self.clear()

    def reset_view(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def open_popout(self) -> None:
        self._popout_open_req = True

    def _compute_image_rect(
        self,
        p0: ImVec2,
        avail: ImVec2,
    ) -> tuple[float, float, float, float, float]:
        """Returns (ix, iy, dw, dh, effective_scale)."""
        iw, ih = float(self._tex.width), float(self._tex.height)  # type: ignore[union-attr]
        max_w = max(1.0, avail.x - self.padding * 2.0)
        max_h = max(1.0, avail.y - self.padding * 2.0)
        fit_scale = min(max_w / iw, max_h / ih)
        eff_scale = fit_scale * self.zoom
        dw, dh = iw * eff_scale, ih * eff_scale
        ix = p0.x + (avail.x - dw) * 0.5 + self.pan_x
        iy = p0.y + (avail.y - dh) * 0.5 + self.pan_y
        return ix, iy, dw, dh, eff_scale

    def render_toolbar(
        self,
        *,
        show_popout_btn: bool = True,
        hint_text: str = "",
        extra_buttons: Callable[[], None] | None = None,
    ) -> None:
        th = current_theme()
        imgui.push_id(f"tb_{self.id}")
        if self.has_image:
            if imgui.small_button("-##zout"):
                self.zoom = max(0.25, round(self.zoom / 1.25, 3))
            if imgui.is_item_hovered():
                tooltip("缩小")
            imgui.same_line(0.0, 3.0)
            imgui.text_colored(th.text_muted, f"{int(round(self.zoom * 100))}%")
            imgui.same_line(0.0, 3.0)
            if imgui.small_button("+##zin"):
                self.zoom = min(16.0, round(self.zoom * 1.25, 3))
            if imgui.is_item_hovered():
                tooltip("放大")
            imgui.same_line(0.0, 6.0)
            if imgui.small_button("适应"):
                self.reset_view()
            imgui.same_line(0.0, 4.0)
            if imgui.small_button("2x"):
                self.zoom = 2.0
                self.pan_x = 0.0
                self.pan_y = 0.0
            if show_popout_btn:
                imgui.same_line(0.0, 8.0)
                with accent_button(th):
                    if imgui.small_button("大图弹窗"):
                        self.open_popout()
                if imgui.is_item_hovered():
                    tooltip("弹出大尺寸窗口，方便缩放、平移与精确画框/查看")
            if extra_buttons is not None:
                imgui.same_line(0.0, 8.0)
                extra_buttons()
            if hint_text:
                imgui.same_line(0.0, 8.0)
                imgui.text_colored(th.text_muted, hint_text)
        imgui.pop_id()

    def render_canvas(
        self,
        *,
        width: float = 0.0,
        height: float = 240.0,
        child_suffix: str = "",
        allow_left_pan: bool = True,
        on_overlay: Callable[[Any, float, float, float, float, bool], None] | None = None,
    ) -> None:
        """Render the zoom/pan canvas.

        on_overlay(draw_list, ix, iy, dw, dh, hovered) is called INSIDE the child window
        AFTER drawing the image, so any boxes/points drawn there are guaranteed ON TOP!
        """
        th = current_theme()
        no_scroll = imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse
        imgui.push_style_color(imgui.Col_.child_bg, th.stats_bg)
        child_id = f"{self.id}{child_suffix}"
        if imgui.begin_child(child_id, ImVec2(width, height), imgui.ChildFlags_.borders, no_scroll):
            avail = imgui.get_content_region_avail()
            p0 = imgui.get_cursor_screen_pos()
            dl = imgui.get_window_draw_list()

            if self.has_image and self._tex is not None:
                # Invisible hit-capture button spanning the canvas so dragging never scrolls parent
                imgui.invisible_button(
                    f"##hit_{child_id}",
                    ImVec2(max(1.0, avail.x), max(1.0, avail.y)),
                    imgui.ButtonFlags_.mouse_button_left
                    | imgui.ButtonFlags_.mouse_button_right
                    | imgui.ButtonFlags_.mouse_button_middle,
                )
                hovered = imgui.is_item_hovered()

                ix, iy, dw, dh, _eff = self._compute_image_rect(p0, avail)

                # Mouse wheel zoom centered on cursor
                if hovered:
                    wheel = imgui.get_io().mouse_wheel
                    if abs(wheel) > 1e-4:
                        mp = imgui.get_mouse_pos()
                        # Normalized point under cursor before zoom
                        nx = (mp.x - ix) / max(1.0, dw)
                        ny = (mp.y - iy) / max(1.0, dh)
                        factor = 1.18 if wheel > 0 else (1.0 / 1.18)
                        new_zoom = float(np.clip(self.zoom * factor, 0.25, 16.0))
                        if new_zoom != self.zoom:
                            self.zoom = new_zoom
                            ix2, iy2, dw2, dh2, _ = self._compute_image_rect(p0, avail)
                            # Keep cursor anchored on the same image pixel
                            target_x = ix2 + nx * dw2
                            target_y = iy2 + ny * dh2
                            self.pan_x += mp.x - target_x
                            self.pan_y += mp.y - target_y
                            ix, iy, dw, dh, _ = self._compute_image_rect(p0, avail)

                # Panning via middle/right drag (and left drag in view-only mode)
                pan_btn_down = (
                    imgui.is_mouse_down(imgui.MouseButton_.middle)
                    or imgui.is_mouse_down(imgui.MouseButton_.right)
                    or (allow_left_pan and imgui.is_mouse_down(imgui.MouseButton_.left))
                )
                pan_btn_clicked = (
                    imgui.is_mouse_clicked(imgui.MouseButton_.middle)
                    or imgui.is_mouse_clicked(imgui.MouseButton_.right)
                    or (allow_left_pan and imgui.is_mouse_clicked(imgui.MouseButton_.left))
                )
                if hovered and pan_btn_clicked:
                    mp = imgui.get_mouse_pos()
                    self._panning = True
                    self._pan_start_mouse = (mp.x, mp.y)
                    self._pan_start_offset = (self.pan_x, self.pan_y)
                if self._panning:
                    if pan_btn_down:
                        mp = imgui.get_mouse_pos()
                        self.pan_x = self._pan_start_offset[0] + (mp.x - self._pan_start_mouse[0])
                        self.pan_y = self._pan_start_offset[1] + (mp.y - self._pan_start_mouse[1])
                        ix, iy, dw, dh, _ = self._compute_image_rect(p0, avail)
                    else:
                        self._panning = False

                # Double-click middle/right resets view
                if hovered and imgui.is_mouse_double_clicked(imgui.MouseButton_.right):
                    self.reset_view()
                    ix, iy, dw, dh, _ = self._compute_image_rect(p0, avail)

                # Draw image clipped cleanly to child canvas
                dl.push_clip_rect(p0, ImVec2(p0.x + avail.x, p0.y + avail.y), True)
                dl.add_image(
                    imgui.ImTextureRef(self._tex.tex_id),
                    ImVec2(ix, iy),
                    ImVec2(ix + dw, iy + dh),
                )
                # Top-layer overlay callback (boxes, keypoints, prompts, crosshairs)
                if on_overlay is not None:
                    on_overlay(dl, ix, iy, dw, dh, hovered)
                dl.pop_clip_rect()
            else:
                tsz = imgui.calc_text_size(self.placeholder)
                tx = p0.x + max(0.0, (avail.x - tsz.x) * 0.5)
                ty = p0.y + max(0.0, (avail.y - tsz.y) * 0.5)
                dl.add_text(ImVec2(tx, ty), u32(th.text_muted), self.placeholder)
        imgui.end_child()
        imgui.pop_style_color()

    def render_popout_modal(
        self,
        *,
        allow_left_pan: bool = True,
        hint_text: str = "滚轮缩放 | 右键/中键拖动平移",
        on_overlay: Callable[[Any, float, float, float, float, bool], None] | None = None,
        footer_fn: Callable[[], None] | None = None,
    ) -> None:
        """Render the large popout modal when triggered by the '大图弹窗' button."""
        popup_id = f"{self.title}###popout_{self.id}"
        if self._popout_open_req:
            imgui.open_popup(popup_id)
            self._popout_open_req = False

        vp = imgui.get_main_viewport()
        mw = max(640.0, min(vp.size.x * 0.88, 1320.0))
        mh = max(480.0, min(vp.size.y * 0.86, 880.0))
        center_next_modal((mw, mh))
        imgui.set_next_window_size(ImVec2(mw, mh), imgui.Cond_.appearing)

        opened, keep_open = imgui.begin_popup_modal(
            popup_id,
            True,
            imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse,
        )
        if opened:
            self.render_toolbar(show_popout_btn=False, hint_text=hint_text)
            imgui.same_line()
            iw, ih = self.image_size
            imgui.text_colored(current_theme().text_muted, f"({iw}×{ih})")

            footer_h = 96.0 if footer_fn is not None else 36.0
            canvas_h = max(240.0, imgui.get_content_region_avail().y - footer_h)
            self.render_canvas(
                width=0.0,
                height=canvas_h,
                child_suffix="_modal",
                allow_left_pan=allow_left_pan,
                on_overlay=on_overlay,
            )

            if footer_fn is not None:
                imgui.spacing()
                footer_fn()

            imgui.spacing()
            if imgui.button("完成并关闭 (Esc)", ImVec2(150.0, 0.0)) or imgui.is_key_pressed(imgui.Key.escape):
                imgui.close_current_popup()
            imgui.end_popup()
        elif not keep_open:
            pass
