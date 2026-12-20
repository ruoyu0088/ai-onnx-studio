"""Automatic UI generator for arbitrary ONNX models based on tensor introspection."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from core.introspect import ModelSpec, TensorSpec
from .base import InputWidget, ModelUI, OutputWidget, RunContext
from .inputs import Checkbox, ImageInput, RawTensorInput, Select, SteppedSlider
from .outputs import ImageOutput, TensorStatsOutput


class AutoModelUI(ModelUI):
    """Fallback UI auto-generated from any ONNX model's input/output specs."""

    title = "自动生成通用界面 (Auto-UI)"
    description = "根据 ONNX 张量元数据自动推断输入与输出控件，开箱即用。"

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self._image_inputs: dict[str, tuple[str, int, int, TensorSpec]] = {}

    def build_inputs(self) -> list[InputWidget]:
        widgets: list[InputWidget] = []
        self._image_inputs.clear()
        if self.spec is None:
            return widgets

        has_img = False
        for inp in self.spec.inputs:
            is_img, layout, h, w = inp.is_image_like()
            if is_img:
                has_img = True
                self._image_inputs[inp.name] = (layout, h, w, inp)
                widgets.append(ImageInput(inp.name, label=f"{inp.name} ({layout} {w}×{h})"))
            else:
                widgets.append(
                    RawTensorInput(
                        inp.name,
                        label=inp.name,
                        shape=inp.concrete_shape(default_dynamic=16),
                        dtype=inp.short_dtype,
                    )
                )

        if has_img:
            widgets.extend([
                Select("__color_order", label="通道顺序", options=["RGB", "BGR"], default=0),
                Select(
                    "__norm_mode",
                    label="像素归一化",
                    options=["0 ~ 1 (/255)", "ImageNet (mean/std)", "-1 ~ 1", "原始 0 ~ 255"],
                    default=0,
                ),
                Checkbox("__keep_aspect", label="等比缩放补边 (Letterbox)", default=False),
            ])
        return widgets

    def build_outputs(self) -> list[OutputWidget]:
        outs: list[OutputWidget] = [TensorStatsOutput("__stats", label="输出张量统计")]
        if self.spec is not None:
            for out in self.spec.outputs:
                is_img, _layout, _h, _w = out.is_image_like()
                if is_img or out.rank == 3:
                    outs.insert(0, ImageOutput(f"__img_{out.name}", label=f"可视化输出: {out.name}"))
        return outs

    def _preprocess_image(
        self,
        rgb: np.ndarray,
        layout: str,
        target_h: int,
        target_w: int,
        dtype: str,
        color_order: str,
        norm_mode: str,
        keep_aspect: bool,
    ) -> np.ndarray:
        img = rgb
        if color_order == "BGR":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        if keep_aspect:
            ih, iw = img.shape[:2]
            sc = min(target_w / iw, target_h / ih)
            nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            dy, dx = (target_h - nh) // 2, (target_w - nw) // 2
            canvas[dy : dy + nh, dx : dx + nw] = resized
            img = canvas
        else:
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        arr = img.astype(np.float32)
        if norm_mode == "0 ~ 1 (/255)":
            arr = arr / 255.0
        elif norm_mode == "ImageNet (mean/std)":
            arr = arr / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
        elif norm_mode == "-1 ~ 1":
            arr = (arr / 127.5) - 1.0

        if layout == "NCHW":
            arr = np.transpose(arr, (2, 0, 1))
        arr = np.expand_dims(arr, axis=0)

        if dtype == "float16":
            return arr.astype(np.float16)
        if dtype == "uint8":
            return np.clip(arr, 0, 255).astype(np.uint8)
        return arr.astype(np.float32)

    def run(self, ctx: RunContext, inputs: dict[str, Any]) -> dict[str, Any]:
        if ctx.ort_session is None:
            raise RuntimeError("ONNX Runtime 会话未初始化")

        feed: dict[str, np.ndarray] = {}
        color_order = str(inputs.get("__color_order", "RGB"))
        norm_mode = str(inputs.get("__norm_mode", "0 ~ 1 (/255)"))
        keep_aspect = bool(inputs.get("__keep_aspect", False))

        for inp in ctx.spec.inputs:
            if inp.name in self._image_inputs:
                layout, h, w, spec = self._image_inputs[inp.name]
                rgb = inputs.get(inp.name)
                if rgb is None:
                    raise ValueError(f"请先为输入 '{inp.name}' 选择或粘贴一张图片")
                feed[inp.name] = self._preprocess_image(
                    rgb, layout, h, w, spec.short_dtype, color_order, norm_mode, keep_aspect
                )
            else:
                feed[inp.name] = inputs[inp.name]

        raw_outs = ctx.ort_session.run(None, feed)
        out_map: dict[str, np.ndarray] = {}
        results: dict[str, Any] = {}
        for spec_out, arr in zip(ctx.spec.outputs, raw_outs):
            np_arr = np.asarray(arr)
            out_map[spec_out.name] = np_arr
            img_key = f"__img_{spec_out.name}"
            if any(w.key == img_key for w in self.outputs):
                vis = np_arr[0] if np_arr.ndim == 4 else np_arr
                if vis.ndim == 3 and vis.shape[0] in (1, 3, 4) and vis.shape[2] not in (1, 3, 4):
                    vis = np.transpose(vis, (1, 2, 0))
                if vis.ndim == 3 and vis.shape[2] == 1:
                    vis = vis[:, :, 0]
                results[img_key] = vis

        results["__stats"] = out_map
        return results
