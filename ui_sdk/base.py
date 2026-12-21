"""Declarative AI Model UI SDK base classes and concise LLM documentation."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from core.introspect import ModelSpec


class InferenceCancelled(Exception):
    """Raised cleanly when the user clicks the Cancel button during a long-running model loop."""


@dataclass
class RunContext:
    """Runtime context passed into ModelUI.run(ctx, inputs) on a background thread."""

    model_key: str
    model_name: str
    model_path: str
    model_dir: str
    spec: ModelSpec
    ort_session: Any = None
    active_providers: list[str] = field(default_factory=list)
    _state: dict[str, Any] = field(default_factory=dict)
    _cancel_event: threading.Event | None = None
    _progress_cb: Callable[[float, str], None] | None = None

    @property
    def is_cancelled(self) -> bool:
        return bool(self._cancel_event is not None and self._cancel_event.is_set())

    def check_cancelled(self) -> None:
        if self.is_cancelled:
            raise InferenceCancelled("用户已取消推理")

    def report_progress(self, fraction: float, message: str = "") -> None:
        """Report live progress (0.0 .. 1.0) and optional status text from background thread."""
        if self._progress_cb is not None:
            self._progress_cb(max(0.0, min(1.0, float(fraction))), str(message))

    def path_in_dir(self, filename: str) -> str:
        """Resolve a companion file (e.g. tokens.txt, config.json) in the model directory."""
        return os.path.join(self.model_dir, filename)

    def get_cache(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def set_cache(self, key: str, value: Any) -> None:
        self._state[key] = value

    def get_model(self, model_key: str) -> Any:
        """Fetch another registered ModelEntry from the local registry (for multi-model pipelines)."""
        from core.registry import get_registry
        return get_registry().get(model_key)

    def get_session(self, model_key: str, provider_mode: str | None = None) -> Any:
        """Load or reuse an ONNX Runtime InferenceSession for another registered model."""
        entry = self.get_model(model_key)
        if entry is None or not entry.exists or entry.is_pipeline:
            raise FileNotFoundError(f"未找到可用本地模型: {model_key}")
        from core.runtime import get_runtime_manager
        sess, _ = get_runtime_manager().get_session(entry.model_path, provider_mode=provider_mode)
        return sess


class InputWidget:
    """Base class for all declarative input widgets."""

    def __init__(self, key: str, label: str = "", tooltip: str = "") -> None:
        self.key = key
        self.label = label or key
        self.tooltip = tooltip

    def render(self) -> bool:
        """Render the widget in ImGui. Returns True if value changed."""
        raise NotImplementedError

    def get_value(self) -> Any:
        raise NotImplementedError

    def set_value(self, value: Any) -> None:
        raise NotImplementedError

    def get_preset_state(self) -> Any:
        """Return a JSON-serializable snapshot of this widget's setting (override for media widgets)."""
        val = self.get_value()
        if isinstance(val, (str, int, float, bool)) or val is None:
            return val
        return None

    def apply_preset_state(self, state: Any) -> None:
        """Restore widget state from a saved preset snapshot."""
        if state is not None:
            self.set_value(state)

    def dispose(self) -> None:
        """Release any GPU textures or native resources."""


class OutputWidget:
    """Base class for all declarative output visualization widgets."""

    def __init__(self, key: str, label: str = "") -> None:
        self.key = key
        self.label = label or key
        self._has_data: bool = False

    def set_data(self, data: Any) -> None:
        raise NotImplementedError

    def clear(self) -> None:
        self._has_data = False

    def render(self) -> None:
        raise NotImplementedError

    def dispose(self) -> None:
        """Release any GPU textures or native resources."""


class ModelUI:
    """Base class for auto-generated and custom LLM-generated model UIs.

    Subclasses implement:
      - build_inputs(self) -> list[InputWidget]
      - build_outputs(self) -> list[OutputWidget]
      - run(self, ctx: RunContext, inputs: dict[str, Any]) -> dict[str, Any]
    """

    title: str = ""
    description: str = ""
    # Optional: set False if the model uses a non-ORT backend (e.g. sherpa_onnx, cv2)
    needs_ort_session: bool = True

    def __init__(self, spec: ModelSpec | None = None) -> None:
        self.spec = spec
        self._inputs: list[InputWidget] = []
        self._outputs: list[OutputWidget] = []
        self._built: bool = False

    def ensure_built(self) -> None:
        if not self._built:
            self._inputs = list(self.build_inputs() or [])
            self._outputs = list(self.build_outputs() or [])
            # Auto-link DetectionOverlay with TableOutput so multi-select rows filter drawn boxes live
            from .outputs import DetectionOverlay, TableOutput
            det_w = next((w for w in self._outputs if isinstance(w, DetectionOverlay)), None)
            tbl_w = next((w for w in self._outputs if isinstance(w, TableOutput)), None)
            if det_w is not None and tbl_w is not None:
                tbl_w.enable_checkable(on_selection_change=det_w.set_selected_indices)
            self._built = True

    @property
    def inputs(self) -> list[InputWidget]:
        self.ensure_built()
        return self._inputs

    @property
    def outputs(self) -> list[OutputWidget]:
        self.ensure_built()
        return self._outputs

    def build_inputs(self) -> list[InputWidget]:
        return []

    def build_outputs(self) -> list[OutputWidget]:
        return []

    def collect_input_values(self) -> dict[str, Any]:
        return {w.key: w.get_value() for w in self.inputs}

    def export_preset_state(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for w in self.inputs:
            try:
                st = w.get_preset_state()
                if st is not None:
                    out[w.key] = st
            except Exception:
                pass
        return out

    def apply_preset_state(self, state: dict[str, Any]) -> int:
        if not isinstance(state, dict):
            return 0
        applied = 0
        for w in self.inputs:
            if w.key in state:
                try:
                    w.apply_preset_state(state[w.key])
                    applied += 1
                except Exception:
                    pass
        return applied

    def apply_output_values(self, results: dict[str, Any]) -> None:
        if not isinstance(results, dict):
            return
        for w in self.outputs:
            if w.key in results:
                w.set_data(results[w.key])

    def clear_outputs(self) -> None:
        for w in self.outputs:
            w.clear()

    def run(self, ctx: RunContext, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run inference in a background thread. Return a dict keyed by OutputWidget keys."""
        raise NotImplementedError("ModelUI subclass must implement run(self, ctx, inputs)")

    def dispose(self) -> None:
        for w in self._inputs:
            try:
                w.dispose()
            except Exception:
                pass
        for w in self._outputs:
            try:
                w.dispose()
            except Exception:
                pass


# Concise, self-contained API reference injected into LLM prompts (~2 KB)
SDK_LLM_DOCS = """## `ui_sdk` 声明式 UI 库使用说明

请编写一个继承自 `ModelUI` 的类（类名建议为 `CustomModelUI`），只需实现 `build_inputs()`、`build_outputs()` 和 `run(self, ctx, inputs)`。
**严格规范**：
1. 不要直接调用底层 `imgui.*` API，仅使用下方提供的声明式组件。
2. `run(self, ctx, inputs)` 会自动在后台线程执行，请直接写同步推理代码并返回一个 `dict`，其 key 与 `build_outputs()` 中定义的组件 key 对应。
3. `ctx` 提供：`ctx.ort_session`（`onnxruntime.InferenceSession`，若类属性 `needs_ort_session = False` 则为 `None`）、`ctx.model_path`、`ctx.model_dir`、`ctx.path_in_dir("文件名")`、`ctx.spec`、`ctx.get_cache(k)` / `ctx.set_cache(k, v)`、多模型接口 `ctx.get_model(key)` / `ctx.get_session(key)`，以及长循环进度与取消接口 `ctx.report_progress(0.0~1.0, "说明")`、`ctx.is_cancelled` / `ctx.check_cancelled()`。
4. 数值调节控件请优先使用 `SteppedSlider` 或 `NumberInput`（内置滑块+精确输入框+键盘方向键步进，对鼠标友好）。
5. **标签与悬停提示规范（重要）**：输入组件采用「左标签 + 右控件」同行排版，因此每个组件的 `label` 必须**简短精炼（2~8 个字）**，不要把括号补充说明塞进 `label`；所有详细解释、参数建议或操作说明请一律写在 `tooltip="..."` 参数中，供用户鼠标悬停时查看。

### 可用输入组件 (`from ui_sdk import ...`，全部支持 `tooltip=""` 悬停提示)
- `ImageInput(key, label="", allow_camera=True, tooltip="")` -> 返回 `np.ndarray` (H, W, 3) uint8 **RGB**，未选图时为 `None`
- `ImageBoxInput(key, label="", tooltip="")` -> 返回 `{"image": rgb_ndarray | None, "box": (x, y, w, h), "norm_box": (nx, ny, nw, nh)}`
- `ImageMaskPaintInput(key, label="", tooltip="")` -> 交互式画笔涂抹遮罩（支持缩放/平移/大图弹窗/自动提取浅色半透明水印 Mask），返回 `{"image": rgb_ndarray | None, "mask": uint8_2d_0_or_255 | None}`
- `ImagePointInput(key, label="", tooltip="")` -> 返回 `{"image": rgb_ndarray | None, "points": [(x, y, label_int), ...]}`（label_int: 1=前景, 0=背景）
- `VideoFrameInput(key, label="", enable_range=True, enable_box=False, allow_image=True, tooltip="")` -> 支持视频文件选帧/选处理片段、也兼容静态图片，返回 `{"frame": rgb_ndarray | None, "is_video": bool, "frame_idx": int, "start_frame": int, "end_frame": int, "fps": float, "path": str, "total_frames": int, "box": (x,y,w,h), "norm_box": (nx,ny,nw,nh)}`
- `AudioInput(key, label="", sample_rate=16000, tooltip="")` -> 返回 `{"samples": float32_1d | None, "sample_rate": int, "path": str}`（支持音视频文件导入、麦克风录音与波形局部框选）
- `TextInput(key, label="", default="", hint="", tooltip="")` -> 返回 `str`
- `MultilineTextInput(key, label="", default="", hint="", height=100.0, tooltip="")` -> 返回 `str`
- `SteppedSlider(key, label="", min_val=0.0, max_val=1.0, default=0.5, step=0.05, is_int=False, fmt="%.2f", tooltip="")` -> 返回 `float` 或 `int`
- `NumberInput(key, label="", default=0.0, min_val=None, max_val=None, step=1.0, is_int=False, tooltip="")` -> 返回 `float` 或 `int`
- `Checkbox(key, label="", default=False, tooltip="")` -> 返回 `bool`
- `Select(key, label="", options=["a", "b"], default=0, tooltip="")` -> 返回选中的字符串 `str`
- `FileInput(key, label="", mode="file", filters=None, tooltip="")` -> 返回文件路径 `str`
- `ModelPicker(key, label="", default_key="", filter_task="", tooltip="")` -> 从本地模型库选择一个模型，返回其 `model_key: str`（用于多模型管线）
- `RawTensorInput(key, label="", shape=[1, 3, 224, 224], dtype="float32", tooltip="")` -> 返回 `np.ndarray`

### 可用输出组件 (`from ui_sdk import ...`)
- `ImageOutput(key, label="")` -> 接收 `rgb_ndarray` (H,W,3 uint8) 或 `(原图_rgb, 结果图_rgb)` 元组（支持缩放/平移/大图弹窗/对比与保存 PNG）
- `VideoOutput(key, label="")` -> 接收 `(frames_rgb_list, fps)` 元组或单帧 `rgb_ndarray`，支持视频播放/暂停、键盘逐帧查看、大图弹窗与导出 MP4
- `DetectionOverlay(key, label="")` -> 接收 `(rgb_ndarray, detections)`，其中 `detections` 为列表，每项为 `{"box": (x1, y1, x2, y2), "label": "face", "score": 0.95, "keypoints": [(kx, ky), ...]}`（`keypoints` 可选）
- `MaskOverlay(key, label="")` -> 接收 `(rgb_ndarray, mask_2d_float_0_to_1)`，自动支持叠加/透明抠图/热力图/原图切换
- `TopKBarOutput(key, label="")` -> 接收 `[(label_str, prob_float_0_to_1), ...]`
- `TextOutput(key, label="")` -> 接收 `str`
- `TranscriptOutput(key, label="")` -> 自动换行的多人对话/语音识别纪要，支持点击任意一段自动播放对应音频；接收 `{"segments": [{"speaker": str, "start": float, "end": float, "rel_start": float, "rel_end": float, "text": str}, ...], "samples": float32_1d, "sample_rate": int}`
- `SubtitleOutput(key, label="")` -> 接收 `[{"start": float_sec, "end": float_sec, "text": str}, ...]`
- `AudioOutput(key, label="")` -> 接收 `(samples_float32_1d, sample_rate_int)`
- `TableOutput(key, label="")` -> 接收 `list[dict]`
- `JsonOutput(key, label="")` -> 接收任意可 JSON 序列化的 `dict` / `list`
- `TensorStatsOutput(key, label="")` -> 接收 `dict[str, np.ndarray]` 或单个 `np.ndarray`

### 最小完整范例
```python
import cv2
import numpy as np
from ui_sdk import ModelUI, ImageInput, SteppedSlider, DetectionOverlay, TableOutput

class CustomModelUI(ModelUI):
    title = "示例检测界面"
    description = "展示如何声明输入、后台推理并输出检测框"

    def build_inputs(self):
        return [
            ImageInput("image", label="输入图片", tooltip="选择本地图片、Ctrl+V 粘贴剪贴板或摄像头抓拍"),
            SteppedSlider("conf", label="置信度阈值", min_val=0.1, max_val=0.95, default=0.5, step=0.05, tooltip="低于此置信度的检测框将被过滤"),
        ]

    def build_outputs(self):
        return [
            DetectionOverlay("vis", label="检测可视化"),
            TableOutput("rows", label="检测列表"),
        ]

    def run(self, ctx, inputs):
        img = inputs["image"]
        if img is None:
            raise ValueError("请先选择或粘贴一张输入图片")
        # 预处理 -> ctx.ort_session.run(...) -> 后处理
        dets = [{"box": (10, 10, 120, 120), "label": "obj", "score": 0.92}]
        rows = [{"类别": d["label"], "置信度": f"{d['score']:.2%}"} for d in dets]
        return {"vis": (img, dets), "rows": rows}
```
"""
