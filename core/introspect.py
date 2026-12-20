"""ONNX model introspection: extract tensor shapes, dtypes, metadata, and sibling files."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TensorSpec:
    name: str
    shape: list[int | str]
    dtype: str  # e.g. "tensor(float)", "tensor(int64)"

    @property
    def short_dtype(self) -> str:
        s = self.dtype
        if s.startswith("tensor(") and s.endswith(")"):
            return s[7:-1]
        return s

    @property
    def shape_str(self) -> str:
        return "[" + ", ".join(str(d) for d in self.shape) + "]"

    @property
    def rank(self) -> int:
        return len(self.shape)

    def is_image_like(self) -> tuple[bool, str, int, int]:
        """Returns (is_image, layout 'NCHW'|'NHWC'|'', height, width)."""
        if len(self.shape) != 4:
            return False, "", 0, 0
        # NCHW: [B, 3 or 1, H, W]
        c_nchw = self.shape[1]
        c_nhwc = self.shape[3]
        if c_nchw in (1, 3, 4):
            h = self.shape[2] if isinstance(self.shape[2], int) and self.shape[2] > 0 else 224
            w = self.shape[3] if isinstance(self.shape[3], int) and self.shape[3] > 0 else 224
            return True, "NCHW", int(h), int(w)
        if c_nhwc in (1, 3, 4):
            h = self.shape[1] if isinstance(self.shape[1], int) and self.shape[1] > 0 else 224
            w = self.shape[2] if isinstance(self.shape[2], int) and self.shape[2] > 0 else 224
            return True, "NHWC", int(h), int(w)
        return False, "", 0, 0

    def concrete_shape(self, default_dynamic: int = 1) -> list[int]:
        out: list[int] = []
        for idx, d in enumerate(self.shape):
            if isinstance(d, int) and d > 0:
                out.append(d)
            else:
                out.append(1 if idx == 0 else default_dynamic)
        return out


@dataclass
class ModelSpec:
    model_path: str
    file_size_bytes: int = 0
    inputs: list[TensorSpec] = field(default_factory=list)
    outputs: list[TensorSpec] = field(default_factory=list)
    producer_name: str = ""
    graph_name: str = ""
    description: str = ""
    domain: str = ""
    version: int = 0
    custom_metadata: dict[str, str] = field(default_factory=dict)
    sibling_files: list[str] = field(default_factory=list)
    readme_excerpt: str = ""
    active_providers: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024.0 * 1024.0)

    def to_markdown_summary(self) -> str:
        """Compact Markdown summary suitable for pasting into LLM prompts."""
        lines = [
            f"- **模型文件**: `{os.path.basename(self.model_path)}` ({self.file_size_mb:.2f} MB)",
            f"- **所在目录**: `{os.path.dirname(self.model_path)}`",
        ]
        if self.producer_name or self.graph_name:
            lines.append(f"- **Producer / Graph**: `{self.producer_name}` / `{self.graph_name}`")
        if self.description:
            lines.append(f"- **模型描述**: {self.description[:300]}")
        if self.sibling_files:
            lines.append(f"- **同目录辅助文件**: {', '.join(f'`{f}`' for f in self.sibling_files[:20])}")

        lines.append("\n### 输入张量 (Inputs)")
        if self.inputs:
            for t in self.inputs:
                lines.append(f"- `{t.name}`: `{t.short_dtype}{t.shape_str}`")
        else:
            lines.append("- (无)")

        lines.append("\n### 输出张量 (Outputs)")
        if self.outputs:
            for t in self.outputs:
                lines.append(f"- `{t.name}`: `{t.short_dtype}{t.shape_str}`")
        else:
            lines.append("- (无)")

        if self.custom_metadata:
            lines.append("\n### Custom Metadata")
            for k, v in list(self.custom_metadata.items())[:12]:
                val_s = str(v).replace("\n", " ")
                if len(val_s) > 160:
                    val_s = val_s[:160] + "..."
                lines.append(f"- `{k}`: {val_s}")

        if self.readme_excerpt.strip():
            lines.append("\n### README 摘要")
            lines.append(self.readme_excerpt.strip()[:1200])

        return "\n".join(lines)


def _normalize_shape(raw_shape: Any) -> list[int | str]:
    out: list[int | str] = []
    for dim in raw_shape or []:
        if isinstance(dim, int):
            out.append(dim)
        elif dim is None:
            out.append("?")
        else:
            out.append(str(dim))
    return out


def inspect_onnx_model(model_path: str, session: Any = None) -> ModelSpec:
    """Inspect an ONNX file using an existing InferenceSession or a lightweight CPU session."""
    p = Path(model_path)
    spec = ModelSpec(model_path=str(p))
    if not p.is_file():
        spec.error = f"模型文件不存在: {model_path}"
        return spec

    spec.file_size_bytes = p.stat().st_size
    parent = p.parent
    try:
        siblings = sorted(
            f.name for f in parent.iterdir()
            if f.is_file() and f.name != p.name
        )
        spec.sibling_files = siblings
        for cand in ("README.md", "readme.md", "MODEL_CARD.md"):
            rp = parent / cand
            if rp.is_file():
                try:
                    spec.readme_excerpt = rp.read_text(encoding="utf-8", errors="ignore")[:1600]
                except Exception:
                    pass
                break
    except Exception:
        pass

    own_sess = session
    if own_sess is None:
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            own_sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as exc:
            spec.error = f"无法加载 ONNX 模型元信息: {exc}"
            return spec

    try:
        spec.inputs = [
            TensorSpec(name=i.name, shape=_normalize_shape(i.shape), dtype=str(i.type))
            for i in own_sess.get_inputs()
        ]
        spec.outputs = [
            TensorSpec(name=o.name, shape=_normalize_shape(o.shape), dtype=str(o.type))
            for o in own_sess.get_outputs()
        ]
        meta = own_sess.get_modelmeta()
        spec.producer_name = str(getattr(meta, "producer_name", "") or "")
        spec.graph_name = str(getattr(meta, "graph_name", "") or "")
        spec.description = str(getattr(meta, "description", "") or "")
        spec.domain = str(getattr(meta, "domain", "") or "")
        spec.version = int(getattr(meta, "version", 0) or 0)
        custom = getattr(meta, "custom_metadata_map", None) or {}
        spec.custom_metadata = {str(k): str(v) for k, v in custom.items()}
        spec.active_providers = list(own_sess.get_providers())
    except Exception as exc:
        spec.error = f"读取模型元数据失败: {exc}"
    return spec
