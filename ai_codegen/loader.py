"""Dynamic hot-loader and persistence for per-model custom UI scripts in model_uis/."""

from __future__ import annotations

import importlib.util
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

from core.introspect import ModelSpec
from core.registry import ModelEntry
from ui_sdk.base import ModelUI


@dataclass
class LoadedUIResult:
    ok: bool
    ui: ModelUI | None = None
    source_path: str = ""
    code: str = ""
    error: str = ""


def save_custom_ui(entry: ModelEntry, code: str) -> Path:
    p = entry.ui_script_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(code.rstrip() + "\n", encoding="utf-8", newline="\n")
    return p


def delete_custom_ui(entry: ModelEntry) -> bool:
    p = entry.ui_script_path
    if p.is_file():
        p.unlink()
        return True
    return False


def load_custom_ui(entry: ModelEntry, spec: ModelSpec) -> LoadedUIResult:
    """Dynamically load and instantiate the ModelUI subclass from model_uis/<key>.py."""
    p = entry.ui_script_path
    if not p.is_file():
        return LoadedUIResult(ok=False, source_path=str(p), error="未找到专属 UI 脚本")

    code = p.read_text(encoding="utf-8", errors="replace")
    mod_name = f"ai_onnx_studio_user_ui_{entry.key}_{abs(hash(code)) % 1000000}"

    try:
        mod_spec = importlib.util.spec_from_file_location(mod_name, str(p))
        if mod_spec is None or mod_spec.loader is None:
            return LoadedUIResult(ok=False, source_path=str(p), code=code, error="无法创建动态模块加载器")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_name] = module
        mod_spec.loader.exec_module(module)

        ui_cls: type[ModelUI] | None = None
        for obj in vars(module).values():
            if isinstance(obj, type) and issubclass(obj, ModelUI) and obj is not ModelUI:
                ui_cls = obj
                break

        if ui_cls is None:
            return LoadedUIResult(
                ok=False,
                source_path=str(p),
                code=code,
                error="脚本中未找到有效的 ModelUI 子类",
            )

        instance = ui_cls(spec=spec)
        instance.ensure_built()
        return LoadedUIResult(ok=True, ui=instance, source_path=str(p), code=code)
    except Exception:
        return LoadedUIResult(
            ok=False,
            source_path=str(p),
            code=code,
            error=traceback.format_exc(),
        )
    finally:
        sys.modules.pop(mod_name, None)
