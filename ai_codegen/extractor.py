"""Extract Python code from LLM Markdown replies and validate via AST."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass
class ExtractionResult:
    ok: bool
    code: str = ""
    class_name: str = ""
    error: str = ""
    warnings: list[str] | None = None


_FENCED_PY = re.compile(r"```(?:python|py)\s*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)
_FENCED_ANY = re.compile(r"```\s*\r?\n(.*?)```", re.DOTALL)


def extract_python_code(raw_text: str) -> str:
    """Extract the most likely Python code block from an LLM reply (or raw Python)."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    matches = _FENCED_PY.findall(text)
    if not matches:
        matches = _FENCED_ANY.findall(text)

    if matches:
        # Prefer the block that defines a ModelUI subclass; otherwise take the longest block
        for m in matches:
            if "ModelUI" in m and "class " in m:
                return m.strip()
        return max(matches, key=len).strip()

    return text


def extract_and_validate_code(raw_text: str) -> ExtractionResult:
    """Extract Python code and verify syntax + ModelUI subclass presence."""
    code = extract_python_code(raw_text)
    if not code:
        return ExtractionResult(ok=False, error="未检测到可提取的 Python 代码，请粘贴包含代码块的完整回复。")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ExtractionResult(
            ok=False,
            code=code,
            error=f"Python 语法错误 (第 {exc.lineno} 行): {exc.msg}",
        )

    found_class = ""
    warnings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                base_name = ""
                if isinstance(base, ast.Name):
                    base_name = base.id
                elif isinstance(base, ast.Attribute):
                    base_name = base.attr
                if base_name == "ModelUI":
                    found_class = node.name
                    break
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            if "imgui_bundle" in mod or mod == "imgui":
                warnings.append("检测到直接导入 imgui，建议仅使用 ui_sdk 声明式组件以避免布局冲突。")

    if not found_class:
        return ExtractionResult(
            ok=False,
            code=code,
            error="代码中未找到继承自 `ModelUI` 的类（例如 `class CustomModelUI(ModelUI):`）。",
            warnings=warnings,
        )

    return ExtractionResult(ok=True, code=code, class_name=found_class, warnings=warnings)
