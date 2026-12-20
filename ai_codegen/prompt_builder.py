"""Structured prompt builder for ChatGPT / DeepSeek / Claude Model UI generation."""

from __future__ import annotations

import importlib.util

from core.introspect import ModelSpec
from core.registry import ModelEntry
from ui_sdk.base import SDK_LLM_DOCS

_CHECK_PKGS = [
    "numpy",
    "cv2",
    "PIL",
    "onnxruntime",
    "sherpa_onnx",
    "sounddevice",
    "scipy",
    "tokenizers",
]


def _installed_packages_line() -> str:
    avail = [p for p in _CHECK_PKGS if importlib.util.find_spec(p) is not None]
    return ", ".join(f"`{p}`" for p in avail)


def build_generation_prompt(
    entry: ModelEntry,
    spec: ModelSpec,
    user_requirement: str = "",
    current_code: str = "",
) -> str:
    """Build a self-contained prompt ready to paste into ChatGPT / DeepSeek / Claude."""
    parts: list[str] = [
        "你是一位精通 ONNX 模型推理、计算机视觉/语音/NLP 前后处理和 Python 的工程师。",
        "请为下面这个本地 ONNX 模型编写一份专属交互 UI 脚本，供我的桌面程序 **AI ONNX Studio** 动态加载运行。",
        "",
        SDK_LLM_DOCS.strip(),
        "",
        "## 当前环境已安装的 Python 库",
        f"可直接导入使用：{_installed_packages_line()}（请勿导入未安装的第三方库）。",
        "",
        "## 目标 ONNX 模型信息",
        f"- **模型名称**: {entry.name} (`{entry.key}`)",
    ]
    if entry.repo_id:
        parts.append(f"- **Hugging Face 仓库**: `{entry.repo_id}`")
    if entry.task:
        parts.append(f"- **任务类型**: `{entry.task}`")
    if entry.description:
        parts.append(f"- **模型说明**: {entry.description}")
    if entry.is_pipeline and entry.required_models:
        from core.registry import get_registry
        from core.runtime import get_runtime_manager
        reg = get_registry()
        rt = get_runtime_manager()
        parts.append("\n### 管线关联子模型规格")
        for mk in entry.required_models:
            sub = reg.get(mk)
            if sub is not None and sub.exists:
                parts.append(f"\n#### 子模型 `{sub.key}` ({sub.name})")
                parts.append(rt.get_spec(sub.model_path).to_markdown_summary())
            else:
                parts.append(f"- `{mk}` (尚未下载)")
    else:
        parts.append(spec.to_markdown_summary())

    if current_code.strip():
        parts.extend([
            "",
            "## 当前已有 UI 代码（请在此基础上修改或优化）",
            "```python",
            current_code.strip(),
            "```",
        ])

    req = user_requirement.strip() or (
        "请为该模型设计最直观好用的输入和输出可视化界面，补全正确的预处理与后处理逻辑，"
        "并在常见参数上提供带合理默认值与步长的 SteppedSlider。"
    )
    parts.extend([
        "",
        "## 我的具体需求",
        req,
        "",
        "## 输出格式要求",
        "- 请只输出**一个完整的 ```python ... ``` 代码块**，包含所有 import 与继承自 `ModelUI` 的类。",
        "- 所有输入组件的 `label` 保持简短（2~8 个字），详细说明与取值建议请写在 `tooltip=\"...\"` 参数中。",
        "- 代码需对空输入（如未选择图片/音频）抛出清晰的中文 `ValueError` 提示。",
        "- 禁止在代码中直接调用 `imgui.*`，严格使用 `ui_sdk` 提供的声明式组件。",
    ])
    return "\n".join(parts)


def build_fix_prompt(
    entry: ModelEntry,
    spec: ModelSpec,
    current_code: str,
    error_traceback: str,
) -> str:
    """Build a concise repair prompt when a custom UI script fails to load or run."""
    parts = [
        f"我把你生成的 `{entry.name}` ONNX 专属 UI 脚本加载运行后出现了报错，请帮我修复并重新输出完整代码。",
        "",
        "## 模型张量规格",
        spec.to_markdown_summary(),
        "",
        "## 当前报错信息",
        "```text",
        error_traceback.strip()[-2400:],
        "```",
        "",
        "## 当前代码",
        "```python",
        current_code.strip(),
        "```",
        "",
        "请直接给出修复后的**完整 ```python ... ``` 代码块**，保持使用 `ui_sdk` 声明式组件。",
    ]
    return "\n".join(parts)
