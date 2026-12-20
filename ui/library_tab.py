"""Local Model Library tab: manage, import, scan, and launch ONNX models."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from imgui_bundle import imgui
from imgui_kit import (
    Column,
    DataTable,
    accent_button,
    current_dialogs,
    current_theme,
    danger_button,
    open_in_explorer,
    teal_button,
)

from core import ModelEntry, get_config, get_registry

if TYPE_CHECKING:
    from .app import AIOnnxStudioApp


class LibraryTab:
    def __init__(self, app: "AIOnnxStudioApp") -> None:
        self.app = app
        self._selected: ModelEntry | None = None
        self._table = DataTable[ModelEntry](
            "##lib_table",
            [
                Column("name", "模型名称", lambda r: r.name, stretch=True),
                Column("key", "模型 Key", lambda r: r.key, width=150.0),
                Column("task", "任务类型", lambda r: r.task or "-", width=130.0),
                Column("ui", "界面类型", lambda r: "专属 UI" if r.has_custom_ui else "自动 UI", width=85.0),
                Column("size", "大小", lambda r: f"{r.size_mb:.1f} MB", width=85.0, align="right", sort_key=lambda r: r.size_mb),
                Column("src", "来源", lambda r: r.source, width=90.0),
                Column("status", "状态", lambda r: "可用" if r.exists else "文件缺失", width=75.0),
            ],
            row_key=lambda r: r.key,
            searchable=True,
            search_hint="按名称 / Key / 任务筛选本地模型...",
            empty_text="暂无本地模型，可点击上方「导入本地 .onnx」或前往「模型探索 (HF)」下载",
            on_select=self._on_select,
            on_double_click=self._on_activate,
            context_menu=self._render_context_menu,
        )

    def _on_select(self, rows: list[ModelEntry]) -> None:
        self._selected = rows[0] if rows else None

    def _on_activate(self, entry: ModelEntry) -> None:
        if not entry.exists:
            self.app.toast(f"模型文件不存在: {entry.model_path}", "err")
            return
        self.app.open_model_in_playground(entry)

    def _render_context_menu(self, entry: ModelEntry, _all: list[ModelEntry]) -> None:
        if imgui.menu_item("在游乐场中加载", "", False)[0]:
            self._on_activate(entry)
        if imgui.menu_item("打开模型所在文件夹", "", False)[0]:
            open_in_explorer(entry.model_dir)
        if entry.has_custom_ui and imgui.menu_item("定位专属 UI 脚本", "", False)[0]:
            open_in_explorer(str(entry.ui_script_path))
        imgui.separator()
        if imgui.menu_item("从列表中移除（不删除文件）", "", False)[0]:
            get_registry().remove(entry.key)
            if self._selected and self._selected.key == entry.key:
                self._selected = None
            self.app.toast(f"已移除记录: {entry.name}", "info")

    def _import_onnx_file(self, path: str) -> None:
        if not path or not os.path.isfile(path):
            return
        entry = get_registry().register(path, source="local")
        self.app.log(f"已导入本地模型: {entry.name} ({entry.model_path})", "ok")
        self.app.toast(f"已导入「{entry.name}」", "ok")

    def render(self) -> None:
        th = current_theme()
        with accent_button(th):
            if imgui.button("导入本地 .onnx 文件"):
                dialogs = current_dialogs()
                if dialogs is not None:
                    dialogs.open_file(
                        "选择本地 ONNX 模型文件",
                        filters=["ONNX Model", "*.onnx", "All Files", "*"],
                        callback=self._import_onnx_file,
                    )
        imgui.same_line()
        if imgui.button("扫描本地目录"):
            added = get_registry().scan_directories()
            self.app.toast(f"扫描完成，新增 {added} 个本地模型", "ok" if added else "info")
        imgui.same_line()
        if imgui.button("打开 models 目录"):
            open_in_explorer(str(get_config().models_root))
        imgui.same_line()
        if imgui.button("打开 model_uis 脚本目录"):
            open_in_explorer(str(get_config().model_uis_root))

        if self._selected is not None:
            imgui.same_line()
            with teal_button(th):
                if imgui.button(f"加载「{self._selected.name}」"):
                    self._on_activate(self._selected)

        imgui.spacing()
        models = get_registry().list_models()
        self._table.render(models, height=max(160.0, imgui.get_content_region_avail().y - 26.0))
        if self._selected is not None:
            imgui.text_colored(th.text_muted, f"路径: {self._selected.model_path}")
