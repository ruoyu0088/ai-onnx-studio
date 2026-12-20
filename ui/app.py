"""Main DesktopApp shell for AI ONNX Studio."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import imgui
from imgui_kit import (
    CommandItem,
    CommandPalette,
    DesktopApp,
    IconButton,
    LogConsole,
    ShortcutDialog,
    SplitPane,
    StatusBadge,
    StatusBar,
    TabControl,
    TabItem,
    Toolbar,
    ToolbarButton,
    ToolbarCombo,
)

from core import ModelEntry, get_config, get_registry, get_runtime_manager, save_config
from .benchmark_tab import BenchmarkTab
from .hub_tab import HubTab
from .library_tab import LibraryTab
from .playground_tab import PlaygroundTab


class AIOnnxStudioApp(DesktopApp):
    def __init__(self) -> None:
        cfg = get_config()
        assets_dir = Path(__file__).resolve().parent.parent / "assets"
        icon_png = assets_dir / "app_icon.png"
        icon_ico = assets_dir / "app_icon.ico"
        super().__init__(
            app_id="AIOnnxStudio.Desktop",
            title="AI ONNX Studio",
            window_title="AI ONNX Studio",
            size=(1320, 820),
            min_size=(920, 600),
            icon_path=str(icon_png) if icon_png.is_file() else "",
            ico_path=str(icon_ico) if icon_ico.is_file() else "",
            default_theme=cfg.ui.default_theme,
            show_theme_button=True,
            show_font_button=True,
        )

        self._rt = get_runtime_manager()
        self._provider_choices = self._rt.provider_choices()
        self._provider_idx = self._find_provider_idx(cfg.runtime.preferred_provider)

        self.console = LogConsole("##main_log", title="运行日志", show_filter=True)
        self.playground = PlaygroundTab(self)
        self.hub_tab = HubTab(self)
        self.library_tab = LibraryTab(self)
        self.benchmark_tab = BenchmarkTab(self)

        self.tabs = TabControl(
            "##main_tabs",
            [
                TabItem("playground", "模型游乐场", self.playground.render),
                TabItem("hub", "模型探索 (HF)", self.hub_tab.render),
                TabItem("library", "本地模型库", self.library_tab.render),
                TabItem("benchmark", "性能测速", self.benchmark_tab.render),
            ],
            active_key="playground",
        )

        self.vsplit = SplitPane(
            "##main_vsplit",
            self.tabs.render_content,
            self.console,
            orientation="vertical",
            size=160.0,
            fixed_pane="second",
            min_size=90.0,
            max_size=340.0,
            min_other=260.0,
            collapsed=True,
        )

        self.toolbar = Toolbar([
            StatusBadge(
                self._short_model_badge,
                tone=lambda: "ok" if self.playground.entry else "muted",
                tooltip=lambda: self.playground.entry.name if self.playground.entry else "当前游乐场已加载的模型",
            ),
            ToolbarCombo(
                "##prov_cmb",
                items=lambda: [lbl for _k, lbl in self._provider_choices],
                selected_index=lambda: self._provider_idx,
                on_change=self._on_provider_changed,
                width=140.0,
                tooltip="选择 ONNX Runtime 推理设备（RTX GPU / CPU）",
            ),
            ToolbarButton(
                "##ai_btn",
                "AI 定制 UI",
                on_click=self._open_ai_codegen,
                variant="accent",
                tooltip="复制提示词给 ChatGPT / DeepSeek，并粘贴代码动态加载专属界面",
            ),
            IconButton(
                "##con_btn",
                "console",
                self.vsplit.toggle_collapsed,
                active=lambda: not self.vsplit.collapsed,
                tooltip="显示/隐藏底部运行日志",
            ),
            IconButton(
                "##help_btn",
                "settings",
                lambda: self.shortcuts.open(),
                tooltip="查看快捷键与操作提示",
            ),
        ])

        self.statusbar = StatusBar(
            "##main_sb",
            text=self._status_text,
            tone=lambda: "info" if self.is_busy() else "muted",
            right_items=[
                lambda: f"可用后端: {', '.join(self._rt.available_providers) or 'None'}",
                "Ctrl+Enter 运行  |  Ctrl+K 命令面板",
            ],
        )

        self.shortcuts = ShortcutDialog(
            "##shortcuts",
            title="快捷键与护手微调说明",
            groups=[
                ("全局快捷键", [
                    ("Ctrl + Enter", "在游乐场中立即运行推理"),
                    ("Ctrl + V", "直接粘贴剪贴板图片到图像输入"),
                    ("Ctrl + Shift + C", "一键复制当前模型的 AI 提示词"),
                    ("Ctrl + K", "打开命令面板"),
                ]),
                ("护手数值微调 (SteppedSlider / NumberInput)", [
                    ("← / → 或 ↑ / ↓", "控件聚焦时按步长精准增减数值"),
                    ("Shift + 方向键 / -+", "10 倍步长粗调"),
                    ("Ctrl + 方向键 / -+", "0.1 倍步长精细微调"),
                    ("Tab / Shift + Tab", "在各输入参数间连续切换焦点"),
                ]),
            ],
        )

        self.palette = CommandPalette(
            "##cmd_pal",
            commands=[
                CommandItem("run", "运行当前模型推理", self.playground.trigger_run, category="游乐场", shortcut="Ctrl+Enter"),
                CommandItem("ai_ui", "打开 AI 定制 UI 窗口", self._open_ai_codegen, category="AI 定制"),
                CommandItem("copy_p", "复制当前模型 AI 提示词", self.playground.copy_prompt_shortcut, category="AI 定制", shortcut="Ctrl+Shift+C"),
                CommandItem("copy_cfg", "复制当前界面所有控件参数 (JSON)", self.playground.copy_widget_settings, category="调试"),
                CommandItem("exp_cfg", "导出当前模型参数设置到 JSON 文件", self.playground.export_settings_to_file, category="预设"),
                CommandItem("imp_cfg", "从 JSON 文件导入模型参数设置", self.playground.import_settings_from_file, category="预设"),
                CommandItem("rst_cfg", "恢复当前模型默认参数设置", self.playground.reset_default_settings, category="预设"),
                CommandItem("tab_pg", "切换到模型游乐场", lambda: self.tabs.select("playground"), category="导航"),
                CommandItem("tab_hub", "切换到模型探索 (Hugging Face)", lambda: self.tabs.select("hub"), category="导航"),
                CommandItem("tab_lib", "切换到本地模型库", lambda: self.tabs.select("library"), category="导航"),
                CommandItem("tab_bm", "切换到性能测速", lambda: self.tabs.select("benchmark"), category="导航"),
                CommandItem("log", "显示/隐藏底部日志面板", self.vsplit.toggle_collapsed, category="视图"),
            ],
        )

    def _short_model_badge(self) -> str:
        if self.playground.entry is None:
            return "未加载模型"
        name = self.playground.entry.name
        return (name[:12] + "…") if len(name) > 13 else name

    def _find_provider_idx(self, mode: str) -> int:
        for i, (k, _lbl) in enumerate(self._provider_choices):
            if k == mode:
                return i
        return 0

    @property
    def current_provider_mode(self) -> str:
        if 0 <= self._provider_idx < len(self._provider_choices):
            return self._provider_choices[self._provider_idx][0]
        return "auto"

    def _on_provider_changed(self, idx: int, _text: str) -> None:
        self._provider_idx = idx
        mode = self.current_provider_mode
        cfg = get_config()
        cfg.runtime.preferred_provider = mode
        save_config(cfg)
        self.log(f"已切换推理设备偏好为: {mode}", "info")
        self.toast(f"推理设备已切换为 {self._provider_choices[idx][1]}", "info")

    def _open_ai_codegen(self) -> None:
        self.tabs.select("playground")
        self.playground.open_ai_modal()

    def _status_text(self) -> str:
        if self.playground.loading_model:
            return f"正在后台加载模型: {self.playground.loading_model_name}..."
        if self.playground.running:
            return self.playground.progress_msg or "正在后台执行模型推理..."
        if self.hub_tab.hub.has_active_downloads():
            return "后台正在下载模型文件..."
        if self.benchmark_tab.is_busy:
            return "正在执行性能基准测试..."
        if self.playground.entry is not None:
            mode = "专属 UI" if self.playground.is_custom_ui else "自动 UI"
            return f"就绪 — {self.playground.entry.name} ({mode})"
        return "就绪 — 请选择或下载一个 ONNX 模型"

    def log(self, msg: str, level: str = "info") -> None:
        self.console.append(msg, level)  # type: ignore[arg-type]

    def open_model_in_playground(self, entry: ModelEntry) -> None:
        self.tabs.select("playground")
        self.playground.load_model(entry)

    def on_post_init(self) -> None:
        self.log(f"AI ONNX Studio 启动完成 | 可用 Provider: {self._rt.available_providers}", "ok")
        models = get_registry().list_models()
        if models:
            # Prefer loading a model with custom UI first (e.g. yunet) so the user sees a rich UI immediately
            first = next((m for m in models if m.exists and m.has_custom_ui), None) or next((m for m in models if m.exists), None)
            if first is not None:
                self.playground.load_model(first)

    def is_busy(self) -> bool:
        return (
            self.playground.running
            or self.playground.is_active_media
            or self.hub_tab.is_busy
            or self.benchmark_tab.is_busy
        )

    def measure_topbar_left(self) -> float:
        return self.tabs.measure_tabs("pills")

    def render_topbar_left(self) -> None:
        self.tabs.render_tabs("pills")

    def measure_topbar_extra(self) -> float:
        return self.toolbar.measure_width()

    def render_topbar_extra(self) -> None:
        self.toolbar.render()

    def _handle_global_shortcuts(self) -> None:
        io = imgui.get_io()
        if not io.key_ctrl:
            return
        if imgui.is_key_pressed(imgui.Key.enter) and self.tabs.active_key == "playground":
            self.playground.trigger_run()
        elif io.key_shift and imgui.is_key_pressed(imgui.Key.c) and self.tabs.active_key == "playground":
            self.playground.copy_prompt_shortcut()
        elif not io.want_text_input and imgui.is_key_pressed(imgui.Key.v) and self.tabs.active_key == "playground":
            self.playground.handle_paste_image_shortcut()

    def render_body(self) -> None:
        self._handle_global_shortcuts()
        sb_h = self.statusbar.measure_height()
        body_h = max(140.0, imgui.get_content_region_avail().y - sb_h - imgui.get_style().item_spacing.y)
        self.vsplit.render(0.0, body_h)
        self.statusbar.render(height=sb_h)

    def render_modals(self) -> None:
        self.playground.render_modals()
        self.shortcuts.render()
        self.palette.render()

    def on_before_exit(self) -> None:
        self.playground.dispose()
