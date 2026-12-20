"""Playground tab: model introspection, ergonomic inputs, visual outputs, and AI UI codegen modal."""

from __future__ import annotations

import os
import threading
import time
import traceback
from typing import TYPE_CHECKING, Any

from imgui_bundle import imgui
from imgui_kit import (
    Card,
    CodeEditor,
    CollapsibleCard,
    MetricCard,
    ModalDialog,
    SplitPane,
    StatusBadge,
    accent_button,
    copy_text,
    current_theme,
    danger_button,
    open_in_explorer,
    purple_button,
    success_button,
    teal_button,
    tooltip,
)

from ai_codegen import (
    build_fix_prompt,
    build_generation_prompt,
    delete_custom_ui,
    extract_and_validate_code,
    load_custom_ui,
    save_custom_ui,
)
from core import ModelEntry, ModelSpec, get_registry, get_runtime_manager
from ui_sdk import AutoModelUI, ImageInput, ModelUI, RunContext

if TYPE_CHECKING:
    from .app import AIOnnxStudioApp


class PlaygroundTab:
    def __init__(self, app: "AIOnnxStudioApp") -> None:
        self.app = app
        self.entry: ModelEntry | None = None
        self.spec: ModelSpec | None = None
        self.model_ui: ModelUI | None = None
        self.is_custom_ui: bool = False
        self.ui_source_code: str = ""
        self.ui_error: str = ""
        self.run_error: str = ""
        self.running: bool = False
        self.last_latency_ms: float = 0.0
        self.latency_history: list[float] = []
        self.active_providers: list[str] = []
        self._ctx_cache: dict[str, Any] = {}
        self._pending_results: dict[str, Any] | None = None
        self._pending_error: str | None = None
        self._pending_latency: float | None = None
        self._lock = threading.Lock()

        # Layout splits: Left (model info) | Right (Inputs | Outputs)
        self._io_split = SplitPane(
            "##pg_io_split",
            self._render_inputs_pane,
            self._render_outputs_pane,
            orientation="horizontal",
            size=420.0,
            min_size=260.0,
            max_size=680.0,
            min_other=300.0,
        )
        self._main_split = SplitPane(
            "##pg_main_split",
            self._render_left_pane,
            self._io_split,
            orientation="horizontal",
            size=275.0,
            min_size=210.0,
            max_size=440.0,
            min_other=520.0,
        )
        self._latency_card = MetricCard("##pg_lat_card", "最近推理耗时", tone="accent", unit="ms", sparkline_height=34.0)

        # AI Custom UI Generator Modal state
        self._ai_user_req: str = ""
        self._ai_paste_raw: str = ""
        self._ai_status_msg: str = ""
        self._ai_status_is_err: bool = False
        self._ai_editor = CodeEditor("##ai_ui_editor", text="", language="Python", show_toolbar=True)
        self._ai_modal = ModalDialog(
            "##ai_codegen_modal",
            "AI 定制模型专属 UI（复制提示词 → 粘贴回复 → 热加载）",
            content=self._render_ai_modal_body,
            size=(920.0, 660.0),
            confirm_label="保存并热加载",
            cancel_label="关闭",
            on_confirm=self._apply_editor_code,
        )

    def load_model(self, entry: ModelEntry, *, force_auto: bool = False) -> None:
        if self.model_ui is not None:
            self.model_ui.dispose()
            self.model_ui = None

        self.entry = entry
        self.ui_error = ""
        self.run_error = ""
        self.is_custom_ui = False
        self.ui_source_code = ""
        self._ctx_cache.clear()
        self.latency_history.clear()
        self.last_latency_ms = 0.0

        get_registry().mark_used(entry.key)
        self.app.log(f"正在加载模型: {entry.name} ({entry.model_path})", "cmd")

        rt = get_runtime_manager()
        self.spec = rt.get_spec(entry.model_path, force_refresh=True)
        if self.spec.error:
            self.app.log(f"模型自省提示: {self.spec.error}", "warn")

        if not force_auto and entry.has_custom_ui:
            res = load_custom_ui(entry, self.spec)
            self.ui_source_code = res.code
            if res.ok and res.ui is not None:
                self.model_ui = res.ui
                self.is_custom_ui = True
                self.app.log(f"已加载专属 UI 脚本: {res.source_path}", "ok")
                self.app.toast(f"已加载「{entry.name}」(专属 UI)", "ok")
                return
            else:
                self.ui_error = res.error
                self.app.log(f"专属 UI 加载失败，已回退到自动生成 UI:\n{res.error}", "err")
                self.app.toast("专属 UI 加载报错，已自动回退到 Auto-UI", "warn")

        self.model_ui = AutoModelUI(self.spec)
        self.model_ui.ensure_built()
        self.is_custom_ui = False
        self.app.log(f"已使用自动生成 UI 加载: {entry.name}", "ok")
        if not self.ui_error:
            self.app.toast(f"已加载「{entry.name}」(自动 UI)", "info")

    def open_ai_modal(self) -> None:
        if self.entry is None or self.spec is None:
            self.app.toast("请先加载一个模型", "warn")
            return
        self._ai_status_msg = ""
        self._ai_status_is_err = False
        if self.entry.ui_script_path.is_file():
            code = self.entry.ui_script_path.read_text(encoding="utf-8", errors="replace")
            self._ai_editor.set_text(code, mark_clean=True)
        else:
            self._ai_editor.set_text("", mark_clean=True)
        self._ai_modal.open()

    def copy_prompt_shortcut(self) -> None:
        if self.entry is None or self.spec is None:
            self.app.toast("请先加载一个模型", "warn")
            return
        prompt = build_generation_prompt(self.entry, self.spec, self._ai_user_req, self.ui_source_code)
        copy_text(prompt)
        self.app.toast("已复制完整 AI 提示词，可直接粘贴到 ChatGPT / DeepSeek", "ok")
        self.app.log(f"已复制「{self.entry.name}」的 AI 提示词（{len(prompt)} 字符）", "info")

    def handle_paste_image_shortcut(self) -> bool:
        if self.model_ui is None:
            return False
        for w in self.model_ui.inputs:
            if isinstance(w, ImageInput):
                if w.paste_from_clipboard():
                    self.app.toast("已从剪贴板粘贴图片到输入区", "ok")
                    return True
        return False

    @property
    def is_recording_audio(self) -> bool:
        if self.model_ui is None:
            return False
        for w in self.model_ui.inputs:
            if getattr(w, "is_recording", False):
                return True
        return False

    def trigger_run(self) -> None:
        if self.running or self.entry is None or self.spec is None or self.model_ui is None:
            return
        try:
            values = self.model_ui.collect_input_values()
        except Exception as exc:
            self.run_error = f"收集输入参数失败: {exc}"
            self.app.toast(self.run_error, "err")
            return

        self.running = True
        self.run_error = ""
        entry = self.entry
        spec = self.spec
        ui_obj = self.model_ui
        provider_mode = self.app.current_provider_mode

        def _worker() -> None:
            try:
                sess = None
                active_provs: list[str] = []
                if ui_obj.needs_ort_session:
                    rt = get_runtime_manager()
                    sess, active_provs = rt.get_session(entry.model_path, provider_mode=provider_mode)
                    if rt.last_fallback_note:
                        self.app.log(rt.last_fallback_note, "warn")
                else:
                    active_provs = ["Custom/Native"]

                ctx = RunContext(
                    model_key=entry.key,
                    model_name=entry.name,
                    model_path=entry.model_path,
                    model_dir=entry.model_dir,
                    spec=spec,
                    ort_session=sess,
                    active_providers=active_provs,
                    _state=self._ctx_cache,
                )
                t0 = time.perf_counter()
                out = ui_obj.run(ctx, values)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._pending_results = out if isinstance(out, dict) else {}
                    self._pending_latency = dt_ms
                    self.active_providers = active_provs
            except Exception:
                with self._lock:
                    self._pending_error = traceback.format_exc()
            finally:
                self.running = False

        threading.Thread(target=_worker, daemon=True).start()

    def poll_results(self) -> None:
        with self._lock:
            res = self._pending_results
            err = self._pending_error
            lat = self._pending_latency
            self._pending_results = None
            self._pending_error = None
            self._pending_latency = None

        if res is not None and self.model_ui is not None:
            try:
                self.model_ui.apply_output_values(res)
                if lat is not None:
                    self.last_latency_ms = lat
                    self.latency_history.append(lat)
                    if len(self.latency_history) > 40:
                        self.latency_history = self.latency_history[-40:]
                    self.app.log(f"推理完成 ({lat:.1f} ms) - {self.entry.name if self.entry else ''}", "ok")
            except Exception:
                self.run_error = traceback.format_exc()
                self.app.log(f"输出渲染异常:\n{self.run_error}", "err")

        if err is not None:
            self.run_error = err
            self.app.log(f"推理失败:\n{err}", "err")
            self.app.toast("推理出错，可在右侧查看堆栈或一键复制修复提示词", "err")

    def render(self) -> None:
        self.poll_results()
        avail = imgui.get_content_region_avail()
        self._main_split.render(avail.x, avail.y)

    def render_modals(self) -> None:
        self._ai_modal.render()

    def _render_left_pane(self) -> None:
        th = current_theme()
        models = get_registry().list_models()

        with Card("##pg_model_sel", "当前模型"):
            cur_label = self.entry.name if self.entry else "（未选择模型）"
            imgui.set_next_item_width(-1.0)
            if imgui.begin_combo("##model_pick", cur_label):
                for m in models:
                    tag = " [专属UI]" if m.has_custom_ui else " [自动]"
                    is_sel = self.entry is not None and self.entry.key == m.key
                    if imgui.selectable(f"{m.name}{tag}##{m.key}", is_sel)[0]:
                        self.load_model(m)
                    if is_sel:
                        imgui.set_item_default_focus()
                imgui.end_combo()

            if self.entry is not None:
                imgui.spacing()
                StatusBadge(
                    "专属 UI 脚本" if self.is_custom_ui else "自动生成 UI",
                    tone="ok" if self.is_custom_ui else "info",
                ).render()
                imgui.same_line()
                imgui.text_colored(th.text_muted, f"{self.entry.size_mb:.1f} MB")

                imgui.spacing()
                with purple_button(th):
                    if imgui.button("AI 定制 / 编辑 UI", imgui.ImVec2(-1.0, 0.0)):
                        self.open_ai_modal()
                if imgui.is_item_hovered():
                    tooltip("复制含底层 SDK 文档与模型规格的提示词给 ChatGPT/DeepSeek，并粘贴代码动态热加载")

                if imgui.button("一键复制提示词", imgui.ImVec2(-1.0, 0.0)):
                    self.copy_prompt_shortcut()

                if self.is_custom_ui:
                    if imgui.button("热重载脚本", imgui.ImVec2((imgui.get_content_region_avail().x - 6) * 0.5, 0.0)):
                        self.load_model(self.entry, force_auto=False)
                    imgui.same_line()
                    if imgui.button("切回自动 UI", imgui.ImVec2(-1.0, 0.0)):
                        self.load_model(self.entry, force_auto=True)
                elif self.entry.has_custom_ui:
                    with teal_button(th):
                        if imgui.button("切换到专属 UI", imgui.ImVec2(-1.0, 0.0)):
                            self.load_model(self.entry, force_auto=False)

        if self.last_latency_ms > 0.0:
            self._latency_card.render(
                f"{self.last_latency_ms:.1f}",
                delta=f"{1000.0 / max(0.01, self.last_latency_ms):.1f} FPS",
                delta_tone="ok",
                history=self.latency_history,
            )

        if self.spec is not None:
            with Card("##pg_spec", "模型张量规格", auto_height=False, height=max(160.0, imgui.get_content_region_avail().y), scrollable=True):
                if self.spec.error:
                    imgui.text_colored(th.amber, self.spec.error)
                imgui.text_colored(th.accent, f"Inputs ({len(self.spec.inputs)})")
                for t in self.spec.inputs:
                    imgui.bullet_text(f"{t.name}")
                    imgui.indent(14.0)
                    imgui.text_colored(th.text_muted, f"{t.short_dtype}{t.shape_str}")
                    imgui.unindent(14.0)
                imgui.spacing()
                imgui.text_colored(th.cyan, f"Outputs ({len(self.spec.outputs)})")
                for t in self.spec.outputs:
                    imgui.bullet_text(f"{t.name}")
                    imgui.indent(14.0)
                    imgui.text_colored(th.text_muted, f"{t.short_dtype}{t.shape_str}")
                    imgui.unindent(14.0)
                if self.spec.sibling_files:
                    imgui.spacing()
                    imgui.text_colored(th.text_muted, f"同目录文件 ({len(self.spec.sibling_files)})")
                    for fn in self.spec.sibling_files[:12]:
                        imgui.bullet_text(fn)

    def _render_inputs_pane(self) -> None:
        th = current_theme()
        if self.model_ui is None or self.entry is None:
            imgui.text_colored(th.text_muted, "请在左侧选择一个模型，或前往「模型探索 (HF)」下载测试模型。")
            return

        title = self.model_ui.title or self.entry.name
        imgui.text(title)
        if self.model_ui.description:
            imgui.text_wrapped(self.model_ui.description)

        imgui.spacing()
        with accent_button(th):
            imgui.begin_disabled(self.running)
            btn_lbl = "推理运行中..." if self.running else "运行推理 (Ctrl+Enter)"
            if imgui.button(btn_lbl, imgui.ImVec2(-110.0, 32.0)):
                self.trigger_run()
            imgui.end_disabled()
        imgui.same_line()
        if imgui.button("清空输出", imgui.ImVec2(-1.0, 32.0)):
            self.model_ui.clear_outputs()
            self.run_error = ""

        imgui.separator()
        if imgui.begin_child("##pg_in_scroll", imgui.ImVec2(0.0, 0.0), imgui.ChildFlags_.none):
            for idx, w in enumerate(self.model_ui.inputs):
                if idx > 0:
                    imgui.spacing()
                try:
                    w.render()
                except Exception as exc:
                    imgui.text_colored(th.red, f"输入组件 {w.key} 渲染出错: {exc}")
        imgui.end_child()

    def _render_outputs_pane(self) -> None:
        th = current_theme()
        if self.model_ui is None or self.entry is None:
            imgui.text_colored(th.text_muted, "输出可视化区域")
            return

        if self.ui_error or self.run_error:
            err_text = self.run_error or self.ui_error
            with Card("##pg_err_card", "运行 / 脚本报错（主程序已隔离保护）"):
                imgui.text_colored(th.red, "检测到异常，可直接复制报错修复提示词给 ChatGPT / DeepSeek：")
                with danger_button(th):
                    if imgui.button("复制报错修复提示词"):
                        code = self.ui_source_code
                        if not code and self.entry.ui_script_path.is_file():
                            code = self.entry.ui_script_path.read_text(encoding="utf-8", errors="replace")
                        fix_prompt = build_fix_prompt(self.entry, self.spec, code, err_text)  # type: ignore[arg-type]
                        copy_text(fix_prompt)
                        self.app.toast("已复制报错修复提示词！", "ok")
                imgui.same_line()
                if imgui.button("打开 AI 代码编辑器"):
                    self.open_ai_modal()
                imgui.same_line()
                if imgui.button("清除报错"):
                    self.ui_error = ""
                    self.run_error = ""
                imgui.input_text_multiline(
                    "##err_tb",
                    err_text,
                    imgui.ImVec2(-1.0, 120.0),
                    imgui.InputTextFlags_.read_only,
                )

        if imgui.begin_child("##pg_out_scroll", imgui.ImVec2(0.0, 0.0), imgui.ChildFlags_.none):
            for idx, w in enumerate(self.model_ui.outputs):
                if idx > 0:
                    imgui.spacing()
                    imgui.separator()
                    imgui.spacing()
                try:
                    w.render()
                except Exception as exc:
                    imgui.text_colored(th.red, f"输出组件 {w.key} 渲染出错: {exc}")
        imgui.end_child()

    def _render_ai_modal_body(self) -> None:
        th = current_theme()
        if self.entry is None or self.spec is None:
            return

        imgui.text_colored(th.text_muted, f"目标模型: {self.entry.name}  |  脚本路径: {self.entry.ui_script_path}")
        imgui.spacing()

        # Step 1: User requirement + Copy Prompt
        imgui.text("1. 输入你对这个模型界面的定制要求（可选），然后复制提示词发给 ChatGPT / DeepSeek：")
        _, self._ai_user_req = imgui.input_text_with_hint(
            "##ai_req",
            "例如：增加原图和结果卷帘对比、支持调节阈值、列出 Top-5 结果表格...",
            self._ai_user_req,
        )
        with accent_button(th):
            if imgui.button("复制完整 AI 提示词"):
                prompt = build_generation_prompt(self.entry, self.spec, self._ai_user_req, self._ai_editor.text)
                copy_text(prompt)
                self._ai_status_msg = f"已复制完整提示词（{len(prompt)} 字符），请直接粘贴到 ChatGPT / DeepSeek！"
                self._ai_status_is_err = False
        imgui.same_line()
        if self.entry.ui_script_path.is_file():
            if imgui.button("在资源管理器中定位脚本"):
                open_in_explorer(str(self.entry.ui_script_path))
            imgui.same_line()
            with danger_button(th):
                if imgui.button("删除专属脚本（恢复自动 UI）"):
                    delete_custom_ui(self.entry)
                    self._ai_editor.set_text("", mark_clean=True)
                    self.load_model(self.entry, force_auto=True)
                    self._ai_status_msg = "已删除专属脚本并恢复为自动生成 UI"
                    self._ai_status_is_err = False

        imgui.spacing()
        imgui.separator()
        imgui.spacing()

        # Step 2: Paste raw LLM reply & extract Python code
        imgui.text("2. 将 ChatGPT / DeepSeek 的完整回复粘贴到下方，点击提取代码：")
        _, self._ai_paste_raw = imgui.input_text_multiline(
            "##ai_paste",
            self._ai_paste_raw,
            imgui.ImVec2(-1.0, 90.0),
        )
        with teal_button(th):
            if imgui.button("从回复中提取并校验 Python 代码"):
                res = extract_and_validate_code(self._ai_paste_raw)
                if res.code:
                    self._ai_editor.set_text(res.code, mark_clean=False)
                if res.ok:
                    warn_s = (" | 提示: " + "; ".join(res.warnings)) if res.warnings else ""
                    self._ai_status_msg = f"提取并校验通过！找到类 `{res.class_name}`{warn_s}"
                    self._ai_status_is_err = False
                else:
                    self._ai_status_msg = f"校验未通过: {res.error}"
                    self._ai_status_is_err = True
        imgui.same_line()
        if imgui.button("从剪贴板直接提取"):
            clip = imgui.get_clipboard_text() or ""
            self._ai_paste_raw = clip
            res = extract_and_validate_code(clip)
            if res.code:
                self._ai_editor.set_text(res.code, mark_clean=False)
            if res.ok:
                self._ai_status_msg = f"已从剪贴板提取并校验通过！找到类 `{res.class_name}`"
                self._ai_status_is_err = False
            else:
                self._ai_status_msg = f"校验未通过: {res.error}"
                self._ai_status_is_err = True

        if self._ai_status_msg:
            imgui.text_colored(th.red if self._ai_status_is_err else th.green, self._ai_status_msg)

        imgui.spacing()
        imgui.text("3. 代码预览与微调（点击右下角「保存并热加载」立即生效）：")
        self._ai_editor.render(-1.0, max(180.0, imgui.get_content_region_avail().y - 6.0))

    def _apply_editor_code(self) -> None:
        if self.entry is None:
            return
        code = self._ai_editor.text
        res = extract_and_validate_code(code)
        if not res.ok:
            self._ai_status_msg = f"无法保存：{res.error}"
            self._ai_status_is_err = True
            self.app.toast(self._ai_status_msg, "err")
            return
        save_custom_ui(self.entry, res.code)
        self._ai_modal.close()
        self.load_model(self.entry, force_auto=False)

    def dispose(self) -> None:
        if self.model_ui is not None:
            self.model_ui.dispose()
            self.model_ui = None
