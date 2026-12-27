"""Playground tab: top model toolbar, 50/50 adjustable two-pane I/O, bottom model info, and AI UI modal."""

from __future__ import annotations

import ctypes
import json
import threading
import time
import traceback
from typing import TYPE_CHECKING, Any

import numpy as np

from imgui_bundle import ImVec2, imgui
from imgui_kit import (
    Card,
    CodeEditor,
    ModalDialog,
    SplitPane,
    StatusBadge,
    accent_button,
    copy_text,
    current_theme,
    danger_button,
    open_in_explorer,
    purple_button,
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
from core import presets as preset_store
from ui_sdk import AutoModelUI, ImageInput, ModelUI, RunContext, VideoFrameInput
from ui_sdk.base import InferenceCancelled

if TYPE_CHECKING:
    from .app import AIOnnxStudioApp


def _lower_current_thread_priority() -> None:
    """Lower worker thread priority on Windows so UI / OpenGL rendering always stays responsive."""
    try:
        k32 = ctypes.windll.kernel32
        k32.SetThreadPriority(k32.GetCurrentThread(), -1)  # THREAD_PRIORITY_BELOW_NORMAL
    except Exception:
        pass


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
        self.loading_model: bool = False
        self.loading_model_name: str = ""
        self.progress_frac: float = 0.0
        self.progress_msg: str = ""
        self._cancel_event: threading.Event | None = None
        self._load_gen: int = 0
        self._pending_loaded: tuple[int, ModelEntry, ModelSpec, bool] | None = None
        self.last_latency_ms: float = 0.0
        self.latency_history: list[float] = []
        self.active_providers: list[str] = []
        self._ctx_cache: dict[str, Any] = {}
        self._pending_results: dict[str, Any] | None = None
        self._pending_error: str | None = None
        self._pending_latency: float | None = None
        self._lock = threading.Lock()
        self._io_width_initialized: bool = False

        # Middle: Adjustable 50/50 two-column SplitPane (Inputs | Outputs)
        self._io_split = SplitPane(
            "##pg_io_split",
            self._render_inputs_pane,
            self._render_outputs_pane,
            orientation="horizontal",
            size=600.0,
            min_size=280.0,
            max_size=1400.0,
            min_other=280.0,
        )
        # Vertical SplitPane: Top (50/50 I/O) | Bottom (Model Info)
        self._v_split = SplitPane(
            "##pg_v_split",
            self._render_io_area,
            self._render_bottom_model_info,
            orientation="vertical",
            size=135.0,
            fixed_pane="second",
            min_size=80.0,
            max_size=360.0,
            min_other=260.0,
            collapsed=False,
        )

        # Preset popup state
        self._preset_name_input: str = ""
        self._pending_external_ctx: tuple[int, Any] | None = None

        # AI Custom UI Generator Modal state
        self._ai_modal_open_req: bool = False
        self._ai_user_req: str = ""
        self._ai_paste_raw: str = ""
        self._ai_status_msg: str = ""
        self._ai_status_is_err: bool = False
        self._ai_editor = CodeEditor("##ai_ui_editor", text="", language="Python", show_toolbar=True)

    def load_model(self, entry: ModelEntry, *, force_auto: bool = False, cmd_ctx: Any = None) -> None:
        # Fast path: if already on this model and not loading, directly apply external input
        if (
            not force_auto
            and not self.loading_model
            and self.entry is not None
            and self.entry.key == entry.key
            and self.model_ui is not None
        ):
            if cmd_ctx is not None:
                self._apply_external_command_input(cmd_ctx)
            return

        self._load_gen += 1
        gen = self._load_gen
        self._pending_external_ctx = (gen, cmd_ctx) if cmd_ctx is not None else None

        if entry.is_pipeline:
            spec = ModelSpec(model_path="", description=entry.description)
            self._finish_load_model(entry, spec, force_auto=force_auto)
            return

        rt = get_runtime_manager()
        cached = rt.get_cached_spec_only(entry.model_path)
        if cached is not None:
            self._finish_load_model(entry, cached, force_auto=force_auto)
            return

        # Non-blocking background inspection so large ONNX models never freeze the UI!
        self.loading_model = True
        self.loading_model_name = entry.name
        self.app.log(f"正在后台解析模型规格: {entry.name} ({entry.model_path})", "cmd")

        def _inspect_worker() -> None:
            _lower_current_thread_priority()
            spec = rt.get_spec(entry.model_path, force_refresh=False)
            with self._lock:
                self._pending_loaded = (gen, entry, spec, force_auto)

        threading.Thread(target=_inspect_worker, daemon=True).start()

    def _finish_load_model(self, entry: ModelEntry, spec: ModelSpec, *, force_auto: bool = False) -> None:
        if self.model_ui is not None:
            self.model_ui.dispose()
            self.model_ui = None

        self.loading_model = False
        self.loading_model_name = ""
        self.entry = entry
        self.spec = spec
        self.ui_error = ""
        self.run_error = ""
        self.is_custom_ui = False
        self.ui_source_code = ""
        self._ctx_cache.clear()
        self.latency_history.clear()
        self.last_latency_ms = 0.0

        get_registry().mark_used(entry.key)
        if spec.error:
            self.app.log(f"模型自省提示: {spec.error}", "warn")

        if not force_auto and entry.has_custom_ui:
            res = load_custom_ui(entry, self.spec)
            self.ui_source_code = res.code
            if res.ok and res.ui is not None:
                self.model_ui = res.ui
                self.is_custom_ui = True
                self._auto_restore_last_preset()
                self._post_model_ui_ready()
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
        self._auto_restore_last_preset()
        self._post_model_ui_ready()
        self.app.log(f"已使用自动生成 UI 加载: {entry.name}", "ok")
        if not self.ui_error:
            self.app.toast(f"已加载「{entry.name}」(自动 UI)", "info")

    def _post_model_ui_ready(self) -> None:
        """Finalize UI state after preset restore: default reference voice + external CommandBus payload."""
        self._ensure_default_ref_audio()
        pending = self._pending_external_ctx
        if pending is not None:
            gen, cmd_ctx = pending
            self._pending_external_ctx = None
            if gen == self._load_gen and cmd_ctx is not None:
                self._apply_external_command_input(cmd_ctx)

    def _ensure_default_ref_audio(self) -> None:
        """For voice-cloning models with an empty reference AudioInput, pre-fill the most recent reference audio."""
        if self.model_ui is None:
            return
        recent = preset_store.list_recent_audio(1)
        if not recent:
            return
        for w in self.model_ui.inputs:
            if type(w).__name__ != "AudioInput":
                continue
            key_low = w.key.lower()
            lbl = w.label or ""
            if key_low in ("prompt_audio", "ref_audio", "reference_audio") or "参考" in lbl:
                has_audio = bool(getattr(w, "_path", "")) or getattr(w, "_samples", None) is not None or bool(getattr(w, "_loading", False))
                if not has_audio:
                    w.set_value(recent[0])
                break

    @staticmethod
    def _classify_path(raw: str) -> tuple[str, str] | None:
        import os

        cand = raw.strip().strip('"').strip("'").strip()
        if not cand or "\n" in cand or "\r" in cand or len(cand) > 512:
            return None
        if os.path.isdir(cand):
            return ("folder_path", cand)
        if os.path.isfile(cand):
            low = cand.lower()
            if low.endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")):
                return ("image_path", cand)
            if low.endswith((".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv")):
                return ("video_path", cand)
            if low.endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".pcm")):
                return ("audio_path", cand)
            return ("file_path", cand)
        return None

    def _read_external_payload(self, raw_args: str) -> tuple[str, Any]:
        """Resolve external command args first; if empty, inspect system clipboard (image / files / text)."""
        import os

        arg_str = (raw_args or "").strip()
        if arg_str:
            classified = self._classify_path(arg_str)
            if classified is not None:
                return classified
            return ("text", arg_str)

        # Fallback to system clipboard: image or Explorer file list (CF_HDROP)
        try:
            from PIL import Image, ImageGrab

            grabbed = ImageGrab.grabclipboard()
            if isinstance(grabbed, Image.Image):
                if grabbed.mode in ("RGBA", "LA") or (grabbed.mode == "P" and "transparency" in grabbed.info):
                    rgba = grabbed.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    rgb = np.array(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
                else:
                    rgb = np.array(grabbed.convert("RGB"), dtype=np.uint8)
                return ("image_rgb", rgb)
            if isinstance(grabbed, list):
                for item in grabbed:
                    if isinstance(item, str) and os.path.exists(item):
                        classified = self._classify_path(item)
                        if classified is not None:
                            return classified
        except Exception:
            pass

        # Fallback to clipboard text
        try:
            clip_txt = (imgui.get_clipboard_text() or "").strip()
        except Exception:
            clip_txt = ""
        if clip_txt:
            classified = self._classify_path(clip_txt)
            if classified is not None:
                return classified
            return ("text", clip_txt)

        return ("none", None)

    def _apply_external_command_input(self, cmd_ctx: Any) -> None:
        """Auto-populate matching input widget when triggered externally (e.g. KeyDeck Launcher)."""
        if self.model_ui is None or getattr(cmd_ctx, "source", "internal") != "external":
            return

        kind, payload = self._read_external_payload(str(getattr(cmd_ctx, "args", "") or ""))
        if kind == "none" or payload is None:
            return

        inputs = self.model_ui.inputs
        loaded_desc = ""

        if kind in ("image_rgb", "image_path"):
            for w in inputs:
                tname = type(w).__name__
                if tname in ("ImageInput", "ImagePointInput", "ImageMaskPaintInput", "VideoFrameInput"):
                    w.set_value(payload)
                    loaded_desc = "图片" if kind == "image_rgb" else "图片文件"
                    break
                if tname == "ImageBoxInput":
                    w.set_value({"image": payload})
                    loaded_desc = "图片" if kind == "image_rgb" else "图片文件"
                    break
        elif kind == "video_path":
            for w in inputs:
                if type(w).__name__ == "VideoFrameInput":
                    w.set_value(payload)
                    loaded_desc = "视频文件"
                    break
            if not loaded_desc:
                for w in inputs:
                    if type(w).__name__ == "AudioInput":
                        w.set_value(payload)
                        loaded_desc = "视频音轨"
                        break
        elif kind == "audio_path":
            for w in inputs:
                if type(w).__name__ == "AudioInput":
                    w.set_value(payload)
                    loaded_desc = "音频文件"
                    break
        elif kind == "folder_path":
            for w in inputs:
                if type(w).__name__ == "FileInput" and getattr(getattr(w, "_picker", None), "mode", "") == "folder":
                    w.set_value(payload)
                    loaded_desc = "文件夹"
                    break
        elif kind == "file_path":
            for w in inputs:
                if type(w).__name__ == "FileInput":
                    w.set_value(payload)
                    loaded_desc = "文件"
                    break
        elif kind == "text":
            # Prefer MultilineTextInput (e.g. TTS target_text) over TextInput (e.g. prompt_text)
            target = next((w for w in inputs if type(w).__name__ == "MultilineTextInput"), None)
            if target is None:
                target = next((w for w in inputs if type(w).__name__ == "TextInput"), None)
            if target is not None:
                target.set_value(str(payload))
                loaded_desc = "文本"

        if loaded_desc:
            src_lbl = "外部参数" if str(getattr(cmd_ctx, "args", "") or "").strip() else "剪贴板"
            self.app.log(f"已从{src_lbl}自动载入{loaded_desc}到当前模型输入区", "info")
            self.app.toast(f"已从{src_lbl}载入{loaded_desc}（按 Ctrl+Enter 运行）", "info")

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
        self._ai_modal_open_req = True

    def copy_prompt_shortcut(self) -> None:
        if self.entry is None or self.spec is None:
            self.app.toast("请先加载一个模型", "warn")
            return
        prompt = build_generation_prompt(self.entry, self.spec, self._ai_user_req, self.ui_source_code)
        copy_text(prompt)
        self.app.toast("已复制完整 AI 提示词，可直接粘贴到 ChatGPT / DeepSeek", "ok")
        self.app.log(f"已复制「{self.entry.name}」的 AI 提示词（{len(prompt)} 字符）", "info")

    def _summarize_widget_value(self, w: Any, val: Any) -> Any:
        if isinstance(val, np.ndarray):
            return f"<ndarray shape={list(val.shape)} dtype={val.dtype}>"
        if isinstance(val, dict):
            out: dict[str, Any] = {}
            for k, v in val.items():
                if k == "samples" and isinstance(v, np.ndarray):
                    sr = int(val.get("sample_rate", 16000) or 16000)
                    out["samples_duration_s"] = round(len(v) / float(max(1, sr)), 2)
                    out["samples_len"] = int(len(v))
                elif k == "full_samples" and isinstance(v, np.ndarray):
                    sr = int(val.get("sample_rate", 16000) or 16000)
                    out["full_duration_s"] = round(len(v) / float(max(1, sr)), 2)
                elif isinstance(v, np.ndarray):
                    out[k] = f"<ndarray shape={list(v.shape)} dtype={v.dtype}>"
                else:
                    out[k] = v
            return out
        # For ModelPicker, also attach resolved model status
        if type(w).__name__ == "ModelPicker" and isinstance(val, str):
            me = get_registry().get(val) if val else None
            return {
                "selected_key": val,
                "exists": bool(me is not None and me.exists),
                "path": me.model_path if me is not None else "",
            }
        return val

    def copy_widget_settings(self) -> str:
        if self.entry is None or self.model_ui is None:
            self.app.toast("请先加载一个模型", "warn")
            return ""
        reg = get_registry()
        widgets_info: list[dict[str, Any]] = []
        for w in self.model_ui.inputs:
            try:
                raw_v = w.get_value()
                val_s = self._summarize_widget_value(w, raw_v)
            except Exception as exc:
                val_s = f"<error: {exc}>"
            widgets_info.append({
                "key": w.key,
                "label": w.label,
                "type": type(w).__name__,
                "value": val_s,
            })

        payload: dict[str, Any] = {
            "model": {
                "key": self.entry.key,
                "name": self.entry.name,
                "is_pipeline": self.entry.is_pipeline,
                "is_custom_ui": self.is_custom_ui,
                "provider_mode": self.app.current_provider_mode,
                "active_providers": self.active_providers,
            },
            "inputs": widgets_info,
        }
        if self.entry.is_pipeline and self.entry.required_models:
            payload["pipeline_models"] = {
                mk: {
                    "exists": bool((m := reg.get(mk)) is not None and m.exists),
                    "path": m.model_path if m is not None else "",
                }
                for mk in self.entry.required_models
            }
        text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        copy_text(text)
        self.app.toast("已复制当前全部控件参数配置（可直接粘贴发给我排查）", "ok")
        self.app.log(f"已复制「{self.entry.name}」的控件参数快照（{len(widgets_info)} 项）", "info")
        return text

    def handle_paste_image_shortcut(self) -> bool:
        if self.model_ui is None:
            return False
        for w in self.model_ui.inputs:
            if isinstance(w, ImageInput):
                if w.paste_from_clipboard():
                    self.app.toast("已从剪贴板粘贴图片到输入区", "ok")
                    return True
            elif isinstance(w, VideoFrameInput):
                if w._paste_image():
                    self.app.toast("已从剪贴板粘贴图片到输入区", "ok")
                    return True
        return False

    @property
    def is_active_media(self) -> bool:
        if self.loading_model:
            return True
        if self.model_ui is None:
            return False
        for w in self.model_ui.inputs:
            if getattr(w, "is_recording", False) or getattr(w, "is_playing", False) or getattr(w, "is_loading", False):
                return True
        for w in self.model_ui.outputs:
            if getattr(w, "is_playing", False):
                return True
        return False

    def cancel_run(self) -> None:
        if self._cancel_event is not None and self.running:
            self._cancel_event.set()
            self.progress_msg = "正在取消推理..."
            self.app.toast("已发送取消信号，将在当前块/帧结束后中止", "warn")

    def _auto_restore_last_preset(self) -> None:
        if self.entry is None or self.model_ui is None:
            return
        last = preset_store.load_last_state(self.entry.key)
        if last:
            self.model_ui.apply_preset_state(last)

    def _save_last_preset(self) -> None:
        if self.entry is None or self.model_ui is None:
            return
        try:
            st = self.model_ui.export_preset_state()
            if st:
                preset_store.save_last_state(self.entry.key, st)
        except Exception:
            pass

    def export_settings_to_file(self) -> None:
        if self.entry is None or self.model_ui is None:
            return
        entry = self.entry
        st = self.model_ui.export_preset_state()
        dialogs = self.app.dialogs
        dialogs.save_file(
            "导出模型参数设置 (JSON)",
            filters=["JSON Preset", "*.json"],
            callback=lambda p: self._do_export_preset(p, entry, st) if p else None,
        )

    def _do_export_preset(self, path: str, entry: ModelEntry, st: dict[str, Any]) -> None:
        try:
            saved = preset_store.export_preset_file(path, entry.key, entry.name, st)
            self.app.toast(f"设置已导出: {saved}", "ok")
            self.app.log(f"已导出「{entry.name}」参数设置至 {saved}", "ok")
        except Exception as exc:
            self.app.toast(f"导出失败: {exc}", "err")

    def import_settings_from_file(self) -> None:
        if self.entry is None or self.model_ui is None:
            return
        self.app.dialogs.open_file(
            "导入模型参数设置 (JSON)",
            filters=["JSON Preset", "*.json", "All Files", "*"],
            callback=lambda p: self._do_import_preset(p) if p else None,
        )

    def _do_import_preset(self, path: str) -> None:
        if self.entry is None or self.model_ui is None:
            return
        try:
            _mk, vals = preset_store.import_preset_file(path)
            n = self.model_ui.apply_preset_state(vals)
            self._save_last_preset()
            self.app.toast(f"已导入并应用 {n} 项参数设置", "ok")
            self.app.log(f"已从 {path} 导入 {n} 项参数设置", "ok")
        except Exception as exc:
            self.app.toast(f"导入失败: {exc}", "err")

    def reset_default_settings(self) -> None:
        if self.entry is None:
            return
        preset_store.save_last_state(self.entry.key, {})
        self.load_model(self.entry, force_auto=not self.is_custom_ui)
        self.app.toast("已恢复当前模型的默认参数设置", "info")

    def trigger_run(self) -> None:
        if self.running or self.loading_model or self.entry is None or self.spec is None or self.model_ui is None:
            return
        self._save_last_preset()
        try:
            values = self.model_ui.collect_input_values()
        except Exception as exc:
            self.run_error = f"收集输入参数失败: {exc}"
            self.app.toast(self.run_error, "err")
            return

        self.running = True
        self.run_error = ""
        self.progress_frac = 0.0
        self.progress_msg = "正在准备推理..."
        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        entry = self.entry
        spec = self.spec
        ui_obj = self.model_ui
        provider_mode = self.app.current_provider_mode

        def _on_prog(frac: float, msg: str) -> None:
            self.progress_frac = frac
            if msg:
                self.progress_msg = msg

        def _worker() -> None:
            _lower_current_thread_priority()
            try:
                sess = None
                active_provs: list[str] = []
                if ui_obj.needs_ort_session and not entry.is_pipeline and entry.model_path:
                    _on_prog(0.02, "正在初始化 ONNX 会话...")
                    rt = get_runtime_manager()
                    sess, active_provs = rt.get_session(entry.model_path, provider_mode=provider_mode)
                    if rt.last_fallback_note:
                        self.app.log(rt.last_fallback_note, "warn")
                else:
                    active_provs = ["Pipeline/Custom"]

                ctx = RunContext(
                    model_key=entry.key,
                    model_name=entry.name,
                    model_path=entry.model_path,
                    model_dir=entry.model_dir,
                    spec=spec,
                    ort_session=sess,
                    active_providers=active_provs,
                    _state=self._ctx_cache,
                    _cancel_event=cancel_ev,
                    _progress_cb=_on_prog,
                )
                t0 = time.perf_counter()
                out = ui_obj.run(ctx, values)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._pending_results = out if isinstance(out, dict) else {}
                    self._pending_latency = dt_ms
                    self.active_providers = active_provs
            except InferenceCancelled as exc:
                self.app.log(str(exc), "warn")
                self.app.toast("推理已取消", "info")
            except Exception:
                with self._lock:
                    self._pending_error = traceback.format_exc()
            finally:
                self.running = False
                self.progress_frac = 0.0
                self.progress_msg = ""

        threading.Thread(target=_worker, daemon=True).start()

    def poll_results(self) -> None:
        with self._lock:
            loaded = self._pending_loaded
            res = self._pending_results
            err = self._pending_error
            lat = self._pending_latency
            self._pending_loaded = None
            self._pending_results = None
            self._pending_error = None
            self._pending_latency = None

        if loaded is not None:
            gen, entry, spec, force_auto = loaded
            if gen == self._load_gen:
                self._finish_load_model(entry, spec, force_auto=force_auto)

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
        self._render_top_model_toolbar()
        avail = imgui.get_content_region_avail()
        self._v_split.render(avail.x, max(160.0, avail.y))

    def render_modals(self) -> None:
        from imgui_kit import center_next_modal

        popup_title = "AI 定制模型专属 UI（复制提示词 → 粘贴回复 → 热加载）###ai_codegen_modal"
        if self._ai_modal_open_req:
            imgui.open_popup(popup_title)
            self._ai_modal_open_req = False

        vp = imgui.get_main_viewport()
        mw = max(720.0, min(vp.size.x * 0.86, 1020.0))
        mh = max(560.0, min(vp.size.y * 0.88, 760.0))
        center_next_modal((mw, mh))
        imgui.set_next_window_size(ImVec2(mw, mh), imgui.Cond_.always)

        flags = (
            imgui.WindowFlags_.no_scrollbar
            | imgui.WindowFlags_.no_scroll_with_mouse
            | imgui.WindowFlags_.no_saved_settings
            | imgui.WindowFlags_.no_resize
        )
        opened, keep_open = imgui.begin_popup_modal(popup_title, True, flags)
        if not opened:
            return
        if not keep_open or imgui.is_key_pressed(imgui.Key.escape, False):
            imgui.close_current_popup()
            imgui.end_popup()
            return

        self._render_ai_modal_body()
        imgui.end_popup()

    def _render_top_model_toolbar(self) -> None:
        th = current_theme()
        models = get_registry().list_models()
        bar_h = imgui.get_frame_height() + imgui.get_style().window_padding.y * 2 + 2.0
        no_scroll = imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse
        imgui.push_style_color(imgui.Col_.child_bg, th.card_bg)
        if imgui.begin_child("##pg_top_bar", ImVec2(0.0, bar_h), imgui.ChildFlags_.borders, no_scroll):
            # Model selector
            cur_label = self.entry.name if self.entry else "（未选择模型）"
            imgui.set_next_item_width(230.0)
            if imgui.begin_combo("##model_pick", cur_label):
                for m in models:
                    tag = " [专属UI]" if m.has_custom_ui else " [自动]"
                    is_sel = self.entry is not None and self.entry.key == m.key
                    if imgui.selectable(f"{m.name}{tag}##{m.key}", is_sel)[0]:
                        self.load_model(m)
                    if is_sel:
                        imgui.set_item_default_focus()
                imgui.end_combo()

            imgui.same_line()
            if imgui.button("搜模型 (Ctrl+K)###quick_model_search"):
                self.app.open_command_palette()
            if imgui.is_item_hovered():
                tooltip("打开全局命令面板（Ctrl+K）：支持中文模糊搜索、拼音全拼/首字母快速切换模型与命令")

            if self.entry is not None:
                imgui.same_line()
                StatusBadge(
                    "专属 UI" if self.is_custom_ui else "自动 UI",
                    tone="ok" if self.is_custom_ui else "info",
                ).render()

                imgui.same_line()
                if not self.running:
                    with accent_button(th):
                        imgui.begin_disabled(self.loading_model)
                        if imgui.button("加载模型中...###run_btn" if self.loading_model else "运行推理 (Ctrl+Enter)###run_btn"):
                            self.trigger_run()
                        imgui.end_disabled()
                else:
                    with danger_button(th):
                        if imgui.button("取消推理###run_btn"):
                            self.cancel_run()
                    imgui.same_line()
                    imgui.set_next_item_width(140.0)
                    p_txt = self.progress_msg or f"{int(self.progress_frac * 100)}%"
                    imgui.progress_bar(self.progress_frac if self.progress_frac > 0.0 else -1.0 * float(imgui.get_time()), ImVec2(140.0, 0.0), p_txt)

                imgui.same_line()
                if imgui.button("清空输出"):
                    if self.model_ui is not None:
                        self.model_ui.clear_outputs()
                    self.run_error = ""

                imgui.same_line()
                with purple_button(th):
                    if imgui.button("AI 定制 UI"):
                        self.open_ai_modal()
                if imgui.is_item_hovered():
                    tooltip("复制提示词给 ChatGPT / DeepSeek 并粘贴代码热加载")

                imgui.same_line()
                if imgui.button("复制提示词"):
                    self.copy_prompt_shortcut()

                imgui.same_line()
                if imgui.button("设置预设"):
                    imgui.open_popup("##preset_menu")
                if imgui.is_item_hovered():
                    tooltip("保存/读取命名预设、导入导出 JSON 设置文件、恢复默认（每次运行也会自动记忆上次参数）")
                self._render_preset_popup()

                imgui.same_line()
                if imgui.button("复制参数"):
                    self.copy_widget_settings()
                if imgui.is_item_hovered():
                    tooltip("复制当前界面所有输入控件的设置（JSON），方便对比参数与排查问题")

                if self.is_custom_ui:
                    imgui.same_line()
                    if imgui.button("热重载"):
                        self.load_model(self.entry, force_auto=False)
                    imgui.same_line()
                    if imgui.button("自动 UI"):
                        self.load_model(self.entry, force_auto=True)
                elif self.entry.has_custom_ui:
                    imgui.same_line()
                    with teal_button(th):
                        if imgui.button("切回专属 UI"):
                            self.load_model(self.entry, force_auto=False)

                imgui.same_line()
                info_lbl = "展开模型信息" if self._v_split.collapsed else "收起模型信息"
                if imgui.button(f"{info_lbl}###toggle_info"):
                    self._v_split.toggle_collapsed()

                if self.last_latency_ms > 0.0:
                    imgui.same_line()
                    imgui.text_colored(th.green, f"耗时: {self.last_latency_ms:.1f} ms")
        imgui.end_child()
        imgui.pop_style_color()

    def _render_preset_popup(self) -> None:
        if self.entry is None or self.model_ui is None:
            return
        th = current_theme()
        if imgui.begin_popup("##preset_menu"):
            imgui.text_colored(th.accent, f"参数预设 — {self.entry.name}")
            imgui.separator()

            imgui.set_next_item_width(175.0)
            _, self._preset_name_input = imgui.input_text_with_hint("##pname", "输入预设名称...", self._preset_name_input)
            imgui.same_line()
            with accent_button(th):
                if imgui.button("保存预设"):
                    pname = self._preset_name_input.strip() or "常用配置"
                    st = self.model_ui.export_preset_state()
                    preset_store.save_preset(self.entry.key, pname, st)
                    preset_store.save_last_state(self.entry.key, st)
                    self._preset_name_input = ""
                    self.app.toast(f"已保存预设「{pname}」", "ok")

            names = preset_store.list_presets(self.entry.key)
            if names:
                imgui.spacing()
                imgui.text_colored(th.text_muted, "已保存预设（点击加载）：")
                for nm in names:
                    if imgui.selectable(f"  {nm}##ld_{nm}", False)[0]:
                        vals = preset_store.load_preset(self.entry.key, nm)
                        if vals is not None:
                            n = self.model_ui.apply_preset_state(vals)
                            self._save_last_preset()
                            self.app.toast(f"已加载预设「{nm}」({n} 项)", "ok")
                    imgui.same_line(220.0)
                    if imgui.small_button(f"删除##del_{nm}"):
                        preset_store.delete_preset(self.entry.key, nm)
                        self.app.toast(f"已删除预设「{nm}」", "info")
            else:
                imgui.text_colored(th.text_muted, "暂无命名预设（运行推理时会自动记忆上次设置）")

            imgui.separator()
            if imgui.menu_item("导出当前设置到 JSON 文件...", "", False)[0]:
                self.export_settings_to_file()
            if imgui.menu_item("从 JSON 文件导入设置...", "", False)[0]:
                self.import_settings_from_file()
            imgui.separator()
            if imgui.menu_item("恢复默认设置", "", False)[0]:
                self.reset_default_settings()
            imgui.end_popup()

    def _render_io_area(self) -> None:
        avail = imgui.get_content_region_avail()
        if not self._io_width_initialized and avail.x > 400.0:
            self._io_split.pane_size = avail.x * 0.5
            self._io_width_initialized = True
        self._io_split.render(avail.x, avail.y)

    def _render_inputs_pane(self) -> None:
        th = current_theme()
        if self.model_ui is None or self.entry is None:
            imgui.text_colored(th.text_muted, "请在上方工具栏选择一个模型，或前往「模型探索 (HF)」下载测试模型。")
            return

        if imgui.begin_child("##pg_in_scroll", ImVec2(0.0, 0.0), imgui.ChildFlags_.borders):
            title = self.model_ui.title or self.entry.name
            imgui.text_colored(th.accent, f"输入面板 — {title}")
            if self.model_ui.description:
                imgui.push_style_color(imgui.Col_.text, th.text_muted)
                imgui.text_wrapped(self.model_ui.description)
                imgui.pop_style_color()
            imgui.separator()
            imgui.spacing()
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

        if imgui.begin_child("##pg_out_scroll", ImVec2(0.0, 0.0), imgui.ChildFlags_.borders):
            imgui.text_colored(th.cyan, "输出可视化面板")
            imgui.separator()
            imgui.spacing()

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
                        ImVec2(-1.0, 120.0),
                        imgui.InputTextFlags_.read_only,
                    )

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

    def _render_bottom_model_info(self) -> None:
        th = current_theme()
        if self.spec is None or self.entry is None:
            imgui.text_colored(th.text_muted, "未加载模型")
            return

        if imgui.begin_child("##pg_bottom_info", ImVec2(0.0, 0.0), imgui.ChildFlags_.borders):
            if self.entry.is_pipeline:
                imgui.text_colored(th.accent, f"多模型管线: {self.entry.name}")
                imgui.same_line()
                imgui.text_colored(th.text_muted, f"  |  脚本: {self.entry.ui_script_path}")
                imgui.separator()
                reg = get_registry()
                for mk in self.entry.required_models:
                    me = reg.get(mk)
                    if me is not None and me.exists:
                        imgui.text_colored(th.green, f"  [已就绪] {me.name} ({mk}) — {me.size_mb:.1f} MB")
                    else:
                        imgui.text_colored(th.amber, f"  [待下载] {mk} — 请在「模型探索 (HF)」一键下载")
            else:
                imgui.text_colored(th.text_muted, f"模型路径: {self.entry.model_path}  ({self.entry.size_mb:.2f} MB)")
                if self.spec.error:
                    imgui.same_line()
                    imgui.text_colored(th.amber, f"  |  {self.spec.error}")
                imgui.separator()

                if imgui.begin_table("##pg_info_cols", 3, imgui.TableFlags_.resizable | imgui.TableFlags_.borders_inner_v):
                    imgui.table_setup_column("Inputs", imgui.TableColumnFlags_.width_stretch)
                    imgui.table_setup_column("Outputs", imgui.TableColumnFlags_.width_stretch)
                    imgui.table_setup_column("同目录辅助文件 / 元信息", imgui.TableColumnFlags_.width_stretch)
                    imgui.table_next_row()

                    imgui.table_set_column_index(0)
                    imgui.text_colored(th.accent, f"Inputs ({len(self.spec.inputs)})")
                    for t in self.spec.inputs:
                        imgui.bullet_text(f"{t.name}: {t.short_dtype}{t.shape_str}")

                    imgui.table_set_column_index(1)
                    imgui.text_colored(th.cyan, f"Outputs ({len(self.spec.outputs)})")
                    for t in self.spec.outputs:
                        imgui.bullet_text(f"{t.name}: {t.short_dtype}{t.shape_str}")

                    imgui.table_set_column_index(2)
                    imgui.text_colored(th.text_muted, f"辅助文件 ({len(self.spec.sibling_files)})")
                    if self.spec.producer_name:
                        imgui.text_colored(th.text_muted, f"Producer: {self.spec.producer_name}")
                    for fn in self.spec.sibling_files[:8]:
                        imgui.bullet_text(fn)

                    imgui.end_table()
        imgui.end_child()

    def _render_ai_modal_body(self) -> None:
        th = current_theme()
        if self.entry is None or self.spec is None:
            return

        imgui.text_colored(th.text_muted, f"目标模型: {self.entry.name}  |  脚本路径: {self.entry.ui_script_path}")
        imgui.spacing()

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

        imgui.text("2. 将 ChatGPT / DeepSeek 的完整回复粘贴到下方，点击提取代码：")
        _, self._ai_paste_raw = imgui.input_text_multiline(
            "##ai_paste",
            self._ai_paste_raw,
            ImVec2(-1.0, 90.0),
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
        style = imgui.get_style()
        footer_h = imgui.get_frame_height() + style.item_spacing.y * 5.0 + 24.0
        ed_h = max(130.0, imgui.get_content_region_avail().y - footer_h)
        self._ai_editor.render(width=-1.0, height=ed_h)

        imgui.spacing()
        imgui.separator()
        imgui.spacing()
        btn_ok_w = 128.0
        btn_cancel_w = 88.0
        total_w = btn_ok_w + btn_cancel_w + style.item_spacing.x
        avail_x = imgui.get_content_region_avail().x
        if avail_x > total_w:
            imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + avail_x - total_w)
        with accent_button(th):
            if imgui.button("保存并热加载###ai_ok", ImVec2(btn_ok_w, 0.0)):
                if self._apply_editor_code():
                    imgui.close_current_popup()
        imgui.same_line()
        if imgui.button("关闭###ai_cancel", ImVec2(btn_cancel_w, 0.0)):
            imgui.close_current_popup()

    def _apply_editor_code(self) -> bool:
        if self.entry is None:
            return False
        code = self._ai_editor.text
        res = extract_and_validate_code(code)
        if not res.ok:
            self._ai_status_msg = f"无法保存：{res.error}"
            self._ai_status_is_err = True
            self.app.toast(self._ai_status_msg, "err")
            return False
        save_custom_ui(self.entry, res.code)
        self.load_model(self.entry, force_auto=False)
        return True

    def dispose(self) -> None:
        self._save_last_preset()
        if self.model_ui is not None:
            self.model_ui.dispose()
            self.model_ui = None
