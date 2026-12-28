"""Main DesktopApp shell for AI ONNX Studio."""

from __future__ import annotations

import sys
from pathlib import Path

from imgui_bundle import imgui
from imgui_kit import (
    CommandContext,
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


_TASK_ZH_LABELS: dict[str, str] = {
    "ocr": "OCR",
    "text-to-speech": "语音合成",
    "automatic-speech-recognition": "语音识别",
    "asr": "语音识别",
    "speaker-diarization": "说话人分离",
    "speaker-diarization-asr": "会议识别",
    "speaker-embedding": "声纹提取",
    "object-detection": "目标检测",
    "face-detection": "人脸检测",
    "object-tracking": "目标跟踪",
    "image-to-image": "图像修复",
    "face-restoration": "人脸修复",
    "image-to-svg": "转矢量",
    "image-to-text": "图像理解",
    "image-segmentation": "抠图",
    "image-classification": "图像分类",
    "depth-estimation": "深度估计",
    "feature-extraction": "文本向量",
    "watermark-removal": "去水印",
}

# Concise bilingual (Chinese + English) command titles & search aliases for Ctrl+K and external launchers (KeyDeck)
_SHORT_MODEL_META: dict[str, tuple[str, str]] = {
    "paddleocr_v5_mobile": ("极速文字识别 · Fast OCR (PaddleOCR v5)", "ocr text chinese english japanese fast mobile rapidocr"),
    "paddleocr_v5_server": ("高精度文字识别 · Accurate OCR (PaddleOCR v5)", "ocr text chinese english japanese server high accuracy rapidocr"),
    "matcha_zh_baker": ("中文朗读 · Chinese TTS (Matcha)", "chinese mandarin zh cn tts speech synthesis baker fast"),
    "supertonic_3_tts": ("英日多语朗读 · English/JP TTS (Supertonic-3)", "english japanese korean multilingual en ja tts speech fast"),
    "voicevox_jp": ("日语标准配音 · Japanese TTS (VOICEVOX)", "japanese ja jp tts speech voicevox"),
    "style_bert_vits2_jp": ("日语情感配音 · Japanese Emotion TTS (SBV2)", "japanese ja jp tts emotion style bert vits2 hayakoe"),
    "f5_tts_onnx": ("高自然声音克隆 · Chinese/EN Voice Clone (F5-TTS)", "chinese english zh en tts voice clone cloning f5"),
    "zipvoice_zh_en": ("极速声音克隆 · Fast Voice Clone (ZipVoice)", "chinese english zh en tts voice clone fast zipvoice"),
    "kokoro_v1_1": ("多音色朗读 · Multilingual TTS (Kokoro)", "chinese english multilingual zh en tts kokoro"),
    "chatterbox_multilingual": ("多语情感克隆 · Multilingual Voice Clone (Chatterbox)", "chinese english japanese multilingual tts voice clone emotion"),
    "indextts_2_5": ("工业声音克隆 · Pro Voice Clone (IndexTTS)", "chinese english japanese tts voice clone indextts"),
    "whisper_turbo": ("高精度语音识别 · Accurate ASR (Whisper Turbo)", "asr stt speech to text transcribe japanese chinese english whisper turbo"),
    "whisper_small": ("轻量语音识别 · Fast ASR (Whisper Small)", "asr stt speech to text transcribe japanese chinese english whisper small"),
    "sensevoice_small": ("极速中日语识别 · Fast ZH/JP ASR (SenseVoice)", "asr stt speech to text chinese japanese sensevoice fast"),
    "paraformer_asr": ("中文离线识别 · Chinese ASR (Paraformer)", "asr stt speech to text chinese mandarin paraformer"),
    "meeting_diarization_asr": ("会议分离识别 · Meeting Diarization ASR", "meeting speaker diarization asr transcribe chinese japanese"),
    "pyannote_seg_3": ("说话人切分 · Speaker Segmentation (Pyannote)", "speaker diarization segmentation pyannote"),
    "speaker_campplus": ("中文声纹提取 · Chinese Speaker Embed (CAM++)", "speaker embedding voiceprint chinese campplus"),
    "speaker_titanet": ("多语声纹提取 · Speaker Embed (TitaNet)", "speaker embedding voiceprint multilingual japanese titanet"),
    "florence2_base_ft": ("看图找物/描述 · Vision OD & Caption (Florence-2)", "vision object detection od caption ocr grounding florence"),
    "yunet": ("人脸检测 · Face Detect (YuNet)", "face detection keypoints yunet"),
    "vittrack": ("视频目标跟踪 · Video Object Track (ViTTrack)", "video object tracking tracker vittrack"),
    "detr_resnet50": ("通用目标检测 · Object Detect (DETR)", "object detection coco detr"),
    "rmbg_1_4": ("智能抠图 · Remove Background (RMBG-1.4)", "remove bg background matting cutout segment rmbg"),
    "lama_inpaint": ("去水印/修复 · Inpaint & Watermark (LaMa)", "inpaint watermark remove eraser lama"),
    "multi_image_watermark_remove": ("多图去平铺水印 · Batch Watermark Remove", "watermark remove tiled batch dewatermark"),
    "gfpgan_v1_4": ("模糊人脸修复 · Face Restore (GFPGAN)", "face restoration enhance deblur old photo gfpgan"),
    "swin2sr_realworld_x4": ("画质修复 4x · Upscale & Restore 4x (Swin2SR)", "super resolution upscale restore 4x swin2sr"),
    "swin2sr_classical_x2": ("高清锐化 2x · Upscale 2x (Swin2SR)", "super resolution upscale sharpen 2x swin2sr"),
    "realesrgan_x4": ("照片超分 4x · Photo Upscale 4x (Real-ESRGAN)", "super resolution upscale photo 4x realesrgan"),
    "image_to_svg_pipeline": ("抠图转矢量 · Image to SVG (VTracer)", "image to svg vector trace vtracer"),
    "starvector_1b_svg": ("AI 图像转矢量 · Image to SVG (StarVector)", "image to svg vector ai starvector"),
    "omnisvg_4b_svg": ("AI 图像转矢量 · Image to SVG (OmniSVG)", "image to svg vector ai omnisvg"),
    "unlimited_svg": ("AI 图像转矢量 · Image to SVG (Unlimited-SVG)", "image to svg vector ai unlimited svg"),
    "mobilenetv4_small": ("图像分类 · Image Classify (MobileNetV4)", "image classification classify mobilenet"),
    "depth_anything_v2_small": ("单目深度估计 · Depth Estimation (Depth Anything)", "depth estimation map heatmap depth anything"),
    "bge_small_zh": ("中文文本向量 · Chinese Embedding (BGE)", "text embedding vector chinese bge"),
}

# Internal companion sub-graph keys (not standalone user-facing models) to hide from CommandPalette
_HIDDEN_SUBGRAPH_KEYS: set[str] = {
    "embed",
    "image",
    "encoder_int8",
    "small_decoder_int8",
    "turbo_decoder_int8",
    "f5_decode",
    "f5_preprocess",
    "vocos_24khz",
}


def _short_command_meta(entry: ModelEntry) -> tuple[str, str]:
    if entry.key in _SHORT_MODEL_META:
        return _SHORT_MODEL_META[entry.key]
    name = (entry.name or entry.key).strip()
    title = (name[:36] + "…") if len(name) > 38 else name
    return title, ""


def _task_zh_label(task: str) -> str:
    key = (task or "").strip().lower()
    return _TASK_ZH_LABELS.get(key, key or "模型")


def _args_hint_for_task(task: str) -> str:
    key = (task or "").strip().lower()
    if key == "text-to-speech":
        return "可选：输入待合成文本或参考音频路径，留空则自动读取剪贴板"
    if key in ("automatic-speech-recognition", "asr", "speaker-diarization", "speaker-diarization-asr", "speaker-embedding"):
        return "可选：输入音频/视频文件路径，留空则自动读取剪贴板路径"
    if key == "watermark-removal":
        return "可选：输入图片或文件夹路径，留空则自动读取剪贴板"
    if key in ("ocr", "object-detection", "face-detection", "image-to-image", "face-restoration", "image-to-svg", "image-segmentation", "image-classification", "depth-estimation"):
        return "可选：输入图片路径，留空则自动读取剪贴板图片或路径"
    if key == "object-tracking":
        return "可选：输入视频或图片路径，留空则自动读取剪贴板"
    return "可选：直接输入待处理文本或文件路径，留空则读取剪贴板"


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
                ("语音播放快捷键（TTS / 音频输出 · 变速不变调）", [
                    ("Space / Alt + P", "播放 / 暂停（Alt+P 在文本框内也可用）"),
                    ("← / → 或 Alt + ← / →", "后退 / 前进 2 秒（加 Shift 为 5 秒）"),
                    ("[ / ] 或 Alt + ↓ / ↑", "减速 / 加速播放（0.5x ~ 2.0x，不变调）"),
                    ("\\ 或 Alt + 0", "恢复 1.0x 原速播放"),
                ]),
                ("护手数值微调 (SteppedSlider / NumberInput)", [
                    ("← / → 或 ↑ / ↓", "控件聚焦时按步长精准增减数值"),
                    ("Shift + 方向键 / -+", "10 倍步长粗调"),
                    ("Ctrl + 方向键 / -+", "0.1 倍步长精细微调"),
                    ("Tab / Shift + Tab", "在各输入参数间连续切换焦点"),
                ]),
            ],
        )

        self._base_commands: list[CommandItem] = [
            CommandItem("run", "运行推理 · Run Inference", self.playground.trigger_run, category="操作", shortcut="Ctrl+Enter", keywords="run infer tuili yunxing zhixing", accepts_args=False),
            CommandItem("ai_ui", "AI 定制界面 · AI Custom UI", self._open_ai_codegen, category="AI", keywords="ai custom ui dingzhi jiemian", accepts_args=False),
            CommandItem("copy_p", "复制提示词 · Copy AI Prompt", self.playground.copy_prompt_shortcut, category="AI", shortcut="Ctrl+Shift+C", keywords="prompt tishici fuzhi", accepts_args=False),
            CommandItem("copy_cfg", "复制参数 · Copy Params JSON", self.playground.copy_widget_settings, category="预设", keywords="copy config json canshu fuzhi", accepts_args=False),
            CommandItem("exp_cfg", "导出预设 · Export Preset", self.playground.export_settings_to_file, category="预设", keywords="export preset daochu yushe", accepts_args=False),
            CommandItem("imp_cfg", "导入预设 · Import Preset", self.playground.import_settings_from_file, category="预设", keywords="import preset daoru yushe", accepts_args=False),
            CommandItem("rst_cfg", "恢复默认 · Reset Defaults", self.playground.reset_default_settings, category="预设", keywords="reset default huifu moren", accepts_args=False),
            CommandItem("tab_pg", "模型游乐场 · Playground", lambda: self.tabs.select("playground"), category="导航", keywords="playground youlechang", accepts_args=False),
            CommandItem("tab_hub", "模型下载 · Model Hub", lambda: self.tabs.select("hub"), category="导航", keywords="hub download xiazai hf", accepts_args=False),
            CommandItem("tab_lib", "本地模型库 · Model Library", lambda: self.tabs.select("library"), category="导航", keywords="library bendi moxingku", accepts_args=False),
            CommandItem("tab_bm", "性能测速 · Benchmark", lambda: self.tabs.select("benchmark"), category="导航", keywords="benchmark cesu xingneng", accepts_args=False),
            CommandItem("log", "运行日志 · Toggle Console", self.vsplit.toggle_collapsed, category="视图", keywords="log console rizhi", accepts_args=False),
        ]
        self._palette_sig: tuple[tuple[str, ...], str] | None = None
        self.palette = CommandPalette(
            "##cmd_pal",
            commands=self._base_commands,
            ctrl_k_shortcut=True,
            pinyin_search=True,
            width=660.0,
            max_height=440.0,
        )
        self._sync_palette_commands(sync_bus=False)
        project_root = Path(__file__).resolve().parent.parent
        self.bind_command_palette(
            self.palette,
            expose_external=True,
            launch_argv=[sys.executable, str(project_root / "main.py")],
            cwd=str(project_root),
            app_name="AI ONNX Studio",
        )

    def _sync_palette_commands(self, *, sync_bus: bool = True) -> None:
        models = [
            m
            for m in get_registry().list_models()
            if (m.exists or m.is_pipeline) and m.key not in _HIDDEN_SUBGRAPH_KEYS
        ]
        cur_key = self.playground.entry.key if self.playground.entry is not None else ""
        sig = (tuple(m.key for m in models), cur_key)
        if sig == self._palette_sig:
            return
        self._palette_sig = sig

        model_cmds: list[CommandItem] = []
        for m in models:
            is_cur = m.key == cur_key
            cat = "管线" if m.is_pipeline else _task_zh_label(m.task)
            badge = "当前" if is_cur else ("专属UI" if m.has_custom_ui else "自动UI")
            short_title, extra_kw = _short_command_meta(m)
            title = f"★ {short_title}" if is_cur else short_title
            kw = " ".join(
                part
                for part in (
                    m.key,
                    short_title,
                    extra_kw,
                    m.name,
                    m.task,
                    _task_zh_label(m.task),
                    " ".join(m.tags),
                    m.description[:80] if m.description else "",
                )
                if part
            )
            model_cmds.append(
                CommandItem(
                    id=f"model:{m.key}",
                    title=title,
                    action=lambda ctx, entry=m: self.open_model_in_playground(entry, cmd_ctx=ctx),
                    category=cat,
                    shortcut=badge,
                    keywords=kw,
                    expose_external=True,
                    accepts_args=True,
                    args_source="clipboard",
                    allow_custom_args=True,
                    args_hint=_args_hint_for_task(m.task),
                )
            )
        self.palette.commands = model_cmds + self._base_commands
        if sync_bus:
            self.sync_external_commands()

    def open_command_palette(self) -> None:
        self._sync_palette_commands()
        self.palette.open()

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

    def open_model_in_playground(self, entry: ModelEntry, *, cmd_ctx: CommandContext | None = None) -> None:
        self.tabs.select("playground")
        self.playground.load_model(entry, cmd_ctx=cmd_ctx)

    def on_post_init(self) -> None:
        self.log(f"AI ONNX Studio 启动完成 | 可用 Provider: {self._rt.available_providers}", "ok")
        self._sync_palette_commands(sync_bus=False)
        self.sync_external_commands()
        if self.dispatch_pending_external_command():
            return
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
        if imgui.is_key_pressed(imgui.Key.k, False) and not imgui.is_popup_open(self.palette.id):
            self.open_command_palette()
        elif imgui.is_key_pressed(imgui.Key.enter) and self.tabs.active_key == "playground":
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
        self._sync_palette_commands()
        self.palette.render()

    def on_before_exit(self) -> None:
        self.playground.dispose()
