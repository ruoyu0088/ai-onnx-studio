"""Hugging Face Model Hub tab: curated ONNX models, live search, file picker, and download queue."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from imgui_bundle import imgui
from imgui_kit import (
    Card,
    Column,
    DataTable,
    SearchInput,
    SplitPane,
    StatusBadge,
    TabControl,
    TabItem,
    accent_button,
    current_theme,
    danger_button,
    success_button,
    teal_button,
)

from core import (
    CURATED_MODELS,
    DownloadTask,
    HFModelHit,
    HFRepoFile,
    HuggingFaceHub,
    get_config,
    get_registry,
    save_config,
)

if TYPE_CHECKING:
    from .app import AIOnnxStudioApp


_TASKS = [
    ("", "全部任务"),
    ("image-classification", "图像分类"),
    ("object-detection", "目标检测"),
    ("image-segmentation", "图像分割/抠图"),
    ("depth-estimation", "深度估计"),
    ("automatic-speech-recognition", "语音识别 (ASR)"),
    ("text-to-speech", "文字转语音 (TTS)"),
    ("feature-extraction", "文本向量 (Embedding)"),
    ("text-classification", "文本分类"),
]


class HubTab:
    def __init__(self, app: "AIOnnxStudioApp") -> None:
        self.app = app
        self.hub = HuggingFaceHub()
        self._search_input = SearchInput("##hf_search", hint="搜索 Hugging Face ONNX 模型（如 yolo, rmbg, depth, whisper, bge）...", on_submit=lambda _: self._do_search())
        self._task_idx = 0
        self._curated_cat = 0  # 0=全部, 1=画质修复/超分, 2=语音/会议, 3=视觉检测/抠图/分类, 4=文本向量
        self._searching = False
        self._search_err = ""
        self._hits: list[HFModelHit] = []
        self._selected_repo: str = ""
        self._loading_files = False
        self._repo_files: list[HFRepoFile] = []
        self._repo_readme: str = ""
        self._repo_err: str = ""

        self._hits_table = DataTable[HFModelHit](
            "##hf_hits_tbl",
            [
                Column("repo", "仓库 ID", lambda r: r.repo_id, stretch=True),
                Column("task", "任务", lambda r: r.pipeline_tag or "-", width=150.0),
                Column("dl", "下载量", lambda r: f"{r.downloads:,}", width=95.0, align="right", sort_key=lambda r: r.downloads),
                Column("likes", "点赞", lambda r: r.likes, width=65.0, align="right"),
            ],
            row_key=lambda r: r.repo_id,
            empty_text="点击「搜索」浏览 Hugging Face 上的 ONNX 模型",
            on_select=self._on_select_hit,
        )
        self._search_split = SplitPane(
            "##hf_search_split",
            self._render_search_results,
            self._render_repo_inspector,
            orientation="horizontal",
            size=560.0,
            min_size=320.0,
            max_size=820.0,
            min_other=300.0,
        )
        self._sub_tabs = TabControl(
            "##hub_subtabs",
            [
                TabItem("curated", "精选测试模型 (一键下载)", self._render_curated),
                TabItem("search", "Hugging Face 在线搜索", self._render_search_page),
                TabItem("downloads", self._downloads_tab_label, self._render_downloads),
            ],
            active_key="curated",
        )

    def _downloads_tab_label(self) -> str:
        tasks = self.hub.list_tasks()
        active = sum(1 for t in tasks if t.status in ("pending", "downloading"))
        if active > 0:
            return f"下载队列 ({active} 进行中)"
        return f"下载队列 ({len(tasks)})"

    @property
    def is_busy(self) -> bool:
        return self._searching or self._loading_files or self.hub.has_active_downloads()

    def _do_search(self) -> None:
        if self._searching:
            return
        self._searching = True
        self._search_err = ""
        query = self._search_input.value
        task = _TASKS[self._task_idx][0]
        self._sub_tabs.select("search")

        def _worker() -> None:
            try:
                hits = self.hub.search_models(query, task=task, limit=35)
                self._hits = hits
                self.app.log(f"HF 搜索完成: 找到 {len(hits)} 个 ONNX 仓库 ({self.hub.base_url})", "ok")
            except Exception as exc:
                self._search_err = f"搜索失败（可尝试切换国内镜像源 hf-mirror.com）: {exc}"
                self.app.log(self._search_err, "err")
            finally:
                self._searching = False

        threading.Thread(target=_worker, daemon=True).start()

    def _on_select_hit(self, rows: list[HFModelHit]) -> None:
        if not rows:
            return
        repo_id = rows[0].repo_id
        if repo_id == self._selected_repo:
            return
        self._selected_repo = repo_id
        self._loading_files = True
        self._repo_err = ""
        self._repo_files = []
        self._repo_readme = ""

        def _worker() -> None:
            try:
                files, readme = self.hub.list_repo_files(repo_id)
                self._repo_files = files
                self._repo_readme = readme
            except Exception as exc:
                self._repo_err = f"读取文件列表失败: {exc}"
            finally:
                self._loading_files = False

        threading.Thread(target=_worker, daemon=True).start()

    def _on_download_done(self, task: DownloadTask) -> None:
        if task.status == "done":
            self.app.log(f"模型下载完成: {task.model_name} -> {task.dest_dir}", "ok")
            self.app.toast(f"「{task.model_name}」下载完成，可在本地模型库或队列中一键加载！", "ok")
        elif task.status == "error":
            self.app.log(f"模型下载失败 ({task.model_name}): {task.error}", "err")
            self.app.toast(f"下载失败: {task.error}", "err")

    def render(self) -> None:
        th = current_theme()
        cfg = get_config()

        # Top control bar: search + task filter + mirror selector
        avail_w = imgui.get_content_region_avail().x
        self._search_input.render(width=max(200.0, avail_w - 430.0))
        imgui.same_line()
        imgui.set_next_item_width(145.0)
        if imgui.begin_combo("##hf_task", _TASKS[self._task_idx][1]):
            for i, (_k, lbl) in enumerate(_TASKS):
                if imgui.selectable(lbl, i == self._task_idx)[0]:
                    self._task_idx = i
            imgui.end_combo()
        imgui.same_line()
        with accent_button(th):
            imgui.begin_disabled(self._searching)
            if imgui.button("搜索中..." if self._searching else "搜索 HF", imgui.ImVec2(88.0, 0.0)):
                self._do_search()
            imgui.end_disabled()
        imgui.same_line()
        imgui.set_next_item_width(155.0)
        cur_ep = "国内镜像 hf-mirror" if cfg.hub.endpoint_mode == "mirror" else "官方 huggingface.co"
        if imgui.begin_combo("##hf_ep", cur_ep):
            if imgui.selectable("官方 huggingface.co", cfg.hub.endpoint_mode != "mirror")[0]:
                cfg.hub.endpoint_mode = "official"
                save_config(cfg)
            if imgui.selectable("国内镜像 hf-mirror", cfg.hub.endpoint_mode == "mirror")[0]:
                cfg.hub.endpoint_mode = "mirror"
                save_config(cfg)
            imgui.end_combo()

        imgui.spacing()
        self._sub_tabs.render(tab_style="underline", height=imgui.get_content_region_avail().y, bordered=False)

    def _render_curated(self) -> None:
        th = current_theme()
        imgui.text_colored(th.text_muted, f"当前下载源: {self.hub.base_url}  |  共 {len(CURATED_MODELS)} 个精选模型（可滚动浏览或按分类筛选）")

        cats = [
            ("全部", None),
            ("画质修复 / 超分", {"super-resolution", "restoration", "face-restoration"}),
            ("语音 / 会议 / 配音", {"audio", "diarization", "asr", "whisper", "tts", "voice-cloning"}),
            ("视觉检测 / 抠图 / 矢量", {"vision", "classification", "matting", "detection", "depth", "svg", "vector"}),
            ("文本向量", {"nlp", "embedding"}),
        ]
        for idx, (cname, _tagset) in enumerate(cats):
            if idx > 0:
                imgui.same_line()
            if imgui.radio_button(f"{cname}##ccat_{idx}", self._curated_cat == idx):
                self._curated_cat = idx

        imgui.spacing()
        tag_filter = cats[self._curated_cat][1]
        filtered = [
            cm for cm in CURATED_MODELS
            if tag_filter is None or bool(set(cm.tags) & tag_filter)
        ]

        reg = get_registry()
        active_dl_keys = {
            t.model_key for t in self.hub.list_tasks()
            if t.status in ("pending", "downloading")
        }

        if imgui.begin_child("##curated_scroll", imgui.ImVec2(0.0, 0.0), imgui.ChildFlags_.none):
            for cm in filtered:
                entry = reg.get(cm.key)
                is_downloaded = bool(entry is not None and entry.exists)
                is_downloading = cm.key in active_dl_keys

                def _make_badge(dl_ok: bool, dl_busy: bool):
                    def _draw():
                        if dl_busy:
                            StatusBadge("下载中...", tone="info").render()
                        elif dl_ok:
                            StatusBadge("已下载", tone="ok").render()
                    return _draw

                with Card(
                    f"##cur_{cm.key}",
                    f"{cm.name}  ({cm.size_hint})",
                    header_extra=_make_badge(is_downloaded, is_downloading),
                ):
                    imgui.text_colored(th.text_muted, f"仓库: {cm.repo_id}  |  任务: {cm.task}")
                    imgui.text_wrapped(cm.description)
                    imgui.spacing()
                    if is_downloaded and entry is not None:
                        with teal_button(th):
                            if imgui.button(f"立即加载到游乐场##open_{cm.key}"):
                                self.app.open_model_in_playground(entry)
                        imgui.same_line()
                        if imgui.button(f"重新下载##redl_{cm.key}"):
                            self.hub.start_download(
                                cm.repo_id,
                                cm.files,
                                primary_file=cm.primary_file,
                                model_key=cm.key,
                                model_name=cm.name,
                                task_tag=cm.task,
                                description=cm.description,
                                on_done=self._on_download_done,
                            )
                            self._sub_tabs.select("downloads")
                            self.app.toast(f"开始重新下载「{cm.name}」", "info")
                    else:
                        with accent_button(th):
                            imgui.begin_disabled(is_downloading)
                            lbl = f"下载中...##dl_{cm.key}" if is_downloading else f"一键下载##dl_{cm.key}"
                            if imgui.button(lbl):
                                self.hub.start_download(
                                    cm.repo_id,
                                    cm.files,
                                    primary_file=cm.primary_file,
                                    model_key=cm.key,
                                    model_name=cm.name,
                                    task_tag=cm.task,
                                    description=cm.description,
                                    on_done=self._on_download_done,
                                )
                                self._sub_tabs.select("downloads")
                                self.app.toast(f"开始下载「{cm.name}」", "info")
                            imgui.end_disabled()
                    imgui.same_line()
                    if imgui.button(f"查看仓库文件##ins_{cm.key}"):
                        self._sub_tabs.select("search")
                        self._on_select_hit([HFModelHit(repo_id=cm.repo_id, pipeline_tag=cm.task)])
        imgui.end_child()

    def _render_search_page(self) -> None:
        if self._search_err:
            imgui.text_colored(current_theme().red, self._search_err)
        avail = imgui.get_content_region_avail()
        self._search_split.render(avail.x, avail.y)

    def _render_search_results(self) -> None:
        self._hits_table.render(self._hits, height=imgui.get_content_region_avail().y)

    def _render_repo_inspector(self) -> None:
        th = current_theme()
        if not self._selected_repo:
            imgui.text_colored(th.text_muted, "在左侧点击任意 Hugging Face 仓库查看其 ONNX 文件列表。")
            return
        imgui.text(self._selected_repo)
        if self._loading_files:
            imgui.text_colored(th.accent, "正在加载仓库文件列表...")
            return
        if self._repo_err:
            imgui.text_colored(th.red, self._repo_err)
            return

        selected = [f for f in self._repo_files if f.selected]
        total_mb = sum(f.size_mb for f in selected)
        with success_button(th):
            imgui.begin_disabled(not selected)
            if imgui.button(f"下载已选文件 ({len(selected)} 个, {total_mb:.1f} MB)"):
                primary = next((f.path for f in selected if f.path.lower().endswith(".onnx")), "")
                self.hub.start_download(
                    self._selected_repo,
                    [f.path for f in selected],
                    primary_file=primary,
                    model_name=self._selected_repo.split("/")[-1],
                    on_done=self._on_download_done,
                )
                self._sub_tabs.select("downloads")
                self.app.toast(f"已加入下载队列: {self._selected_repo}", "info")
            imgui.end_disabled()

        imgui.separator()
        if imgui.begin_child("##repo_files_scroll", imgui.ImVec2(0.0, 260.0), imgui.ChildFlags_.borders):
            for f in self._repo_files:
                c, nv = imgui.checkbox(f"{f.path} ({f.size_mb:.2f} MB)##rf_{f.path}", f.selected)
                if c:
                    f.selected = nv
        imgui.end_child()

        if self._repo_readme:
            imgui.spacing()
            imgui.text_colored(th.text_muted, "README 摘要:")
            imgui.input_text_multiline(
                "##repo_rm",
                self._repo_readme,
                imgui.ImVec2(-1.0, max(90.0, imgui.get_content_region_avail().y)),
                imgui.InputTextFlags_.read_only,
            )

    def _render_downloads(self) -> None:
        th = current_theme()
        tasks = self.hub.list_tasks()
        if not tasks:
            imgui.text_colored(th.text_muted, "当前没有下载任务。你可以在「精选测试模型」或「在线搜索」中发起下载。")
            return

        if imgui.begin_child("##downloads_scroll", imgui.ImVec2(0.0, 0.0), imgui.ChildFlags_.none):
            for t in tasks:
                tone = {"done": "ok", "error": "err", "downloading": "info", "cancelled": "warn"}.get(t.status, "muted")
                with Card(f"##dl_card_{t.id}", f"{t.model_name} ({t.repo_id})"):
                    StatusBadge(t.status.upper(), tone=tone).render()  # type: ignore[arg-type]
                    if t.current_file and t.status == "downloading":
                        imgui.same_line()
                        imgui.text_colored(th.text_muted, f"{t.current_file}  |  {t.speed_mbps:.2f} MB/s")
                    imgui.progress_bar(float(t.progress), imgui.ImVec2(-1.0, 18.0), f"{t.progress * 100:.0f}%")
                    if t.error:
                        imgui.text_colored(th.red, t.error)
                    if t.status == "downloading":
                        with danger_button(th):
                            if imgui.small_button(f"取消下载##can_{t.id}"):
                                t.cancel_requested = True
                    elif t.status == "done" and t.registered_entry is not None:
                        with teal_button(th):
                            if imgui.small_button(f"立即加载到游乐场##load_{t.id}"):
                                self.app.open_model_in_playground(t.registered_entry)
        imgui.end_child()
