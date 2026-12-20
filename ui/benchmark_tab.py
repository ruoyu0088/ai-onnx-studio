"""Benchmark tab: measure latency & FPS across CPU / CUDA / DirectML providers."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from imgui_bundle import imgui
from imgui_kit import (
    Card,
    Column,
    DataTable,
    MetricCard,
    Sparkline,
    accent_button,
    current_theme,
)

from core import BenchmarkResult, ModelEntry, get_registry, get_runtime_manager
from ui_sdk import SteppedSlider

if TYPE_CHECKING:
    from .app import AIOnnxStudioApp


class BenchmarkTab:
    def __init__(self, app: "AIOnnxStudioApp") -> None:
        self.app = app
        self._model_idx = 0
        self._prov_idx = 0
        self._warmup = SteppedSlider("bm_warmup", "预热次数 (Warmup)", min_val=0, max_val=20, default=3, step=1, is_int=True)
        self._runs = SteppedSlider("bm_runs", "测试轮次 (Runs)", min_val=5, max_val=200, default=25, step=5, is_int=True)
        self._running = False
        self._progress_txt = ""
        self._last_res: BenchmarkResult | None = None
        self._history: list[dict] = []

        self._card_mean = MetricCard("##bm_mean", "平均耗时", tone="accent", unit="ms")
        self._card_p95 = MetricCard("##bm_p95", "P95 耗时", tone="warn", unit="ms")
        self._card_fps = MetricCard("##bm_fps", "吞吐量", tone="ok", unit="FPS")
        self._spark = Sparkline("##bm_spark", tone="accent", fill_area=True, unit="ms")
        self._hist_table = DataTable[dict](
            "##bm_hist",
            [
                Column("model", "模型", lambda r: r["model"], stretch=True),
                Column("prov", "Provider", lambda r: r["provider"], width=170.0),
                Column("mean", "平均 (ms)", lambda r: f"{r['mean']:.2f}", width=95.0, align="right"),
                Column("p95", "P95 (ms)", lambda r: f"{r['p95']:.2f}", width=95.0, align="right"),
                Column("min", "最快 (ms)", lambda r: f"{r['min']:.2f}", width=95.0, align="right"),
                Column("fps", "FPS", lambda r: f"{r['fps']:.1f}", width=80.0, align="right"),
            ],
            empty_text="运行测速后在此对比不同模型或 CPU/GPU 的性能表现",
        )

    @property
    def is_busy(self) -> bool:
        return self._running

    def _run_bench(self, entry: ModelEntry, prov_mode: str) -> None:
        if self._running:
            return
        self._running = True
        self._progress_txt = "正在初始化会话并预热..."
        warmup = int(self._warmup.get_value())
        runs = int(self._runs.get_value())

        def _worker() -> None:
            try:
                rt = get_runtime_manager()
                res = rt.benchmark(
                    entry.model_path,
                    provider_mode=prov_mode,
                    warmup=warmup,
                    runs=runs,
                    on_step=lambda i, n, dt: setattr(self, "_progress_txt", f"测速进度: {i}/{n} ({dt:.1f} ms)"),
                )
                self._last_res = res
                if res.error:
                    self.app.log(f"测速失败 ({entry.name}): {res.error}", "err")
                    self.app.toast(f"测速失败: {res.error}", "err")
                else:
                    self._history.insert(0, {
                        "model": entry.name,
                        "provider": res.provider,
                        "mean": res.mean_ms,
                        "p95": res.p95_ms,
                        "min": res.min_ms,
                        "fps": res.fps,
                    })
                    self.app.log(f"测速完成: {entry.name} [{res.provider}] 平均 {res.mean_ms:.2f} ms ({res.fps:.1f} FPS)", "ok")
                    self.app.toast(f"测速完成: {res.mean_ms:.2f} ms ({res.fps:.1f} FPS)", "ok")
            finally:
                self._running = False
                self._progress_txt = ""

        threading.Thread(target=_worker, daemon=True).start()

    def render(self) -> None:
        th = current_theme()
        models = [m for m in get_registry().list_models() if m.exists]
        rt = get_runtime_manager()
        provs = rt.provider_choices()

        with Card("##bm_cfg", "性能基准测试（使用模型真实张量 Shape 生成随机输入进行纯推理测速）"):
            if not models:
                imgui.text_colored(th.text_muted, "暂无可用本地模型。")
                return
            self._model_idx = max(0, min(len(models) - 1, self._model_idx))
            self._prov_idx = max(0, min(len(provs) - 1, self._prov_idx))

            imgui.set_next_item_width(300.0)
            if imgui.begin_combo("测试模型##bm_m", models[self._model_idx].name):
                for i, m in enumerate(models):
                    if imgui.selectable(f"{m.name}##bm_{m.key}", i == self._model_idx)[0]:
                        self._model_idx = i
                imgui.end_combo()

            imgui.same_line()
            imgui.set_next_item_width(180.0)
            if imgui.begin_combo("推理设备##bm_p", provs[self._prov_idx][1]):
                for i, (_k, lbl) in enumerate(provs):
                    if imgui.selectable(lbl, i == self._prov_idx)[0]:
                        self._prov_idx = i
                imgui.end_combo()

            self._warmup.render()
            self._runs.render()

            imgui.spacing()
            with accent_button(th):
                imgui.begin_disabled(self._running)
                if imgui.button("测速中..." if self._running else "开始性能测速", imgui.ImVec2(160.0, 32.0)):
                    self._run_bench(models[self._model_idx], provs[self._prov_idx][0])
                imgui.end_disabled()
            if self._progress_txt:
                imgui.same_line()
                imgui.text_colored(th.accent, self._progress_txt)

        if self._last_res is not None and not self._last_res.error:
            avail_w = imgui.get_content_region_avail().x
            sp = imgui.get_style().item_spacing.x
            cw = max(140.0, (avail_w - sp * 2) / 3.0)
            self._card_mean.render(f"{self._last_res.mean_ms:.2f}", delta=f"最快 {self._last_res.min_ms:.2f} ms", width=cw)
            imgui.same_line()
            self._card_p95.render(f"{self._last_res.p95_ms:.2f}", delta=f"最慢 {self._last_res.max_ms:.2f} ms", width=cw)
            imgui.same_line()
            self._card_fps.render(f"{self._last_res.fps:.1f}", delta=self._last_res.provider, width=cw)

            if self._last_res.latencies_ms:
                with Card("##bm_curve", "单次推理耗时曲线 (ms)"):
                    self._spark.render(self._last_res.latencies_ms, width=-1.0, height=58.0)

        self._hist_table.render(self._history, height=max(140.0, imgui.get_content_region_avail().y))
