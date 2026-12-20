"""ONNX Runtime multi-provider session manager and benchmarking."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import get_config
from .introspect import ModelSpec, inspect_onnx_model


@dataclass
class BenchmarkResult:
    provider: str
    warmup_runs: int
    measured_runs: int
    latencies_ms: list[float] = field(default_factory=list)
    mean_ms: float = 0.0
    median_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    p95_ms: float = 0.0
    fps: float = 0.0
    error: str = ""


class RuntimeManager:
    """Caches InferenceSessions and manages CUDA / DirectML / CPU provider selection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[tuple[str, str], Any] = {}
        self._specs: dict[str, ModelSpec] = {}
        self._ort_available: bool | None = None
        self._available_providers: list[str] = []
        self._last_fallback_note: str = ""
        self._detect_providers()

    def _detect_providers(self) -> None:
        try:
            import onnxruntime as ort
            self._ort_available = True
            self._available_providers = list(ort.get_available_providers())
        except Exception:
            self._ort_available = False
            self._available_providers = []

    @property
    def is_available(self) -> bool:
        return bool(self._ort_available)

    @property
    def available_providers(self) -> list[str]:
        return list(self._available_providers)

    @property
    def last_fallback_note(self) -> str:
        return self._last_fallback_note

    def provider_choices(self) -> list[tuple[str, str]]:
        """Returns [(mode_key, display_label), ...]."""
        choices = [("auto", "自动 (优先 GPU)")]
        if "CUDAExecutionProvider" in self._available_providers:
            choices.append(("cuda", "CUDA (RTX GPU)"))
        if "DmlExecutionProvider" in self._available_providers:
            choices.append(("directml", "DirectML (GPU)"))
        choices.append(("cpu", "CPU"))
        return choices

    def resolve_providers(self, mode: str | None = None) -> list[str]:
        mode = (mode or get_config().runtime.preferred_provider or "auto").lower()
        avail = self._available_providers
        if mode == "cuda" and "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if mode == "directml" and "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        if mode == "cpu":
            return ["CPUExecutionProvider"]
        # auto
        ordered: list[str] = []
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
            if p in avail:
                ordered.append(p)
        return ordered or ["CPUExecutionProvider"]

    def get_session(self, model_path: str, provider_mode: str | None = None) -> tuple[Any, list[str]]:
        """Load or reuse an InferenceSession. Returns (session, active_providers)."""
        norm_path = os.path.abspath(model_path)
        mode = (provider_mode or get_config().runtime.preferred_provider or "auto").lower()
        cache_key = (norm_path, mode)

        with self._lock:
            if cache_key in self._sessions:
                sess = self._sessions[cache_key]
                return sess, list(sess.get_providers())

        import onnxruntime as ort

        cfg = get_config().runtime
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if cfg.intra_op_threads > 0:
            so.intra_op_num_threads = cfg.intra_op_threads
        if cfg.inter_op_threads > 0:
            so.inter_op_num_threads = cfg.inter_op_threads

        providers = self.resolve_providers(mode)
        self._last_fallback_note = ""

        try:
            sess = ort.InferenceSession(norm_path, sess_options=so, providers=providers)
            active = list(sess.get_providers())
            if providers[0] != "CPUExecutionProvider" and active == ["CPUExecutionProvider"]:
                self._last_fallback_note = f"{providers[0]} 不可用（可能缺少 CUDA/cuDNN 运行库），已自动回退到 CPU"
        except Exception as exc:
            if providers != ["CPUExecutionProvider"]:
                self._last_fallback_note = f"{providers[0]} 初始化失败，已自动回退到 CPU: {exc}"
                sess = ort.InferenceSession(norm_path, sess_options=so, providers=["CPUExecutionProvider"])
                active = list(sess.get_providers())
            else:
                raise

        with self._lock:
            self._sessions[cache_key] = sess
            self._specs[norm_path] = inspect_onnx_model(norm_path, session=sess)
        return sess, active

    def get_spec(self, model_path: str, force_refresh: bool = False) -> ModelSpec:
        norm_path = os.path.abspath(model_path)
        with self._lock:
            if not force_refresh and norm_path in self._specs:
                return self._specs[norm_path]
        spec = inspect_onnx_model(norm_path)
        with self._lock:
            self._specs[norm_path] = spec
        return spec

    def clear_cache(self, model_path: str | None = None) -> None:
        with self._lock:
            if model_path is None:
                self._sessions.clear()
                self._specs.clear()
            else:
                norm_path = os.path.abspath(model_path)
                for k in [k for k in self._sessions if k[0] == norm_path]:
                    self._sessions.pop(k, None)
                self._specs.pop(norm_path, None)

    def make_dummy_feed(self, spec: ModelSpec) -> dict[str, np.ndarray]:
        dtype_map = {
            "float": np.float32,
            "float16": np.float16,
            "double": np.float64,
            "int64": np.int64,
            "int32": np.int32,
            "int16": np.int16,
            "int8": np.int8,
            "uint8": np.uint8,
            "bool": np.bool_,
        }
        feed: dict[str, np.ndarray] = {}
        for inp in spec.inputs:
            np_dt = dtype_map.get(inp.short_dtype, np.float32)
            shape = inp.concrete_shape(default_dynamic=224 if inp.rank == 4 else 16)
            if np.issubdtype(np_dt, np.floating):
                arr = np.random.rand(*shape).astype(np_dt)
            elif np_dt is np.bool_:
                arr = np.zeros(shape, dtype=np_dt)
            else:
                arr = np.ones(shape, dtype=np_dt)
            feed[inp.name] = arr
        return feed

    def benchmark(
        self,
        model_path: str,
        provider_mode: str = "auto",
        warmup: int = 3,
        runs: int = 20,
        feed: dict[str, np.ndarray] | None = None,
        on_step: Any = None,
    ) -> BenchmarkResult:
        res = BenchmarkResult(provider=provider_mode, warmup_runs=warmup, measured_runs=runs)
        try:
            sess, active = self.get_session(model_path, provider_mode=provider_mode)
            res.provider = active[0] if active else provider_mode
            spec = self.get_spec(model_path)
            if feed is None:
                feed = self.make_dummy_feed(spec)
            for _ in range(max(0, warmup)):
                sess.run(None, feed)
            lats: list[float] = []
            for i in range(max(1, runs)):
                t0 = time.perf_counter()
                sess.run(None, feed)
                dt = (time.perf_counter() - t0) * 1000.0
                lats.append(dt)
                if on_step is not None:
                    on_step(i + 1, runs, dt)
            arr = np.array(lats, dtype=np.float64)
            res.latencies_ms = lats
            res.mean_ms = float(np.mean(arr))
            res.median_ms = float(np.median(arr))
            res.min_ms = float(np.min(arr))
            res.max_ms = float(np.max(arr))
            res.p95_ms = float(np.percentile(arr, 95))
            res.fps = 1000.0 / res.mean_ms if res.mean_ms > 1e-6 else 0.0
        except Exception as exc:
            res.error = str(exc)
        return res


_MANAGER: RuntimeManager | None = None


def get_runtime_manager() -> RuntimeManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = RuntimeManager()
    return _MANAGER
