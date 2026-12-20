"""ONNX Runtime multi-provider session manager and benchmarking."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import get_config
from .introspect import ModelSpec, TensorSpec, inspect_onnx_model

_CUDA_DLLS_PRELOADED = False
_DLL_DIR_HANDLES: list[Any] = []


def ensure_cuda_dlls_preloaded() -> None:
    """Register NVIDIA CUDA/cuDNN wheel DLL directories and call ort.preload_dlls() once."""
    global _CUDA_DLLS_PRELOADED
    if _CUDA_DLLS_PRELOADED:
        return
    _CUDA_DLLS_PRELOADED = True
    try:
        import site
        import onnxruntime as ort

        extra_dirs: list[str] = []
        for sp in site.getsitepackages():
            nv_root = os.path.join(sp, "nvidia")
            if not os.path.isdir(nv_root):
                continue
            for sub in os.listdir(nv_root):
                for rel in (("bin", "x86_64"), ("bin",)):
                    cand = os.path.join(nv_root, sub, *rel)
                    if os.path.isdir(cand) and cand not in extra_dirs:
                        extra_dirs.append(cand)

        if extra_dirs:
            cur_path = os.environ.get("PATH", "")
            to_prepend = [d for d in extra_dirs if d.lower() not in cur_path.lower()]
            if to_prepend:
                os.environ["PATH"] = os.pathsep.join(to_prepend) + os.pathsep + cur_path
            if hasattr(os, "add_dll_directory"):
                for d in extra_dirs:
                    try:
                        _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
                    except OSError:
                        pass

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=True)
    except Exception:
        pass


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
        self._spec_cache_disk: dict[str, dict[str, Any]] = {}
        self._load_spec_cache_disk()
        self._detect_providers()

    @property
    def _spec_cache_path(self) -> Path:
        return get_config().models_root / "spec_cache.json"

    def _load_spec_cache_disk(self) -> None:
        p = self._spec_cache_path
        if not p.is_file():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._spec_cache_disk = data
        except Exception:
            self._spec_cache_disk = {}

    def _save_spec_cache_disk(self) -> None:
        p = self._spec_cache_path
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self._spec_cache_disk, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _spec_from_disk(self, norm_path: str) -> ModelSpec | None:
        if not os.path.isfile(norm_path):
            return None
        st = os.stat(norm_path)
        entry = self._spec_cache_disk.get(norm_path)
        if not isinstance(entry, dict):
            return None
        if entry.get("size") != st.st_size or abs(float(entry.get("mtime", 0.0)) - st.st_mtime) > 1.0:
            return None
        try:
            return ModelSpec(
                model_path=norm_path,
                file_size_bytes=int(entry.get("size", 0)),
                inputs=[TensorSpec(t["name"], t["shape"], t["dtype"]) for t in entry.get("inputs", [])],
                outputs=[TensorSpec(t["name"], t["shape"], t["dtype"]) for t in entry.get("outputs", [])],
                producer_name=str(entry.get("producer_name", "")),
                graph_name=str(entry.get("graph_name", "")),
                description=str(entry.get("description", "")),
                domain=str(entry.get("domain", "")),
                version=int(entry.get("version", 0)),
                custom_metadata=dict(entry.get("custom_metadata", {})),
                sibling_files=list(entry.get("sibling_files", [])),
                readme_excerpt=str(entry.get("readme_excerpt", "")),
            )
        except Exception:
            return None

    def _store_spec_disk(self, norm_path: str, spec: ModelSpec) -> None:
        if spec.error or not os.path.isfile(norm_path):
            return
        try:
            st = os.stat(norm_path)
            self._spec_cache_disk[norm_path] = {
                "size": st.st_size,
                "mtime": st.st_mtime,
                "inputs": [asdict(t) for t in spec.inputs],
                "outputs": [asdict(t) for t in spec.outputs],
                "producer_name": spec.producer_name,
                "graph_name": spec.graph_name,
                "description": spec.description,
                "domain": spec.domain,
                "version": spec.version,
                "custom_metadata": spec.custom_metadata,
                "sibling_files": spec.sibling_files,
                "readme_excerpt": spec.readme_excerpt,
            }
            self._save_spec_cache_disk()
        except Exception:
            pass

    def _detect_providers(self) -> None:
        try:
            ensure_cuda_dlls_preloaded()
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
        else:
            # Leave 2-4 cores free so Windows UI / OpenGL rendering never starves during CPU inference
            n_cpu = os.cpu_count() or 4
            so.intra_op_num_threads = max(1, n_cpu - (4 if n_cpu >= 12 else 2))
        if cfg.inter_op_threads > 0:
            so.inter_op_num_threads = cfg.inter_op_threads
        else:
            so.inter_op_num_threads = 1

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
            if not force_refresh:
                cached = self._spec_from_disk(norm_path)
                if cached is not None:
                    self._specs[norm_path] = cached
                    return cached
        spec = inspect_onnx_model(norm_path)
        with self._lock:
            self._specs[norm_path] = spec
            self._store_spec_disk(norm_path, spec)
        return spec

    def get_cached_spec_only(self, model_path: str) -> ModelSpec | None:
        """Fast non-blocking lookup: returns ModelSpec if already in memory or disk cache, else None."""
        norm_path = os.path.abspath(model_path)
        with self._lock:
            if norm_path in self._specs:
                return self._specs[norm_path]
            cached = self._spec_from_disk(norm_path)
            if cached is not None:
                self._specs[norm_path] = cached
                return cached
        return None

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
