"""Configuration loader and saver for AI ONNX Studio."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass
class PathsConfig:
    models_dir: str = "models"
    model_uis_dir: str = "model_uis"
    local_scan_dirs: list[str] = field(default_factory=list)


@dataclass
class HubConfig:
    endpoint_mode: str = "official"  # "official" | "mirror" | "custom"
    custom_endpoint: str = ""
    proxy: str = ""
    timeout_sec: int = 25

    @property
    def base_url(self) -> str:
        if self.endpoint_mode == "mirror":
            return "https://hf-mirror.com"
        if self.endpoint_mode == "custom" and self.custom_endpoint.strip():
            return self.custom_endpoint.strip().rstrip("/")
        return "https://huggingface.co"


@dataclass
class RuntimeConfig:
    preferred_provider: str = "auto"  # "auto" | "cuda" | "directml" | "cpu"
    intra_op_threads: int = 0
    inter_op_threads: int = 0


@dataclass
class UIConfig:
    language: str = "zh"
    default_theme: str = "dark"


@dataclass
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    hub: HubConfig = field(default_factory=HubConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    def resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p.resolve()

    @property
    def models_root(self) -> Path:
        p = self.resolve_path(self.paths.models_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def model_uis_root(self) -> Path:
        p = self.resolve_path(self.paths.model_uis_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


_CONFIG: AppConfig | None = None


def _load_config() -> AppConfig:
    cfg = AppConfig()
    if not CONFIG_PATH.is_file():
        return cfg
    try:
        with open(CONFIG_PATH, "rb") as f:
            data = tomllib.load(f)
    except Exception:
        return cfg

    paths = data.get("paths", {})
    cfg.paths.models_dir = str(paths.get("models_dir", cfg.paths.models_dir))
    cfg.paths.model_uis_dir = str(paths.get("model_uis_dir", cfg.paths.model_uis_dir))
    scan = paths.get("local_scan_dirs", [])
    if isinstance(scan, list):
        cfg.paths.local_scan_dirs = [str(x) for x in scan if str(x).strip()]

    hub = data.get("hub", {})
    cfg.hub.endpoint_mode = str(hub.get("endpoint_mode", cfg.hub.endpoint_mode))
    cfg.hub.custom_endpoint = str(hub.get("custom_endpoint", cfg.hub.custom_endpoint))
    cfg.hub.proxy = str(hub.get("proxy", cfg.hub.proxy))
    cfg.hub.timeout_sec = int(hub.get("timeout_sec", cfg.hub.timeout_sec))

    rt = data.get("runtime", {})
    cfg.runtime.preferred_provider = str(rt.get("preferred_provider", cfg.runtime.preferred_provider))
    cfg.runtime.intra_op_threads = int(rt.get("intra_op_threads", cfg.runtime.intra_op_threads))
    cfg.runtime.inter_op_threads = int(rt.get("inter_op_threads", cfg.runtime.inter_op_threads))

    ui = data.get("ui", {})
    cfg.ui.language = str(ui.get("language", cfg.ui.language))
    cfg.ui.default_theme = str(ui.get("default_theme", cfg.ui.default_theme))
    return cfg


def get_config() -> AppConfig:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = _load_config()
    return _CONFIG


def reload_config() -> AppConfig:
    global _CONFIG
    _CONFIG = _load_config()
    return _CONFIG


def _toml_str(s: str) -> str:
    return '"' + s.replace("\\", "/").replace('"', '\\"') + '"'


def save_config(cfg: AppConfig | None = None) -> None:
    cfg = cfg or get_config()
    lines = [
        "# AI ONNX Studio 配置文件",
        "# 相对路径基于项目根目录解析",
        "",
        "[paths]",
        f"models_dir = {_toml_str(cfg.paths.models_dir)}",
        f"model_uis_dir = {_toml_str(cfg.paths.model_uis_dir)}",
        "local_scan_dirs = [",
    ]
    for d in cfg.paths.local_scan_dirs:
        lines.append(f"    {_toml_str(d)},")
    lines += [
        "]",
        "",
        "[hub]",
        f"endpoint_mode = {_toml_str(cfg.hub.endpoint_mode)}",
        f"custom_endpoint = {_toml_str(cfg.hub.custom_endpoint)}",
        f"proxy = {_toml_str(cfg.hub.proxy)}",
        f"timeout_sec = {int(cfg.hub.timeout_sec)}",
        "",
        "[runtime]",
        f"preferred_provider = {_toml_str(cfg.runtime.preferred_provider)}",
        f"intra_op_threads = {int(cfg.runtime.intra_op_threads)}",
        f"inter_op_threads = {int(cfg.runtime.inter_op_threads)}",
        "",
        "[ui]",
        f"language = {_toml_str(cfg.ui.language)}",
        f"default_theme = {_toml_str(cfg.ui.default_theme)}",
        "",
    ]
    os.makedirs(CONFIG_PATH.parent, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
