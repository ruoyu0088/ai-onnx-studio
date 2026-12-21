"""Local ONNX model registry: tracks downloaded and imported models + links to model_uis/."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import get_config


def slugify_model_key(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "onnx_model"


@dataclass
class ModelEntry:
    key: str
    name: str
    model_path: str
    source: str = "local"  # "local" | "huggingface" | "curated" | "pipeline"
    repo_id: str = ""
    task: str = ""
    description: str = ""
    file_size_bytes: int = 0
    added_at: float = field(default_factory=time.time)
    last_used_at: float = 0.0
    tags: list[str] = field(default_factory=list)
    is_pipeline: bool = False
    required_models: list[str] = field(default_factory=list)

    @property
    def model_dir(self) -> str:
        return os.path.dirname(self.model_path) if self.model_path else ""

    @property
    def exists(self) -> bool:
        if self.is_pipeline:
            return self.has_custom_ui
        return bool(self.model_path and os.path.isfile(self.model_path))

    @property
    def size_mb(self) -> float:
        if self.file_size_bytes > 0:
            return self.file_size_bytes / (1024.0 * 1024.0)
        if self.exists:
            try:
                self.file_size_bytes = os.path.getsize(self.model_path)
                return self.file_size_bytes / (1024.0 * 1024.0)
            except OSError:
                return 0.0
        return 0.0

    @property
    def ui_script_path(self) -> Path:
        return get_config().model_uis_root / f"{self.key}.py"

    @property
    def has_custom_ui(self) -> bool:
        return self.ui_script_path.is_file()


class ModelRegistry:
    """Persistent registry of local/downloaded ONNX models."""

    def __init__(self) -> None:
        self._entries: dict[str, ModelEntry] = {}
        self.load()
        self.scan_directories()
        self.ensure_builtin_pipelines()

    @property
    def registry_path(self) -> Path:
        return get_config().models_root / "registry.json"

    def load(self) -> None:
        self._entries.clear()
        p = self.registry_path
        if not p.is_file():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for item in data.get("models", []):
                entry = ModelEntry(
                    key=str(item.get("key", "")),
                    name=str(item.get("name", "")),
                    model_path=str(item.get("model_path", "")),
                    source=str(item.get("source", "local")),
                    repo_id=str(item.get("repo_id", "")),
                    task=str(item.get("task", "")),
                    description=str(item.get("description", "")),
                    file_size_bytes=int(item.get("file_size_bytes", 0)),
                    added_at=float(item.get("added_at", time.time())),
                    last_used_at=float(item.get("last_used_at", 0.0)),
                    tags=list(item.get("tags", []) or []),
                    is_pipeline=bool(item.get("is_pipeline", False)),
                    required_models=list(item.get("required_models", []) or []),
                )
                if entry.key and (entry.model_path or entry.is_pipeline):
                    self._entries[entry.key] = entry
        except Exception:
            pass

    def save(self) -> None:
        p = self.registry_path
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "models": [asdict(e) for e in self.list_models()],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_models(self) -> list[ModelEntry]:
        items = list(self._entries.values())
        items.sort(key=lambda e: (not e.exists, -e.last_used_at, e.name.lower()))
        return items

    def get(self, key: str) -> ModelEntry | None:
        return self._entries.get(key)

    def find_by_path(self, model_path: str) -> ModelEntry | None:
        norm = os.path.normcase(os.path.abspath(model_path))
        for e in self._entries.values():
            if os.path.normcase(os.path.abspath(e.model_path)) == norm:
                return e
        return None

    def register(
        self,
        model_path: str,
        *,
        key: str = "",
        name: str = "",
        source: str = "local",
        repo_id: str = "",
        task: str = "",
        description: str = "",
        tags: list[str] | None = None,
    ) -> ModelEntry:
        abs_path = os.path.abspath(model_path)
        existing = self.find_by_path(abs_path)
        if existing is not None:
            if key:
                desired_key = slugify_model_key(key)
                if desired_key and desired_key != existing.key and desired_key not in self._entries:
                    self._entries.pop(existing.key, None)
                    existing.key = desired_key
                    self._entries[desired_key] = existing
            if name:
                existing.name = name
            if source and source != "local":
                existing.source = source
            if repo_id:
                existing.repo_id = repo_id
            if task:
                existing.task = task
            if description:
                existing.description = description
            if tags:
                for t in tags:
                    if t not in existing.tags:
                        existing.tags.append(t)
            if os.path.isfile(abs_path):
                existing.file_size_bytes = os.path.getsize(abs_path)
            self.save()
            return existing

        p = Path(abs_path)
        stem = p.stem
        parent_name = p.parent.name
        if not key:
            if stem.lower() in ("model", "model.int8", "model_quantized", "model_fp16") and parent_name:
                key = slugify_model_key(f"{parent_name}_{stem}")
            else:
                key = slugify_model_key(stem)
        else:
            key = slugify_model_key(key)

        base_key = key
        idx = 2
        while key in self._entries:
            key = f"{base_key}_{idx}"
            idx += 1

        if not name:
            if stem.lower().startswith("model") and parent_name:
                name = f"{parent_name} ({p.name})"
            else:
                name = p.stem

        size = os.path.getsize(abs_path) if os.path.isfile(abs_path) else 0
        entry = ModelEntry(
            key=key,
            name=name,
            model_path=abs_path,
            source=source,
            repo_id=repo_id,
            task=task,
            description=description,
            file_size_bytes=size,
            tags=list(tags or []),
        )
        self._entries[entry.key] = entry
        self.save()
        return entry

    def mark_used(self, key: str) -> None:
        e = self._entries.get(key)
        if e is not None:
            e.last_used_at = time.time()
            self.save()

    def remove(self, key: str) -> bool:
        if key in self._entries:
            self._entries.pop(key, None)
            self.save()
            return True
        return False

    def ensure_builtin_pipelines(self) -> None:
        """Register built-in multi-model pipelines."""
        pipelines = [
            ModelEntry(
                key="meeting_diarization_asr",
                name="[管线] 多人会议说话人分离 + 中/日语识别",
                model_path="",
                source="pipeline",
                task="speaker-diarization-asr",
                description="组合 Pyannote 说话人切分 + 3D-Speaker CAM++ 声纹聚类 + SenseVoice/Paraformer 语音识别，支持选择中文或日语输出带说话人标签的会议纪要。",
                tags=["pipeline", "diarization", "asr", "zh", "ja"],
                is_pipeline=True,
                required_models=["pyannote_seg_3", "speaker_titanet", "speaker_campplus", "whisper_turbo", "whisper_small", "sensevoice_small", "paraformer_asr"],
            ),
            ModelEntry(
                key="multi_image_watermark_remove",
                name="[管线] 多图统计反推无损去平铺水印",
                model_path="",
                source="pipeline",
                task="watermark-removal",
                description="读取同网站多张带固定半透明平铺水印的图片，通过像素统计中位数反推水印模板并做线性逆运算无损还原底图，可选联动 LaMa 精修残影。",
                tags=["pipeline", "vision", "restoration", "watermark"],
                is_pipeline=True,
                required_models=["lama_inpaint"],
            ),
            ModelEntry(
                key="image_to_svg_pipeline",
                name="[管线] AI 抠图/超分 + VTracer 图像转 SVG 矢量",
                model_path="",
                source="pipeline",
                task="image-to-svg",
                description="可选联动 RMBG-1.4 自动抠图去背景、Swin2SR 2x 清晰化锐化，再经 Rust 高速 VTracer 引擎将 Logo、插画或真人照片精准转换为彩色/单色贝塞尔 SVG 矢量图。",
                tags=["pipeline", "vision", "svg", "vector"],
                is_pipeline=True,
                required_models=["rmbg_1_4", "swin2sr_classical_x2"],
            ),
        ]
        changed = False
        for pl in pipelines:
            if pl.key not in self._entries:
                self._entries[pl.key] = pl
                changed = True
            else:
                # Keep pipeline metadata fresh
                cur = self._entries[pl.key]
                cur.is_pipeline = True
                cur.required_models = pl.required_models
        if changed:
            self.save()

    def scan_directories(self) -> int:
        """Scan models_root and configured local_scan_dirs for .onnx files."""
        cfg = get_config()
        dirs_to_scan: list[Path] = [cfg.models_root]
        for raw in cfg.paths.local_scan_dirs:
            p = cfg.resolve_path(raw)
            if p.is_dir():
                dirs_to_scan.append(p)

        added = 0
        # First, auto-reconcile any curated model folders under models/<curated_key>/
        curated_dirs: set[str] = set()
        try:
            from .hub import CURATED_MODELS
            for cm in CURATED_MODELS:
                cm_dir = (cfg.models_root / cm.key).resolve()
                if cm_dir.is_dir():
                    curated_dirs.add(os.path.normcase(str(cm_dir)))
                    prim = cm_dir / cm.primary_file
                    if prim.is_file():
                        self.register(
                            str(prim),
                            key=cm.key,
                            name=cm.name,
                            source="huggingface",
                            repo_id=cm.repo_id,
                            task=cm.task,
                            description=cm.description,
                            tags=["huggingface", cm.task] if cm.task else ["huggingface"],
                        )
        except Exception:
            pass

        # Collect directories already owned by registered multi-file models under models/
        models_root_norm = os.path.normcase(str(cfg.models_root.resolve()))
        owned_dirs: set[str] = set(curated_dirs)
        for e in self._entries.values():
            if not e.model_path:
                continue
            ep = os.path.normcase(os.path.abspath(e.model_path))
            if ep.startswith(models_root_norm + os.sep):
                rel_first = ep[len(models_root_norm) + 1 :].split(os.sep, 1)[0]
                if rel_first:
                    owned_dirs.add(os.path.join(models_root_norm, rel_first))

        known_presets: dict[str, tuple[str, str, str, str]] = {
            "yunet.onnx": ("yunet", "YuNet 人脸检测", "face-detection", "OpenCV YuNet 轻量级人脸检测与五官关键点模型"),
            "vittrack.onnx": ("vittrack", "ViTTrack 目标跟踪", "object-tracking", "OpenCV ViTTrack 单目标视觉跟踪模型"),
            "model.int8.onnx": ("paraformer_asr", "Paraformer 中文离线语音识别", "asr", "sherpa-onnx Paraformer 离线中英文语音识别模型"),
        }

        for root in dirs_to_scan:
            if not root.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(root):
                dp_norm = os.path.normcase(os.path.abspath(dirpath))
                # Skip scanning inside already-owned multi-file model folders (prevents registering companion sub-graphs)
                if any(dp_norm == od or dp_norm.startswith(od + os.sep) for od in owned_dirs):
                    continue
                for fn in filenames:
                    if not fn.lower().endswith(".onnx"):
                        continue
                    full = os.path.join(dirpath, fn)
                    if self.find_by_path(full) is not None:
                        continue
                    lower_fn = fn.lower()
                    if lower_fn in known_presets:
                        preset_key, pname, ptask, pdesc = known_presets[lower_fn]
                        # Special guard so only paraformer directory gets paraformer_asr key
                        if lower_fn == "model.int8.onnx" and "paraformer" not in dirpath.lower():
                            self.register(full, source="local")
                        else:
                            self.register(
                                full,
                                key=preset_key,
                                name=pname,
                                source="local",
                                task=ptask,
                                description=pdesc,
                                tags=["builtin-local", ptask],
                            )
                    else:
                        self.register(full, source="local")
                    added += 1
        return added


_REGISTRY: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = ModelRegistry()
    return _REGISTRY
