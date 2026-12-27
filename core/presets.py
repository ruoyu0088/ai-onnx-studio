"""Per-model widget preset storage (named presets, last-used auto-memory, and JSON import/export)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT

PRESETS_DIR = PROJECT_ROOT / "presets"


def _preset_file(model_key: str) -> Path:
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    return PRESETS_DIR / f"{model_key}.json"


def _load_raw(model_key: str) -> dict[str, Any]:
    p = _preset_file(model_key)
    if not p.is_file():
        return {"model_key": model_key, "last": None, "presets": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("model_key", model_key)
            data.setdefault("last", None)
            data.setdefault("presets", {})
            return data
    except Exception:
        pass
    return {"model_key": model_key, "last": None, "presets": {}}


def _save_raw(model_key: str, data: dict[str, Any]) -> None:
    p = _preset_file(model_key)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def list_presets(model_key: str) -> list[str]:
    data = _load_raw(model_key)
    return sorted(str(k) for k in (data.get("presets") or {}).keys())


def save_preset(model_key: str, name: str, values: dict[str, Any]) -> None:
    data = _load_raw(model_key)
    presets = data.setdefault("presets", {})
    presets[name.strip() or "默认预设"] = {
        "saved_at": time.time(),
        "values": values,
    }
    _save_raw(model_key, data)


def load_preset(model_key: str, name: str) -> dict[str, Any] | None:
    data = _load_raw(model_key)
    entry = (data.get("presets") or {}).get(name)
    if isinstance(entry, dict) and isinstance(entry.get("values"), dict):
        return dict(entry["values"])
    return None


def delete_preset(model_key: str, name: str) -> bool:
    data = _load_raw(model_key)
    presets = data.get("presets") or {}
    if name in presets:
        presets.pop(name, None)
        _save_raw(model_key, data)
        return True
    return False


def save_last_state(model_key: str, values: dict[str, Any]) -> None:
    data = _load_raw(model_key)
    data["last"] = {"saved_at": time.time(), "values": values}
    _save_raw(model_key, data)


def load_last_state(model_key: str) -> dict[str, Any] | None:
    data = _load_raw(model_key)
    last = data.get("last")
    if isinstance(last, dict) and isinstance(last.get("values"), dict):
        return dict(last["values"])
    return None


def export_preset_file(path: str, model_key: str, model_name: str, values: dict[str, Any]) -> str:
    if not path.lower().endswith(".json"):
        path += ".json"
    payload = {
        "schema": "ai_onnx_studio_preset_v1",
        "model_key": model_key,
        "model_name": model_name,
        "saved_at": time.time(),
        "values": values,
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def import_preset_file(path: str) -> tuple[str, dict[str, Any]]:
    """Returns (model_key, values_dict)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("预设 JSON 格式无效")
    values = data.get("values")
    if not isinstance(values, dict):
        # Also support plain key->value dict JSON
        values = data
    return str(data.get("model_key", "")), dict(values)


_RECENT_AUDIO_FILE = PRESETS_DIR / "_recent_audio.json"
_RECENT_AUDIO_CACHE: list[str] | None = None


def list_recent_audio(max_items: int = 20) -> list[str]:
    """Return recently used existing audio file paths (newest first)."""
    global _RECENT_AUDIO_CACHE
    if _RECENT_AUDIO_CACHE is None:
        items: list[str] = []
        if _RECENT_AUDIO_FILE.is_file():
            try:
                raw = json.loads(_RECENT_AUDIO_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    items = [str(p) for p in raw if isinstance(p, str) and Path(p).is_file()]
            except Exception:
                items = []
        _RECENT_AUDIO_CACHE = items
    return list(_RECENT_AUDIO_CACHE[:max_items])


def record_recent_audio(path: str, max_items: int = 20) -> None:
    """Record a loaded audio file path at the front of the recent audio history."""
    global _RECENT_AUDIO_CACHE
    if not path:
        return
    try:
        norm = str(Path(path).resolve())
    except Exception:
        norm = str(path)
    if not Path(norm).is_file():
        return
    cur = list_recent_audio(max_items * 2)
    low_norm = norm.lower()
    cur = [p for p in cur if p.lower() != low_norm and Path(p).is_file()]
    cur.insert(0, norm)
    cur = cur[:max_items]
    _RECENT_AUDIO_CACHE = cur
    try:
        PRESETS_DIR.mkdir(parents=True, exist_ok=True)
        _RECENT_AUDIO_FILE.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
