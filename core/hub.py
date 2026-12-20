"""Hugging Face Hub search, curated ONNX catalog, and resumable multi-file downloader."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from .config import get_config
from .registry import ModelEntry, get_registry, slugify_model_key


@dataclass
class CuratedModel:
    key: str
    name: str
    repo_id: str
    task: str
    files: list[str]
    primary_file: str
    size_hint: str
    description: str
    tags: list[str] = field(default_factory=list)


@dataclass
class HFModelHit:
    repo_id: str
    downloads: int = 0
    likes: int = 0
    pipeline_tag: str = ""
    tags: list[str] = field(default_factory=list)
    last_modified: str = ""


@dataclass
class HFRepoFile:
    path: str
    size_bytes: int = 0
    selected: bool = False

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024.0 * 1024.0)


@dataclass
class DownloadTask:
    id: str
    repo_id: str
    files: list[str]
    dest_dir: str
    primary_file: str = ""
    model_key: str = ""
    model_name: str = ""
    task_tag: str = ""
    description: str = ""
    status: str = "pending"  # "pending" | "downloading" | "done" | "error" | "cancelled"
    progress: float = 0.0
    current_file: str = ""
    bytes_done: int = 0
    bytes_total: int = 0
    speed_mbps: float = 0.0
    error: str = ""
    cancel_requested: bool = False
    registered_entry: ModelEntry | None = None


# Classic lightweight ONNX models hosted directly on Hugging Face for one-click testing
CURATED_MODELS: list[CuratedModel] = [
    CuratedModel(
        key="pyannote_seg_3",
        name="Pyannote 3.0 说话人切分 (多人会议必装 1/3)",
        repo_id="csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        task="speaker-diarization",
        files=["model.onnx"],
        primary_file="model.onnx",
        size_hint="~5.7 MB",
        description="多人会议说话人分离核心切分模型，配合 3D-Speaker 声纹模型使用。",
        tags=["audio", "diarization", "meeting"],
    ),
    CuratedModel(
        key="speaker_campplus",
        name="3D-Speaker CAM++ 中文声纹提取 (多人会议 2/3)",
        repo_id="csukuangfj/speaker-embedding-models",
        task="speaker-embedding",
        files=["3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"],
        primary_file="3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
        size_hint="~27 MB",
        description="阿里达摩院 CAM++ 中文声纹提取模型，中文多人会议区分度高。",
        tags=["audio", "diarization", "speaker-embedding", "chinese"],
    ),
    CuratedModel(
        key="speaker_titanet",
        name="NeMo TitaNet-Small 多语种声纹提取 (日语会议推荐)",
        repo_id="csukuangfj/speaker-embedding-models",
        task="speaker-embedding",
        files=["nemo_en_titanet_small.onnx"],
        primary_file="nemo_en_titanet_small.onnx",
        size_hint="~38 MB",
        description="NVIDIA NeMo TitaNet 跨语种声纹模型，在日语/多语种对话中分离效果比纯中文声纹更稳定。",
        tags=["audio", "diarization", "speaker-embedding", "japanese"],
    ),
    CuratedModel(
        key="whisper_turbo",
        name="Whisper-Large-v3-Turbo (日语/中文高精度 ASR 推荐)",
        repo_id="csukuangfj/sherpa-onnx-whisper-turbo",
        task="automatic-speech-recognition",
        files=["turbo-encoder.int8.onnx", "turbo-decoder.int8.onnx", "turbo-tokens.txt"],
        primary_file="turbo-encoder.int8.onnx",
        size_hint="~988 MB",
        description="OpenAI Whisper Large v3 Turbo 量化 ONNX 版，日语与中文识别准确率极高，支持会议管线直接调用。",
        tags=["audio", "asr", "japanese", "chinese", "whisper"],
    ),
    CuratedModel(
        key="whisper_small",
        name="Whisper-Small (日语/中文轻量高精度 ASR)",
        repo_id="csukuangfj/sherpa-onnx-whisper-small",
        task="automatic-speech-recognition",
        files=["small-encoder.int8.onnx", "small-decoder.int8.onnx", "small-tokens.txt"],
        primary_file="small-encoder.int8.onnx",
        size_hint="~358 MB",
        description="轻量版 Whisper-Small 量化 ONNX，体积仅为 Turbo 的 1/3，日语识别明显优于 SenseVoice-Small。",
        tags=["audio", "asr", "japanese", "chinese", "whisper"],
    ),
    CuratedModel(
        key="sensevoice_small",
        name="SenseVoice-Small 中/日语语音识别 (多人会议 3/3)",
        repo_id="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        task="automatic-speech-recognition",
        files=["model.int8.onnx", "tokens.txt"],
        primary_file="model.int8.onnx",
        size_hint="~228 MB",
        description="离线高速多语种语音识别（支持单独选择中文 zh 或日语 ja，自动加标点与数字规范化）。",
        tags=["audio", "asr", "chinese", "japanese"],
    ),
    CuratedModel(
        key="lama_inpaint",
        name="LaMa 图像修复 / 去水印 / 去杂物 (ONNX)",
        repo_id="Carve/LaMa-ONNX",
        task="image-to-image",
        files=["lama_fp32.onnx"],
        primary_file="lama_fp32.onnx",
        size_hint="~198 MB",
        description="大面积上下文图像修复模型，配合画笔涂抹或自动半透明水印 Mask 提取，可去除水印、文字、日期戳与照片杂物。",
        tags=["vision", "restoration", "inpainting"],
    ),
    CuratedModel(
        key="swin2sr_realworld_x4",
        name="Swin2SR 真实画质修复 + 4x 放大 (推荐)",
        repo_id="Xenova/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
        task="image-to-image",
        files=["onnx/model.onnx"],
        primary_file="onnx/model.onnx",
        size_hint="~50 MB",
        description="Transformer 架构真实低清图画质修复与 4 倍超分辨率放大，细节自然不油画，支持自定义分块大小与卷帘对比。",
        tags=["vision", "super-resolution", "restoration"],
    ),
    CuratedModel(
        key="swin2sr_classical_x2",
        name="Swin2SR 经典 2x 高清锐化放大",
        repo_id="Xenova/swin2SR-classical-sr-x2-64",
        task="image-to-image",
        files=["onnx/model.onnx"],
        primary_file="onnx/model.onnx",
        size_hint="~52 MB",
        description="适合清晰图/截图/文字做 2 倍高保真清晰放大，支持开关分块及自定义分块大小。",
        tags=["vision", "super-resolution"],
    ),
    CuratedModel(
        key="realesrgan_x4",
        name="Real-ESRGAN 4x 通用照片超分",
        repo_id="Meeperomi/RealESRGAN_x4-onnx",
        task="image-to-image",
        files=["RealESRGAN_x4.onnx"],
        primary_file="RealESRGAN_x4.onnx",
        size_hint="~66 MB",
        description="经典 Real-ESRGAN 4 倍超分辨率模型，强力去压缩噪点与锐化细节，支持自定义分块大小。",
        tags=["vision", "super-resolution", "restoration"],
    ),
    CuratedModel(
        key="gfpgan_v1_4",
        name="GFPGAN v1.4 模糊人脸/老照片修复",
        repo_id="Meeperomi/GFPGANv1.4-onnx",
        task="image-to-image",
        files=["GFPGANv1.4.onnx"],
        primary_file="GFPGANv1.4.onnx",
        size_hint="~325 MB",
        description="专项修复模糊/低清/压缩失真的人脸五官细节，可联动本地 YuNet 自动检测整图所有人脸并无痕融合。",
        tags=["vision", "face-restoration", "restoration"],
    ),
    CuratedModel(
        key="mobilenetv4_small",
        name="MobileNetV4-Small 图像分类",
        repo_id="onnx-community/mobilenetv4_conv_small.e2400_r224_in1k",
        task="image-classification",
        files=["onnx/model_quantized.onnx", "config.json"],
        primary_file="onnx/model_quantized.onnx",
        size_hint="~3.7 MB",
        description="超轻量级 ImageNet-1000 图像分类模型，下载极快，适合测试 TopKBarOutput 分类柱状图。",
        tags=["vision", "classification", "fast"],
    ),
    CuratedModel(
        key="rmbg_1_4",
        name="RMBG-1.4 智能人像/物体抠图",
        repo_id="briaai/RMBG-1.4",
        task="image-segmentation",
        files=["onnx/model_quantized.onnx"],
        primary_file="onnx/model_quantized.onnx",
        size_hint="~44 MB",
        description="高质量通用背景去除模型，输入任意图片输出前景透明图与 Alpha 遮罩，适合测试 MaskOverlay。",
        tags=["vision", "matting", "segmentation"],
    ),
    CuratedModel(
        key="depth_anything_v2_small",
        name="Depth Anything V2 Small 单目深度估计",
        repo_id="onnx-community/depth-anything-v2-small",
        task="depth-estimation",
        files=["onnx/model_quantized.onnx"],
        primary_file="onnx/model_quantized.onnx",
        size_hint="~25 MB",
        description="单张图片预测场景深度图，输出热力图可视化对比，适合测试 ImageOutput / MaskOverlay。",
        tags=["vision", "depth", "heatmap"],
    ),
    CuratedModel(
        key="detr_resnet50",
        name="DETR-ResNet50 通用目标检测",
        repo_id="Xenova/detr-resnet-50",
        task="object-detection",
        files=["onnx/model_quantized.onnx", "config.json"],
        primary_file="onnx/model_quantized.onnx",
        size_hint="~43 MB",
        description="COCO 80 类端到端目标检测模型（无需复杂 NMS），适合测试 DetectionOverlay 检测框与表格。",
        tags=["vision", "detection", "coco"],
    ),
    CuratedModel(
        key="bge_small_zh",
        name="BGE-Small-ZH 中文文本向量",
        repo_id="Xenova/bge-small-zh-v1.5",
        task="feature-extraction",
        files=["onnx/model_quantized.onnx", "tokenizer.json", "config.json"],
        primary_file="onnx/model_quantized.onnx",
        size_hint="~25 MB",
        description="中文句子语义向量（Embedding）模型，可用于多句语义相似度矩阵计算。",
        tags=["nlp", "embedding", "chinese"],
    ),
]


class HuggingFaceHub:
    """Lightweight Hugging Face REST API client + background multi-file downloader."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: list[DownloadTask] = []

    def _client(self) -> httpx.Client:
        cfg = get_config().hub
        proxy = cfg.proxy.strip() or None
        return httpx.Client(
            timeout=httpx.Timeout(cfg.timeout_sec, read=60.0),
            follow_redirects=True,
            proxy=proxy,
            headers={"User-Agent": "AI-ONNX-Studio/0.1"},
        )

    @property
    def base_url(self) -> str:
        return get_config().hub.base_url

    def search_models(
        self,
        query: str = "",
        *,
        task: str = "",
        sort: str = "downloads",
        limit: int = 30,
    ) -> list[HFModelHit]:
        params: dict[str, str | int] = {
            "filter": "onnx",
            "sort": sort,
            "direction": "-1",
            "limit": max(5, min(60, limit)),
        }
        if query.strip():
            params["search"] = query.strip()
        if task.strip():
            params["pipeline_tag"] = task.strip()

        url = f"{self.base_url}/api/models"
        with self._client() as cli:
            resp = cli.get(url, params=params)
            resp.raise_for_status()
            rows = resp.json()

        hits: list[HFModelHit] = []
        for item in rows or []:
            repo_id = str(item.get("id") or item.get("modelId") or "")
            if not repo_id:
                continue
            hits.append(
                HFModelHit(
                    repo_id=repo_id,
                    downloads=int(item.get("downloads", 0) or 0),
                    likes=int(item.get("likes", 0) or 0),
                    pipeline_tag=str(item.get("pipeline_tag", "") or ""),
                    tags=list(item.get("tags", []) or []),
                    last_modified=str(item.get("lastModified", "") or "")[:10],
                )
            )
        return hits

    def list_repo_files(self, repo_id: str) -> tuple[list[HFRepoFile], str]:
        """List files in a HF repo (recursive tree) and fetch README snippet if available."""
        url = f"{self.base_url}/api/models/{repo_id}/tree/main"
        files: list[HFRepoFile] = []

        def _walk(subpath: str = "", depth: int = 0) -> None:
            if depth > 2:
                return
            target = f"{url}/{subpath}" if subpath else url
            with self._client() as cli:
                resp = cli.get(target)
                resp.raise_for_status()
                items = resp.json()
            for it in items or []:
                itype = it.get("type", "")
                ipath = str(it.get("path", ""))
                if itype == "directory" and ipath.lower() in ("onnx", "model", "models"):
                    _walk(ipath, depth + 1)
                elif itype == "file":
                    sz = int(it.get("size", 0) or 0)
                    lfs = it.get("lfs")
                    if isinstance(lfs, dict) and lfs.get("size"):
                        sz = int(lfs["size"])
                    files.append(HFRepoFile(path=ipath, size_bytes=sz))

        _walk()
        # Sort .onnx files first, then config/tokenizer/tokens/labels
        def _rank(f: HFRepoFile) -> tuple[int, str]:
            low = f.path.lower()
            if low.endswith(".onnx"):
                return (0, low)
            if low.endswith((".onnx.data", ".onnx_data")):
                return (1, low)
            if os.path.basename(low) in ("config.json", "tokenizer.json", "tokens.txt", "labels.txt", "vocab.txt", "preprocessor_config.json"):
                return (2, low)
            return (3, low)

        files.sort(key=_rank)

        # Auto-select sensible default: smallest/quantized onnx + small companion files
        onnx_files = [f for f in files if f.path.lower().endswith(".onnx")]
        if onnx_files:
            preferred = next((f for f in onnx_files if "quant" in f.path.lower() or "int8" in f.path.lower()), onnx_files[0])
            preferred.selected = True
            # Also select matching external data file if present
            data_name = preferred.path + "_data"
            data_name2 = preferred.path + ".data"
            for f in files:
                if f.path in (data_name, data_name2):
                    f.selected = True
        for f in files:
            base = os.path.basename(f.path).lower()
            if base in ("config.json", "tokenizer.json", "tokens.txt", "labels.txt", "preprocessor_config.json"):
                f.selected = True

        readme = ""
        if any(f.path.lower() == "readme.md" for f in files):
            try:
                rurl = f"{self.base_url}/{repo_id}/resolve/main/README.md"
                with self._client() as cli:
                    r = cli.get(rurl)
                    if r.status_code == 200:
                        readme = r.text[:2500]
            except Exception:
                pass
        return files, readme

    def list_tasks(self) -> list[DownloadTask]:
        with self._lock:
            return list(self._tasks)

    def has_active_downloads(self) -> bool:
        with self._lock:
            return any(t.status in ("pending", "downloading") for t in self._tasks)

    def start_download(
        self,
        repo_id: str,
        files: list[str],
        *,
        primary_file: str = "",
        model_key: str = "",
        model_name: str = "",
        task_tag: str = "",
        description: str = "",
        on_done: Callable[[DownloadTask], None] | None = None,
    ) -> DownloadTask:
        folder_name = slugify_model_key(model_key or repo_id.replace("/", "_"))
        dest_dir = str(get_config().models_root / folder_name)
        dt = DownloadTask(
            id=f"dl_{int(time.time() * 1000)}_{len(self._tasks)}",
            repo_id=repo_id,
            files=list(files),
            dest_dir=dest_dir,
            primary_file=primary_file,
            model_key=model_key or folder_name,
            model_name=model_name or repo_id,
            task_tag=task_tag,
            description=description,
        )
        with self._lock:
            self._tasks.insert(0, dt)

        t = threading.Thread(target=self._run_download, args=(dt, on_done), daemon=True)
        t.start()
        return dt

    def _run_download(
        self,
        task: DownloadTask,
        on_done: Callable[[DownloadTask], None] | None,
    ) -> None:
        task.status = "downloading"
        os.makedirs(task.dest_dir, exist_ok=True)
        try:
            # Also save README.md if not already included so AI prompt has rich context
            all_files = list(task.files)
            if not any(f.lower() == "readme.md" for f in all_files):
                all_files.append("README.md")

            total_files = max(1, len(all_files))
            for idx, rel in enumerate(all_files):
                if task.cancel_requested:
                    task.status = "cancelled"
                    return
                task.current_file = rel
                out_path = Path(task.dest_dir) / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                part_path = Path(str(out_path) + ".part")

                url = f"{self.base_url}/{task.repo_id}/resolve/main/{rel}"
                existing_size = part_path.stat().st_size if part_path.is_file() else 0
                headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}

                try:
                    with self._client() as cli:
                        with cli.stream("GET", url, headers=headers) as resp:
                            if resp.status_code == 404 and rel.lower() == "readme.md":
                                continue
                            if resp.status_code == 416 and existing_size > 0:
                                part_path.replace(out_path)
                                continue
                            resp.raise_for_status()
                            is_resume = resp.status_code == 206 and existing_size > 0
                            cl = int(resp.headers.get("content-length", "0") or 0)
                            file_total = existing_size + cl if is_resume else cl
                            task.bytes_total = file_total
                            done = existing_size if is_resume else 0
                            task.bytes_done = done
                            t0 = time.perf_counter()
                            mode = "ab" if is_resume else "wb"
                            with open(part_path, mode) as f:
                                for chunk in resp.iter_bytes(chunk_size=131072):
                                    if task.cancel_requested:
                                        task.status = "cancelled"
                                        return
                                    f.write(chunk)
                                    done += len(chunk)
                                    task.bytes_done = done
                                    elapsed = max(0.05, time.perf_counter() - t0)
                                    task.speed_mbps = ((done - (existing_size if is_resume else 0)) / (1024 * 1024)) / elapsed
                                    file_frac = (done / file_total) if file_total > 0 else 0.5
                                    task.progress = min(0.99, (idx + file_frac) / total_files)
                    part_path.replace(out_path)
                except httpx.HTTPStatusError:
                    if rel.lower() == "readme.md":
                        continue
                    raise

            # Register primary ONNX file
            primary = task.primary_file
            if not primary:
                primary = next((f for f in task.files if f.lower().endswith(".onnx")), "")
            if primary:
                full_onnx = str(Path(task.dest_dir) / primary)
                if os.path.isfile(full_onnx):
                    entry = get_registry().register(
                        full_onnx,
                        key=task.model_key,
                        name=task.model_name,
                        source="huggingface",
                        repo_id=task.repo_id,
                        task=task.task_tag,
                        description=task.description,
                        tags=["huggingface", task.task_tag] if task.task_tag else ["huggingface"],
                    )
                    task.registered_entry = entry

            task.progress = 1.0
            task.status = "done"
        except Exception as exc:
            task.status = "error"
            task.error = str(exc)
        finally:
            if on_done is not None:
                on_done(task)
