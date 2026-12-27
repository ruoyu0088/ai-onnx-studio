"""Hugging Face Hub search, curated ONNX catalog, and resumable multi-file downloader."""

from __future__ import annotations

import os
import shutil
import tarfile
import threading
import time
import urllib.parse
import zipfile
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


# Classic lightweight ONNX models hosted directly on Hugging Face / GitHub Releases for one-click testing
CURATED_MODELS: list[CuratedModel] = [
    CuratedModel(
        key="paddleocr_v5_mobile",
        name="PaddleOCR v5 极速版 (中/英/日/繁 OCR · Mobile ONNX)",
        repo_id="RapidAI/RapidOCR",
        task="ocr",
        files=[
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx",
        ],
        primary_file="ch_PP-OCRv5_rec_mobile.onnx",
        size_hint="~22 MB",
        description="百度飞桨最新 PP-OCRv5 轻量 ONNX 版（检测 + 方向分类 + 识别），单模型原生通吃简体中文、繁体中文、英文、日语及手写体，极速轻量，支持框选联动表格与一键复制全文。",
        tags=["vision", "ocr", "paddleocr", "chinese", "japanese", "english", "fast"],
    ),
    CuratedModel(
        key="paddleocr_v5_server",
        name="PaddleOCR v5 高精度版 (中/英/日/复杂排版 OCR · Server ONNX)",
        repo_id="RapidAI/RapidOCR",
        task="ocr",
        files=[
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_server.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/cls/ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx",
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_server.onnx",
        ],
        primary_file="ch_PP-OCRv5_rec_server.onnx",
        size_hint="~172 MB",
        description="百度飞桨 PP-OCRv5 服务端高精度 ONNX 版（Server 检测 + 方向分类 + Server 识别），擅长密集文档、小字、倾斜拍摄、票据截图及中/英/日混合排版，支持 RTX GPU (CUDA) 加速。",
        tags=["vision", "ocr", "paddleocr", "chinese", "japanese", "english"],
    ),
    CuratedModel(
        key="florence2_base_ft",
        name="Florence-2 Base-FT 微软全能看图找物/描述/OCR (ONNX FP16)",
        repo_id="onnx-community/Florence-2-base-ft",
        task="object-detection",
        files=[
            "onnx/vision_encoder_fp16.onnx",
            "onnx/embed_tokens_fp16.onnx",
            "onnx/encoder_model_fp16.onnx",
            "onnx/decoder_model_fp16.onnx",
            "tokenizer.json",
            "config.json",
            "preprocessor_config.json",
        ],
        primary_file="onnx/vision_encoder_fp16.onnx",
        size_hint="~520 MB",
        description="微软开源轻量视觉大模型：给图即可自动全图自由找物体 (<OD>)、密集区域描述 (<DENSE_REGION_CAPTION>)、按文字找指定物体、OCR 定位与整图描述，支持 CUDA 加速。",
        tags=["vision", "detection", "ocr", "caption"],
    ),
    CuratedModel(
        key="starvector_1b_svg",
        name="StarVector-1B 图像转 SVG 矢量大模型 (INT4 · 推荐)",
        repo_id="moonbox-dev/starvector-1b-im2svg-ONNX",
        task="image-to-text",
        files=[
            "int4/decoder.onnx",
            "int4/decoder.onnx.data",
            "int4/embed.onnx",
            "int4/image.onnx",
            "int4/tokenizer.json",
            "int4/vocab.json",
            "int4/merges.txt",
            "int4/tokenizer_config.json",
            "int4/special_tokens_map.json",
            "int4/added_tokens.json",
            "int4/pipeline.py",
        ],
        primary_file="int4/decoder.onnx",
        size_hint="~1.06 GB",
        description="端到端 1B 视觉语言大模型直接生成语义清晰的 SVG 矢量源码，最擅长图标、Logo、简笔画与扁平图形，支持 CUDA GPU 加速与一键保存 .svg。",
        tags=["vision", "svg", "vector", "image-to-svg"],
    ),
    CuratedModel(
        key="omnisvg_4b_svg",
        name="OmniSVG 1.1 4B 图像/文字转 SVG 矢量大模型 (INT4)",
        repo_id="moonbox-dev/OmniSVG1.1_4B-ONNX",
        task="image-to-text",
        files=[
            "int4/decoder.onnx",
            "int4/decoder.onnx.data",
            "int4/embed.onnx",
            "int4/embed.onnx.data",
            "int4/vision.onnx",
            "int4/vision.onnx.data",
            "int4/tokenizer.json",
            "int4/pipeline.py",
        ],
        primary_file="int4/decoder.onnx",
        size_hint="~4.02 GB",
        description="基于 Qwen2.5-VL 4B 的顶级端到端矢量大模型，同时支持「图像转 SVG」和「文字描述生成 SVG」，擅长复杂插画与动漫角色，8GB 显存可跑 INT4。",
        tags=["vision", "svg", "vector", "image-to-svg"],
    ),
    CuratedModel(
        key="unlimited_svg",
        name="Unlimited-SVG 百度开源图像重绘 SVG 大模型 (Q4F16)",
        repo_id="linoyts/Unlimited-SVG-ONNX",
        task="image-to-text",
        files=[
            "onnx/decoder_model_merged_q4f16.onnx",
            "onnx/decoder_model_merged_q4f16.onnx_data",
            "onnx/embed_tokens_q4f16.onnx",
            "onnx/embed_tokens_q4f16.onnx_data",
            "onnx/vision_encoder_fp16.onnx",
            "onnx/vision_encoder_fp16.onnx_data",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "preprocessor_config.json",
            "special_tokens_map.json",
        ],
        primary_file="onnx/decoder_model_merged_q4f16.onnx",
        size_hint="~2.34 GB",
        description="百度开源 Unlimited-SVG 量化 ONNX 版，将任意位图重绘为结构化可编辑 SVG，支持 CUDA GPU 加速与高清对比预览。",
        tags=["vision", "svg", "vector", "image-to-svg"],
    ),
    CuratedModel(
        key="matcha_zh_baker",
        name="Matcha-TTS 中文标准女声 Baker 22kHz (中文极速 · ONNX)",
        repo_id="k2-fsa/sherpa-onnx",
        task="text-to-speech",
        files=[
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/matcha-icefall-zh-baker.tar.bz2",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx",
        ],
        primary_file="model-steps-3.onnx",
        size_hint="~86 MB",
        description="基于流匹配架构 + Vocos 22kHz 声码器的标准普通话女声 TTS，声调准确自然、无机械腔，CPU 极速合成（比 Kokoro 中文清晰自然得多）。",
        tags=["audio", "tts", "chinese", "fast"],
    ),
    CuratedModel(
        key="supertonic_3_tts",
        name="Supertonic-3 极速商业级英文/多语 TTS (英文最佳 · 31 语 ONNX)",
        repo_id="Supertone/supertonic-3",
        task="text-to-speech",
        files=[
            "onnx/duration_predictor.onnx",
            "onnx/text_encoder.onnx",
            "onnx/vector_estimator.onnx",
            "onnx/vocoder.onnx",
            "onnx/tts.json",
            "onnx/unicode_indexer.json",
            "voice_styles/F1.json",
            "voice_styles/F2.json",
            "voice_styles/F3.json",
            "voice_styles/F4.json",
            "voice_styles/F5.json",
            "voice_styles/M1.json",
            "voice_styles/M2.json",
            "voice_styles/M3.json",
            "voice_styles/M4.json",
            "voice_styles/M5.json",
        ],
        primary_file="onnx/vector_estimator.onnx",
        size_hint="~401 MB",
        description="Supertone 开源最新一代 99M 纯 ONNX 多语种 TTS（英文/日语/韩语等 31 语），内置 10 种男女音色与 <laugh>/<breath>/<sigh> 表情标签，速度极快、自然度接近商业配音。",
        tags=["audio", "tts", "english", "japanese", "multilingual", "fast"],
    ),
    CuratedModel(
        key="voicevox_jp",
        name="VOICEVOX 日语标准离线配音 (日常/播音男女声 · ONNX)",
        repo_id="VOICEVOX/voicevox_vvm",
        task="text-to-speech",
        files=[
            "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1/0.vvm",
            "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1/3.vvm",
            "https://github.com/VOICEVOX/onnxruntime-builder/releases/download/voicevox_onnxruntime-1.17.3/voicevox_onnxruntime-win-x64-1.17.3.tgz",
        ],
        primary_file="0.vvm",
        size_hint="~135 MB",
        description="日本本土最普及的离线日语 TTS 引擎，内置 OpenJTalk 专业重音词典与正常日常/播音成年男女声（四国めたん、波音リツ、玄野武宏、青山龍星、白上虎太郎、ずんだもん等），支持语速/音高/抑扬精准调节与疑问句自动升调。",
        tags=["audio", "tts", "japanese", "fast"],
    ),
    CuratedModel(
        key="style_bert_vits2_jp",
        name="Style-Bert-VITS2 日语高自然度情感 TTS (日语最佳 · 44.1kHz ONNX)",
        repo_id="lemondouble/hayakoe",
        task="text-to-speech",
        files=[
            "onnx/bert/q8/bert_q8.onnx",
            "onnx/bert/q8/config.json",
            "onnx/bert/q8/tokenizer_config.json",
            "onnx/bert/q8/vocab.txt",
            "onnx/speakers/jvnv-F1-jp/synthesizer.onnx",
            "onnx/speakers/jvnv-F1-jp/config.json",
            "onnx/speakers/jvnv-F1-jp/style_vectors.npy",
            "onnx/speakers/jvnv-M1-jp/synthesizer.onnx",
            "onnx/speakers/jvnv-M1-jp/config.json",
            "onnx/speakers/jvnv-M1-jp/style_vectors.npy",
        ],
        primary_file="onnx/speakers/jvnv-F1-jp/synthesizer.onnx",
        size_hint="~1.02 GB",
        description="日语开源界公认高自然度 JP-Extra 声学模型（HayaKoe ONNX 版），内置专业日语高低音调 G2P、DeBERTa-v2 语义韵律与 7 种情感风格，含男女双声库 44.1kHz 音质。",
        tags=["audio", "tts", "japanese", "emotional"],
    ),
    CuratedModel(
        key="f5_tts_onnx",
        name="F5-TTS 高自然度中/英声音克隆 (推荐 · ONNX)",
        repo_id="CreativeHub008/F5TTS-onnx",
        task="text-to-speech",
        files=["F5_Preprocess.onnx", "F5_Transformer.onnx", "F5_Decode.onnx", "vocab.txt"],
        primary_file="F5_Transformer.onnx",
        size_hint="~1.38 GB",
        description="非自回归 DiT 流匹配声音克隆模型，中文/英文韵律与呼吸感极像真人；支持 RTX GPU (CUDA) 加速与自动识别参考文本。",
        tags=["audio", "tts", "voice-cloning", "chinese", "english"],
    ),
    CuratedModel(
        key="chatterbox_multilingual",
        name="Chatterbox Multilingual 23 语种情感克隆 (ONNX Q4F16)",
        repo_id="onnx-community/chatterbox-multilingual-ONNX",
        task="text-to-speech",
        files=[
            "onnx/speech_encoder.onnx",
            "onnx/speech_encoder.onnx_data",
            "onnx/embed_tokens.onnx",
            "onnx/embed_tokens.onnx_data",
            "onnx/language_model_q4f16.onnx",
            "onnx/language_model_q4f16.onnx_data",
            "onnx/conditional_decoder.onnx",
            "onnx/conditional_decoder.onnx_data",
            "tokenizer.json",
            "Cangjie5_TC.json",
            "default_voice.wav",
        ],
        primary_file="onnx/language_model_q4f16.onnx",
        size_hint="~1.48 GB",
        description="Resemble AI 开源多语种声音克隆（支持中/英/日等 23 语种），独有「情感表现力」滑块，无需参考文本即可克隆音色。",
        tags=["audio", "tts", "voice-cloning", "chinese", "english", "japanese"],
    ),
    CuratedModel(
        key="indextts_2_5",
        name="IndexTTS-2.5 B站工业级高自然度声音克隆 (ONNX FP32)",
        repo_id="yunfengwang/IndexTTS-2.5-onnx",
        task="text-to-speech",
        files=[
            "campplus.onnx",
            "emo_vec.onnx",
            "semantic_codec_decode.onnx",
            "length_regulator.onnx",
            "bigvgan.onnx",
            "cfm_estimator/cfm_estimator.onnx",
            "gpt_prefill/gpt_prefill.onnx",
            "gpt_prefill/gpt_prefill.onnx.data",
            "gpt_step/gpt_step.onnx",
            "gpt_step/gpt_step.onnx.data",
            "semantic_model/semantic_model.onnx",
            "semantic_model/semantic_model.onnx.data",
            "multilingual_zh_ja_yue_char_del.tiktoken",
            "spk_proj.npz",
            "hf_cache/w2v-bert-2.0/config.json",
            "hf_cache/w2v-bert-2.0/preprocessor_config.json",
        ],
        primary_file="bigvgan.onnx",
        size_hint="~11.6 GB",
        description="B站开源工业级零样本声音克隆（支持中/英/日/粤），音色与情感解耦、多音字极准；体积较大（FP32 完整版约 11.6 GB）。",
        tags=["audio", "tts", "voice-cloning", "chinese", "english", "japanese"],
    ),
    CuratedModel(
        key="zipvoice_zh_en",
        name="ZipVoice Distill 中/英零样本声音克隆 (TTS)",
        repo_id="k2-fsa/sherpa-onnx",
        task="text-to-speech",
        files=[
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2",
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx",
        ],
        primary_file="decoder.int8.onnx",
        size_hint="~156 MB",
        description="高质量中/英双语零样本声音克隆模型！只需 3~10 秒参考人声即可模仿该人的音色说出任意中文或英文（已含 Vocos 24kHz 声码器，支持自动识别参考文本）。",
        tags=["audio", "tts", "voice-cloning", "chinese", "english"],
    ),
    CuratedModel(
        key="kokoro_v1_1",
        name="Kokoro-82M Multi-Lang v1.1 多语种多音色朗读 (TTS)",
        repo_id="csukuangfj/kokoro-multi-lang-v1_1",
        task="text-to-speech",
        files=[
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2",
        ],
        primary_file="model.onnx",
        size_hint="~348 MB",
        description="高自然度 82M 轻量多语种文字转语音模型，内置 103 种中/英男女声预设音色，无需参考音频即可直接朗读。",
        tags=["audio", "tts", "chinese", "english"],
    ),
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
            # Also save README.md if downloading from Hugging Face (not pure direct HTTP URLs)
            all_files = list(task.files)
            has_direct_only = all(f.startswith(("http://", "https://")) for f in all_files)
            if not has_direct_only and not any(f.lower() == "readme.md" for f in all_files):
                all_files.append("README.md")

            total_files = max(1, len(all_files))
            for idx, rel in enumerate(all_files):
                if task.cancel_requested:
                    task.status = "cancelled"
                    return
                is_direct = rel.startswith(("http://", "https://"))
                if is_direct:
                    url = rel
                    local_rel = os.path.basename(urllib.parse.urlparse(rel).path) or f"file_{idx}"
                else:
                    url = f"{self.base_url}/{task.repo_id}/resolve/main/{rel}"
                    local_rel = rel

                task.current_file = local_rel
                out_path = Path(task.dest_dir) / local_rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                part_path = Path(str(out_path) + ".part")

                existing_size = part_path.stat().st_size if part_path.is_file() else 0
                headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}

                try:
                    with self._client() as cli:
                        with cli.stream("GET", url, headers=headers) as resp:
                            if resp.status_code == 404 and local_rel.lower() == "readme.md":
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
                                    task.progress = min(0.95, (idx + file_frac) / total_files)
                    part_path.replace(out_path)
                except httpx.HTTPStatusError:
                    if local_rel.lower() == "readme.md":
                        continue
                    raise

                # Auto-extract .tar.bz2 / .tar.gz / .tgz / .zip bundles in-place
                low_name = out_path.name.lower()
                if low_name.endswith((".tar.bz2", ".tar.gz", ".tgz", ".tar", ".zip")):
                    task.current_file = f"正在解压 {out_path.name}..."
                    self._extract_archive(out_path, Path(task.dest_dir))
                    try:
                        out_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            # Register primary ONNX file
            primary = task.primary_file
            if not primary:
                primary = next((f for f in task.files if f.lower().endswith(".onnx")), "")
            full_onnx = str(Path(task.dest_dir) / primary) if primary else ""
            if not full_onnx or not os.path.isfile(full_onnx):
                # Fallback: locate primary basename or any .onnx inside extracted dest_dir
                candidates = sorted(Path(task.dest_dir).rglob("*.onnx"))
                if candidates:
                    base_want = os.path.basename(primary).lower() if primary else ""
                    picked = next((c for c in candidates if c.name.lower() == base_want), None)
                    if picked is None:
                        picked = next((c for c in candidates if "vocos" not in c.name.lower()), candidates[0])
                    full_onnx = str(picked)
            if full_onnx and os.path.isfile(full_onnx):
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

    @staticmethod
    def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
        """Extract tar/zip archive into dest_dir, stripping a single common top-level folder if present."""
        low = archive_path.name.lower()
        dest_resolved = dest_dir.resolve()
        if low.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                names = [n for n in zf.namelist() if n and not n.startswith("__MACOSX")]
                roots = {n.split("/", 1)[0] for n in names if "/" in n}
                strip_root = next(iter(roots)) + "/" if len(roots) == 1 else ""
                for info in zf.infolist():
                    name = info.filename
                    if not name or name.startswith("__MACOSX"):
                        continue
                    rel = name[len(strip_root):] if (strip_root and name.startswith(strip_root)) else name
                    if not rel or rel.endswith("/"):
                        continue
                    target = (dest_dir / rel).resolve()
                    if not str(target).startswith(str(dest_resolved)):
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(archive_path, "r:*") as tf:
                members = [m for m in tf.getmembers() if m.name and not m.name.startswith("._")]
                roots = {m.name.lstrip("./").split("/", 1)[0] for m in members if "/" in m.name.lstrip("./")}
                strip_root = next(iter(roots)) + "/" if len(roots) == 1 else ""
                for m in members:
                    if not m.isfile():
                        continue
                    clean = m.name.lstrip("./")
                    rel = clean[len(strip_root):] if (strip_root and clean.startswith(strip_root)) else clean
                    if not rel:
                        continue
                    target = (dest_dir / rel).resolve()
                    if not str(target).startswith(str(dest_resolved)):
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(m)
                    if src is not None:
                        with src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
