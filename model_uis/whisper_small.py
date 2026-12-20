"""Whisper-Small 轻量高精度日语/中文语音识别专属 UI."""

from __future__ import annotations

from model_uis.whisper_turbo import WhisperTurboASRUI
from ui_sdk import ModelUI


class WhisperSmallASRUI(WhisperTurboASRUI, ModelUI):
    title = "Whisper-Small 轻量高精度日语 / 中文语音识别"
    description = "轻量版 Whisper-Small ONNX 量化模型，日语自然对话识别效果明显优于 SenseVoice-Small。"
