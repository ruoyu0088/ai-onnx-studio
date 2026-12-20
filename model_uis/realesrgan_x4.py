"""Real-ESRGAN 4x 通用照片超分辨率专属 UI."""

from __future__ import annotations

from model_uis.swin2sr_realworld_x4 import TiledSuperResUI
from ui_sdk import ModelUI


class RealESRGANX4UI(TiledSuperResUI, ModelUI):
    title = "Real-ESRGAN 4x 通用照片超分与清晰化"
    description = "经典 Real-ESRGAN 4 倍超分模型，强力去噪与锐化细节，支持开关分块处理、自定义分块大小与卷帘对比。"
    pad_multiple = 1
    default_tile_size = 256
