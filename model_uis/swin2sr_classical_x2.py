"""Swin2SR 经典 2x 高清锐化放大专属 UI."""

from __future__ import annotations

from model_uis.swin2sr_realworld_x4 import TiledSuperResUI
from ui_sdk import ModelUI


class Swin2SRClassicalX2UI(TiledSuperResUI, ModelUI):
    title = "Swin2SR 经典 2x 高清锐化放大"
    description = "2 倍高保真清晰放大，适合截图、文字与普通清晰照片放大，支持自由开关分块与自定义分块大小。"
    pad_multiple = 8
    default_tile_size = 256
