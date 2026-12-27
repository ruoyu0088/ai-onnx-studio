"""PaddleOCR v5 高精度版 (Server ONNX) 中/英/日/繁文字识别专属 UI."""

from __future__ import annotations

from model_uis.paddleocr_v5_mobile import _BasePaddleOCRV5UI


class PaddleOCRV5ServerUI(_BasePaddleOCRV5UI):
    variant = "server"
    title = "PaddleOCR v5 高精度版 (中/英/日/繁/复杂排版 OCR · Server)"
    description = (
        "百度飞桨 PP-OCRv5 Server 服务端高精度 ONNX 版（~172 MB），"
        "专为密集文档、小字、倾斜拍摄、发票/截图与中英日混排优化，支持 CUDA GPU 加速与表格框选联动。"
    )
