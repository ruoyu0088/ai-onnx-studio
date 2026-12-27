"""PaddleOCR v5 (RapidOCR ONNX) 中/英/日/繁多语种文字识别专属 UI."""

from __future__ import annotations

import os
import time

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    DetectionOverlay,
    ImageInput,
    JsonOutput,
    ModelUI,
    Select,
    SteppedSlider,
    TableOutput,
    TextOutput,
)


def _find_onnx(model_dir: str, preferred: list[str], keyword: str) -> str:
    for fn in preferred:
        p = os.path.join(model_dir, fn)
        if os.path.isfile(p):
            return p
    for fn in sorted(os.listdir(model_dir)) if os.path.isdir(model_dir) else []:
        if fn.lower().endswith(".onnx") and keyword in fn.lower():
            return os.path.join(model_dir, fn)
    return ""


class _BasePaddleOCRV5UI(ModelUI):
    variant: str = "mobile"  # "mobile" or "server"
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput(
                "image",
                label="输入图片",
                allow_camera=True,
                preview_height=320.0,
                tooltip="选择图片、Ctrl+V 粘贴截图或摄像头抓拍（支持中文、繁体、英文、日语及手写体）",
            ),
            SteppedSlider(
                "text_score",
                label="识别置信度",
                min_val=0.10,
                max_val=0.95,
                default=0.50,
                step=0.05,
                tooltip="过滤低于该置信度的识别行（模糊图片可适当调低至 0.30）",
            ),
            SteppedSlider(
                "box_thresh",
                label="文本框阈值",
                min_val=0.10,
                max_val=0.90,
                default=0.50,
                step=0.05,
                tooltip="文字区域检测阈值；漏检小字或淡色文字时可适当调低",
            ),
            SteppedSlider(
                "unclip_ratio",
                label="框扩张比例",
                min_val=1.0,
                max_val=2.6,
                default=1.6,
                step=0.1,
                fmt="%.1f",
                tooltip="文本框外扩系数；文字边缘被裁切导致首尾字识别不全时可调大到 1.8~2.0",
            ),
            Checkbox(
                "use_cls",
                label="自动方向校正 (180° 倒置文字)",
                default=True,
                tooltip="开启后自动检测并翻转倒置文本行；纯正向文档可关闭以进一步提速",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="Server 高精度版在 RTX GPU 上提速明显；Mobile 极速版 CPU 同样极快",
            ),
        ]

    def build_outputs(self):
        return [
            DetectionOverlay(
                "vis",
                label="OCR 文本框检测可视化（勾选下方表格行可筛选显示）",
                height=400.0,
            ),
            TextOutput(
                "full_text",
                label="识别全文（按阅读顺序拼接 · 一键复制）",
                height=180.0,
            ),
            TableOutput(
                "table",
                label="逐行识别明细（勾选联动高亮文本框 · 支持导出 CSV）",
                height=280.0,
            ),
            JsonOutput("info", label="OCR 识别统计", height=110.0),
        ]

    def _get_engine(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded

        if use_gpu:
            ensure_cuda_dlls_preloaded()
        import onnxruntime as ort
        from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

        model_dir = ctx.model_dir
        is_server = self.variant == "server"
        det_path = _find_onnx(
            model_dir,
            ["ch_PP-OCRv5_det_server.onnx", "ch_PP-OCRv5_det_mobile.onnx"]
            if is_server
            else ["ch_PP-OCRv5_det_mobile.onnx", "ch_PP-OCRv5_det_server.onnx"],
            "det",
        )
        cls_path = _find_onnx(
            model_dir,
            ["ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx", "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx"]
            if is_server
            else ["ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx", "ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx"],
            "cls",
        )
        rec_path = _find_onnx(
            model_dir,
            ["ch_PP-OCRv5_rec_server.onnx", "ch_PP-OCRv5_rec_mobile.onnx"]
            if is_server
            else ["ch_PP-OCRv5_rec_mobile.onnx", "ch_PP-OCRv5_rec_server.onnx"],
            "rec",
        )
        for name, p in [("检测模型 (det)", det_path), ("识别模型 (rec)", rec_path)]:
            if not p or not os.path.isfile(p):
                raise FileNotFoundError(f"PaddleOCR v5 缺少 {name} 文件，请检查目录: {model_dir}")

        cuda_ok = bool(use_gpu and "CUDAExecutionProvider" in ort.get_available_providers())
        ck = f"ppocrv5|{det_path}|{cls_path}|{rec_path}|{cuda_ok}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached, cuda_ok

        mtype = ModelType.SERVER if is_server else ModelType.MOBILE
        params: dict = {
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": mtype,
            "Det.model_path": det_path,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": mtype,
            "Rec.model_path": rec_path,
            "EngineConfig.onnxruntime.use_cuda": cuda_ok,
        }
        if cls_path and os.path.isfile(cls_path):
            params.update({
                "Cls.engine_type": EngineType.ONNXRUNTIME,
                "Cls.ocr_version": OCRVersion.PPOCRV5,
                "Cls.model_type": mtype,
                "Cls.model_path": cls_path,
            })

        engine = RapidOCR(params=params)
        ctx.set_cache(ck, engine)
        return engine, cuda_ok

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择、粘贴 (Ctrl+V) 或抓拍一张包含文字的图片")

        text_score = float(inputs["text_score"])
        box_thresh = float(inputs["box_thresh"])
        unclip_ratio = float(inputs["unclip_ratio"])
        use_cls = bool(inputs["use_cls"])
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.10, f"正在加载 PaddleOCR v5 ({self.variant.upper()}) 模型...")
        engine, cuda_ok = self._get_engine(ctx, use_gpu)
        ctx.check_cancelled()

        bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        ctx.report_progress(0.35, "正在执行文字检测与识别...")
        t0 = time.perf_counter()
        res = engine(
            bgr,
            use_det=True,
            use_cls=use_cls,
            use_rec=True,
            text_score=text_score,
            box_thresh=box_thresh,
            unclip_ratio=unclip_ratio,
        )
        elapsed = time.perf_counter() - t0
        ctx.check_cancelled()

        boxes = res.boxes if getattr(res, "boxes", None) is not None else []
        txts = res.txts if getattr(res, "txts", None) is not None else []
        scores = res.scores if getattr(res, "scores", None) is not None else []

        dets: list[dict] = []
        rows: list[dict] = []
        lines: list[str] = []

        for idx, (quad, txt, sc) in enumerate(zip(boxes, txts, scores)):
            q = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
            x1 = max(0, int(round(float(np.min(q[:, 0])))))
            y1 = max(0, int(round(float(np.min(q[:, 1])))))
            x2 = min(w, int(round(float(np.max(q[:, 0])))))
            y2 = min(h, int(round(float(np.max(q[:, 1])))))
            text_str = str(txt)
            score_f = float(sc)
            lines.append(text_str)
            short_lbl = f"#{idx + 1} {text_str[:18]}{'…' if len(text_str) > 18 else ''}"
            dets.append({
                "box": (x1, y1, x2, y2),
                "label": short_lbl,
                "score": score_f,
            })
            rows.append({
                "序号": idx + 1,
                "识别文本": text_str,
                "置信度": f"{score_f:.2%}",
                "坐标 (x1,y1,x2,y2)": f"({x1}, {y1}, {x2}, {y2})",
            })

        full_text = "\n".join(lines)
        avg_score = float(np.mean([float(s) for s in scores])) if len(scores) > 0 else 0.0
        ctx.report_progress(1.0, f"识别完成：共 {len(lines)} 行文字 ({elapsed * 1000:.0f} ms)")
        return {
            "vis": (rgb, dets),
            "full_text": full_text,
            "table": rows,
            "info": {
                "模型版本": f"PaddleOCR v5 ({'Server 高精度' if self.variant == 'server' else 'Mobile 极速'})",
                "推理后端": "CUDAExecutionProvider" if cuda_ok else "CPUExecutionProvider",
                "图片尺寸": f"{w} x {h}",
                "识别行数": len(lines),
                "总字符数": sum(len(s) for s in lines),
                "平均置信度": f"{avg_score:.2%}" if lines else "-",
                "总耗时": f"{elapsed * 1000:.1f} ms",
            },
        }


class PaddleOCRV5MobileUI(_BasePaddleOCRV5UI):
    variant = "mobile"
    title = "PaddleOCR v5 极速版 (中/英/日/繁 OCR · Mobile)"
    description = (
        "百度飞桨 PP-OCRv5 Mobile 纯 ONNX 版（仅 ~22 MB），单模型支持简体/繁体中文、英文、日语与手写体，"
        "CPU/GPU 毫秒级识别，支持文本框与表格勾选联动及一键复制全文。"
    )
