"""Florence-2 Base-FT (ONNX FP16) 微软全能看图找物 / 密集区域描述 / OCR 定位专属 UI."""

from __future__ import annotations

import os
import re
import time

import numpy as np
from PIL import Image

from ui_sdk import (
    DetectionOverlay,
    ImageInput,
    ModelUI,
    Select,
    SteppedSlider,
    TableOutput,
    TextInput,
    TextOutput,
)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

_TASKS: list[tuple[str, str, str]] = [
    ("全图自由找物体 (<OD>)", "<OD>", "Locate the objects with category name in the image."),
    ("密集区域描述 (<DENSE_REGION_CAPTION>)", "<DENSE_REGION_CAPTION>", "Locate the objects in the image, with their descriptions."),
    ("按文字找指定物体 (<CAPTION_TO_PHRASE_GROUNDING>)", "<CAPTION_TO_PHRASE_GROUNDING>", "Locate the phrases in the caption: {input}"),
    ("开放词表检测 (<OPEN_VOCABULARY_DETECTION>)", "<OPEN_VOCABULARY_DETECTION>", "Locate {input} in the image."),
    ("图内文字定位与识别 (<OCR_WITH_REGION>)", "<OCR_WITH_REGION>", "What is the text in the image, with regions?"),
    ("整图详细描述 (<MORE_DETAILED_CAPTION>)", "<MORE_DETAILED_CAPTION>", "Describe with a paragraph what is shown in the image."),
]

_LOC_QUAD_RE = re.compile(r"<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>")
_LOC_POLY_RE = re.compile(
    r"<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>"
)


def _parse_florence_boxes(raw_text: str, w: int, h: int, is_ocr: bool = False) -> list[dict]:
    """Parse Florence-2 `<loc_XXX>` sequences into pixel bounding boxes + labels."""
    clean = raw_text.replace("<s>", "").replace("</s>", "").replace("<pad>", "").strip()
    dets: list[dict] = []

    if is_ocr:
        # Format: text1<loc_x1><loc_y1>...<loc_x4><loc_y4>text2...
        pos = 0
        for m in _LOC_POLY_RE.finditer(clean):
            lbl = clean[pos : m.start()].strip()
            lbl = re.sub(r"<[^>]+>", "", lbl).strip()
            xs = [int(m.group(i)) / 1000.0 * w for i in (1, 3, 5, 7)]
            ys = [int(m.group(i)) / 1000.0 * h for i in (2, 4, 6, 8)]
            x1, y1 = max(0, int(round(min(xs)))), max(0, int(round(min(ys))))
            x2, y2 = min(w, int(round(max(xs)))), min(h, int(round(max(ys))))
            if x2 > x1 + 1 and y2 > y1 + 1:
                dets.append({"box": (x1, y1, x2, y2), "label": lbl or "text", "score": 1.0})
            pos = m.end()
        return dets

    # Standard bbox format: label<loc_x1><loc_y1><loc_x2><loc_y2>[<loc_...>]...
    pos = 0
    cur_label = ""
    for m in _LOC_QUAD_RE.finditer(clean):
        between = clean[pos : m.start()].strip()
        between = re.sub(r"<[^>]+>", "", between).strip()
        if between:
            cur_label = between
        x1 = max(0, min(w, int(round(int(m.group(1)) / 1000.0 * w))))
        y1 = max(0, min(h, int(round(int(m.group(2)) / 1000.0 * h))))
        x2 = max(0, min(w, int(round(int(m.group(3)) / 1000.0 * w))))
        y2 = max(0, min(h, int(round(int(m.group(4)) / 1000.0 * h))))
        if x2 > x1 + 1 and y2 > y1 + 1:
            dets.append({"box": (x1, y1, x2, y2), "label": cur_label or "object", "score": 1.0})
        pos = m.end()
    return dets


class Florence2BaseFTUI(ModelUI):
    title = "Florence-2 Base-FT 微软全能看图找物 / 区域描述 / OCR"
    description = (
        "微软开源轻量多模态视觉大模型（ONNX FP16）：直接给一幅图即可自动标出画面里所有物体的位置与名称（不限 80 类），"
        "支持密集区域描述、按文字找指定物体、图内 OCR 定位与整图详细描述，RTX 显卡毫秒级出结果。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput(
                "image",
                label="输入图片",
                allow_camera=True,
                preview_height=310.0,
                tooltip="导入或粘贴任意图片，自动识别画面里每个位置有什么东西",
            ),
            Select(
                "task_mode",
                label="识别模式",
                options=[t[0] for t in _TASKS],
                default=0,
                tooltip="<OD> 自动找全图所有物体；<DENSE_REGION_CAPTION> 给出每个框的详细描述；<OCR_WITH_REGION> 定位图内文字",
            ),
            TextInput(
                "query_text",
                label="指定目标 (可选)",
                default="",
                tooltip="仅在「按文字找指定物体」或「开放词表检测」模式下生效（请用英文描述，如 glasses, red cap, cat）",
            ),
            SteppedSlider(
                "max_tokens",
                label="最大输出长度",
                min_val=64,
                max_val=1024,
                default=512,
                step=64,
                is_int=True,
                tooltip="画面物体特别多时可适当调大（默认 512 足够覆盖几十个目标）",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="推荐开启 CUDA，RTX 显卡不到 1 秒即可完成全图检测",
            ),
        ]

    def build_outputs(self):
        return [
            DetectionOverlay("vis", label="物体定位标注可视化（滚轮缩放 / 大图弹窗查看）", height=400.0),
            TableOutput("table", label="检测到的物体位置明细（勾选切换显示 · 支持复制 / 保存 CSV）", height=300.0),
            TextOutput("summary", label="画面描述 / 原始识别结果", height=110.0),
        ]

    def _resolve_dirs(self, ctx) -> tuple[str, str]:
        d = ctx.model_dir
        if os.path.basename(d).lower() == "onnx":
            return os.path.dirname(d), d
        sub = os.path.join(d, "onnx")
        return d, (sub if os.path.isdir(sub) else d)

    def _get_bundle(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded
        ensure_cuda_dlls_preloaded()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root_dir, onnx_dir = self._resolve_dirs(ctx)
        p_vis = os.path.join(onnx_dir, "vision_encoder_fp16.onnx")
        p_emb = os.path.join(onnx_dir, "embed_tokens_fp16.onnx")
        p_enc = os.path.join(onnx_dir, "encoder_model_fp16.onnx")
        p_dec0 = os.path.join(onnx_dir, "decoder_model_fp16.onnx")
        p_tok = os.path.join(root_dir, "tokenizer.json")

        for name, p in [
            ("vision_encoder_fp16.onnx", p_vis),
            ("embed_tokens_fp16.onnx", p_emb),
            ("encoder_model_fp16.onnx", p_enc),
            ("decoder_model_fp16.onnx", p_dec0),
            ("tokenizer.json", p_tok),
        ]:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Florence-2 目录缺少文件 ({name}): {root_dir}")

        ck = f"fl2_v2|{onnx_dir}|{use_gpu}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        avail = ort.get_available_providers()
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_gpu and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 8) - 2))

        vis = ort.InferenceSession(p_vis, sess_options=so, providers=provs)
        emb = ort.InferenceSession(p_emb, sess_options=so, providers=provs)
        enc = ort.InferenceSession(p_enc, sess_options=so, providers=provs)
        dec0 = ort.InferenceSession(p_dec0, sess_options=so, providers=provs)

        tok = Tokenizer.from_file(p_tok)
        if hasattr(tok, "compile") and not hasattr(tok, "encode"):
            tok = tok.compile()

        bundle = (vis, emb, enc, dec0, tok)
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择、粘贴或抓拍一张输入图片")

        task_lbl = str(inputs["task_mode"])
        task_tag, prompt_tpl = "<OD>", "Locate the objects with category name in the image."
        for lbl, tag, tpl in _TASKS:
            if lbl == task_lbl:
                task_tag, prompt_tpl = tag, tpl
                break

        query = str(inputs.get("query_text") or "").strip()
        if "{input}" in prompt_tpl:
            if not query:
                raise ValueError("当前模式需要在「指定目标」中输入英文描述（例如 glasses, red cap, person）")
            prompt_text = prompt_tpl.format(input=query)
        else:
            prompt_text = prompt_tpl

        max_tokens = int(inputs["max_tokens"])
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.08, "正在加载 Florence-2 ONNX 模型...")
        vis, emb, enc, dec0, tok = self._get_bundle(ctx, use_gpu)
        ctx.check_cancelled()

        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        im = Image.fromarray(rgb, mode="RGB").resize((768, 768), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        px = ((arr.transpose(2, 0, 1) - _MEAN) / _STD)[None].astype(np.float32)

        ctx.report_progress(0.20, "正在编码图像视觉特征...")
        img_feats = vis.run(None, {"pixel_values": px})[0].astype(np.float32)
        ctx.check_cancelled()

        prompt_ids = np.array([tok.encode(prompt_text).ids], dtype=np.int64)
        prompt_embeds = emb.run(None, {"input_ids": prompt_ids})[0].astype(np.float32)

        enc_embeds = np.concatenate([img_feats, prompt_embeds], axis=1)
        enc_mask = np.ones((1, enc_embeds.shape[1]), dtype=np.int64)
        ctx.report_progress(0.35, "正在融合图像与任务指令...")
        enc_hidden = enc.run(None, {"attention_mask": enc_mask, "inputs_embeds": enc_embeds})[0].astype(np.float32)
        ctx.check_cancelled()

        # Autoregressive decoding using dynamic-length decoder_model_fp16 (decoder_start_token_id = 2)
        dec_ids: list[int] = [2]
        gen_ids: list[int] = []
        eos_id = 2
        logits_name = dec0.get_outputs()[0].name

        for step_i in range(max_tokens):
            ctx.check_cancelled()
            dec_emb = emb.run(None, {"input_ids": np.array([dec_ids], dtype=np.int64)})[0].astype(np.float32)
            logits = dec0.run(
                [logits_name],
                {
                    "encoder_attention_mask": enc_mask,
                    "encoder_hidden_states": enc_hidden,
                    "inputs_embeds": dec_emb,
                },
            )[0][0, -1, :]
            next_id = int(np.argmax(logits))
            if next_id == eos_id:
                break
            gen_ids.append(next_id)
            dec_ids.append(next_id)
            if step_i % 16 == 0:
                ctx.report_progress(0.40 + 0.55 * (step_i / max(1, max_tokens)), f"正在解析画面物体 ({step_i + 1} tokens)...")

        raw_text = tok.decode(gen_ids, skip_special_tokens=False)
        clean_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        elapsed = time.perf_counter() - t0

        is_ocr = task_tag == "<OCR_WITH_REGION>"
        dets = _parse_florence_boxes(raw_text, w, h, is_ocr=is_ocr)

        rows = [
            {
                "序号": idx + 1,
                "类别 / 描述": d["label"],
                "X1": d["box"][0],
                "Y1": d["box"][1],
                "X2": d["box"][2],
                "Y2": d["box"][3],
                "宽": d["box"][2] - d["box"][0],
                "高": d["box"][3] - d["box"][1],
            }
            for idx, d in enumerate(dets)
        ]

        if dets:
            summary_lines = [f"推理后端: {vis.get_providers()[0]} | 耗时: {elapsed:.2f}s | 检测到 {len(dets)} 个目标"]
            for idx, d in enumerate(dets):
                x1, y1, x2, y2 = d["box"]
                summary_lines.append(f"{idx + 1}. {d['label']}  [{x1}, {y1}, {x2}, {y2}]")
            summary_str = "\n".join(summary_lines)
        else:
            summary_str = f"推理后端: {vis.get_providers()[0]} | 耗时: {elapsed:.2f}s\n\n{clean_text or raw_text}"

        return {
            "vis": (rgb, dets),
            "table": rows,
            "summary": summary_str,
        }
