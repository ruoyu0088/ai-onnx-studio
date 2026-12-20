"""StarVector-1B (ONNX) 端到端图像转 SVG 矢量大模型专属 UI."""

from __future__ import annotations

import io
import os
import time

import numpy as np
from PIL import Image, ImageOps

from ui_sdk import (
    ImageInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    Select,
    SteppedSlider,
    SvgOutput,
)

_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
_EOS = 0


def _pad_square_white(rgb: np.ndarray) -> Image.Image:
    im = Image.fromarray(rgb, mode="RGB")
    w, h = im.size
    m = max(w, h)
    return ImageOps.expand(im, ((m - w) // 2, (m - h) // 2, m - w - (m - w) // 2, m - h - (m - h) // 2), fill=(255, 255, 255))


def _rasterize_svg(svg_str: str, size: int = 512) -> np.ndarray | None:
    if not svg_str or "<svg" not in svg_str:
        return None
    try:
        import resvg_py
        from ui_sdk.outputs import _repair_svg_xml
        try:
            png = resvg_py.svg_to_bytes(svg_string=svg_str, width=size, height=size, dpi=96.0)
        except Exception:
            png = resvg_py.svg_to_bytes(svg_string=_repair_svg_xml(svg_str), width=size, height=size, dpi=96.0)
        im = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return np.asarray(bg, dtype=np.uint8)
    except Exception:
        return None


class StarVector1BSvgUI(ModelUI):
    title = "StarVector-1B 图像转 SVG 矢量大模型 (ONNX)"
    description = (
        "端到端 1B 视觉语言大模型直接生成干净、语义化的 SVG 矢量代码，"
        "最擅长图标、Logo、简笔画与扁平图形。支持 CUDA GPU 加速、卷帘对比与一键保存 .svg。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            ImageInput(
                "image",
                label="输入图片",
                allow_camera=False,
                preview_height=300.0,
                tooltip="建议导入简洁图标、Logo、扁平插画或白底线稿（会自动白底补齐为正方形）",
            ),
            SteppedSlider(
                "max_tokens",
                label="最大 Token",
                min_val=256,
                max_val=4096,
                default=2048,
                step=128,
                is_int=True,
                tooltip="生成的 SVG 代码最大长度；简单图标约 300~800，复杂 Logo 建议 2048~3072",
            ),
            SteppedSlider(
                "render_size",
                label="预览分辨率",
                min_val=256,
                max_val=1024,
                default=512,
                step=128,
                is_int=True,
                tooltip="右侧对比预览图的光栅化渲染尺寸（不影响导出的矢量 SVG 无限清晰度）",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA > CPU)", "仅使用 CPU"],
                default=0,
                tooltip="推荐开启 CUDA，在 RTX 显卡上自回归生成速度大幅提升",
            ),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="原图 vs SVG 矢量渲染对比（并排 / 卷帘 / 放大 / 导出 PNG）", height=380.0),
            SvgOutput("svg", label="SVG 矢量图直接预览（滚轮缩放 / 切换透明底 / 保存 SVG & 高清 PNG）", height=320.0),
            JsonOutput("info", label="StarVector 生成统计", height=110.0),
        ]

    def _get_bundle(self, ctx, use_gpu: bool):
        from core.runtime import ensure_cuda_dlls_preloaded
        ensure_cuda_dlls_preloaded()
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = ctx.model_dir
        for fn in ("image.onnx", "embed.onnx", "decoder.onnx", "tokenizer.json"):
            if not os.path.isfile(os.path.join(model_dir, fn)):
                raise FileNotFoundError(f"StarVector 目录缺少文件 ({fn}): {model_dir}")

        ck = f"sv1b|{model_dir}|{use_gpu}"
        cached = ctx.get_cache(ck)
        if cached is not None:
            return cached

        avail = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in avail:
            provs: list = [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
            is_gpu = True
        else:
            provs = ["CPUExecutionProvider"]
            is_gpu = False

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 8) - 2))

        sessions = {
            name: ort.InferenceSession(os.path.join(model_dir, f"{name}.onnx"), sess_options=so, providers=provs)
            for name in ("image", "embed", "decoder")
        }
        ro = ort.RunOptions()
        if is_gpu:
            ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")

        tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        if hasattr(tok, "compile") and not hasattr(tok, "encode"):
            tok = tok.compile()
        bundle = (sessions, ro, tok)
        ctx.set_cache(ck, bundle)
        return bundle

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择或粘贴一张要转为 SVG 矢量的图片")

        max_tokens = int(inputs["max_tokens"])
        render_size = int(inputs["render_size"])
        use_gpu = "GPU" in str(inputs["device"])

        ctx.report_progress(0.05, "正在加载 StarVector-1B ONNX 模型...")
        sessions, ro, tok = self._get_bundle(ctx, use_gpu)
        ctx.check_cancelled()

        sq_im = _pad_square_white(rgb)
        x = np.asarray(sq_im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
        px = ((x.transpose(2, 0, 1) - _MEAN) / _STD)[None].astype(np.float32)

        t0 = time.perf_counter()
        ctx.report_progress(0.12, "正在编码图像视觉特征...")
        prefix = sessions["image"].run(None, {"image": px}, ro)[0]
        prompt = tok.encode("<svg", add_special_tokens=False).ids
        end_seq = tok.encode("</svg>", add_special_tokens=False).ids

        e = sessions["embed"].run(None, {"input_ids": np.asarray([prompt], dtype=np.int64)}, ro)[0].astype(np.float32)
        h = np.concatenate([prefix.astype(np.float32), e], axis=1)

        dec = sessions["decoder"]
        ins = {i.name: i for i in dec.get_inputs()}
        past_names = [n for n in ins if n.startswith("past_key_values.")]
        pk = ins[past_names[0]]
        kv_dim = int(pk.shape[2])
        kv_dt = np.float16 if pk.type == "tensor(float16)" else np.float32
        e_dt = np.float16 if ins["inputs_embeds"].type == "tensor(float16)" else np.float32

        past = [np.zeros((1, 0, kv_dim), dtype=kv_dt)] * len(past_names)
        pos = 0
        out_ids: list[int] = []

        for step_i in range(max_tokens):
            ctx.check_cancelled()
            seq_len = h.shape[1]
            feeds = {
                "inputs_embeds": h.astype(e_dt),
                "position_ids": np.arange(pos, pos + seq_len, dtype=np.int64)[None],
                **dict(zip(past_names, past)),
            }
            res = dec.run(None, feeds, ro)
            past = res[1:]
            pos += seq_len
            tok_id = int(np.argmax(res[0][0]))
            if tok_id == _EOS:
                break
            out_ids.append(tok_id)
            if end_seq and out_ids[-len(end_seq):] == end_seq:
                break
            if step_i % 16 == 0:
                ctx.report_progress(0.15 + 0.78 * (step_i / max(1, max_tokens)), f"生成 SVG 代码中 ({step_i + 1}/{max_tokens} tokens)...")
            h = sessions["embed"].run(None, {"input_ids": np.asarray([[tok_id]], dtype=np.int64)}, ro)[0].astype(np.float32)

        svg_text = tok.decode(prompt + out_ids, skip_special_tokens=True).strip()
        if "<svg" in svg_text and "</svg>" not in svg_text:
            svg_text = svg_text + "\n</svg>"

        ctx.report_progress(0.95, "正在光栅化渲染 SVG 预览...")
        rendered = _rasterize_svg(svg_text, size=render_size)
        orig_sq = np.asarray(sq_im.resize((render_size, render_size), Image.LANCZOS), dtype=np.uint8)
        elapsed = time.perf_counter() - t0

        return {
            "compare": (orig_sq, rendered) if rendered is not None else orig_sq,
            "svg": svg_text,
            "info": {
                "推理后端": dec.get_providers()[0],
                "生成 Token 数": len(out_ids),
                "SVG 字符数": len(svg_text),
                "渲染预览有效": rendered is not None,
                "生成耗时": f"{elapsed:.2f}s",
            },
        }
