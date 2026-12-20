"""多图统计反推无损去平铺半透明水印管线（可选联动 LaMa 精修残留）."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from ui_sdk import (
    Checkbox,
    FileInput,
    ImageInput,
    ImageOutput,
    JsonOutput,
    ModelUI,
    SteppedSlider,
)


def _read_rgb(path: str) -> np.ndarray | None:
    try:
        if not path or not os.path.isfile(path) or os.path.getsize(path) == 0:
            return None
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def _save_rgb(path: str, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, bgr)
    if ok:
        buf.tofile(path)


class MultiImageWatermarkRemoveUI(ModelUI):
    title = "多图统计反推无损去平铺半透明水印"
    description = (
        "把同一网站下载的多张带相同平铺半透明水印的图片放在一个文件夹里（建议 5~30 张），"
        "程序通过对多图局部高频残差取中位数，精确反推出水印模板并做线性逆运算无损还原底图，支持微调透明度与批量导出。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            FileInput("folder", label="1. 包含多张同源带水印图片的文件夹（用于统计反推水印）", mode="folder"),
            ImageInput("target_image", label="2. 指定预览目标图（留空则默认取文件夹第 1 张图）", allow_camera=False, preview_height=300.0),
            SteppedSlider("strength", label="水印抵消强度（键盘方向键微调直到水印消失）", min_val=0.20, max_val=2.50, default=1.00, step=0.05),
            SteppedSlider("alpha_est", label="估计水印透明度 α（半透明一般 0.15 ~ 0.45）", min_val=0.05, max_val=0.80, default=0.28, step=0.02),
            SteppedSlider("noise_gate", label="残差降噪门限（过滤背景噪声，只留水印笔画）", min_val=0.0, max_val=30.0, default=4.5, step=0.5, fmt="%.1f"),
            SteppedSlider("blur_k", label="局部背景估计窗口 (px，略大于水印笔画宽度)", min_val=11, max_val=65, default=25, step=2, is_int=True),
            SteppedSlider("max_samples", label="参与统计的最大图片数（越多模板越干净）", min_val=3, max_val=60, default=20, step=1, is_int=True),
            Checkbox("batch_export", label="同时批量处理文件夹全部同尺寸图片并保存到 exports/dewatermarked/", default=False),
            Checkbox("lama_refine", label="联动本地 LaMa 对高强度水印残影做二次精修（需已下载 LaMa）", default=False),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="去水印前后对比（并排 / 卷帘对比 / 放大细节 / 保存 PNG）", height=440.0),
            ImageOutput("template_vis", label="反推提取出的全图平铺水印模板（用于检查提取是否干净）", height=320.0),
            JsonOutput("info", label="统计反推与导出信息", height=120.0),
        ]

    def _estimate_alpha_and_color(self, imgs: list[np.ndarray], blur_k: int) -> tuple[np.ndarray, float]:
        """Estimate exact per-pixel watermark opacity alpha(y, x) via normalized median across images.

        Since I_k = (1 - a) * B_k + a * W, we have (I_k - B_k) / (W - B_k) = a,
        which is invariant to each image's background color B_k!
        """
        k = max(3, min(31, int(blur_k) | 1))
        raw_res = []
        bgs = []
        for im in imgs:
            f = im.astype(np.float32)
            # Median blur ignores thin watermark strokes far better than Gaussian blur
            bg = cv2.medianBlur(im, k).astype(np.float32)
            raw_res.append(f - bg)
            bgs.append(bg)
        med_res = np.median(np.stack(raw_res, axis=0), axis=0)
        # Detect whether watermark is predominantly bright (W=255) or dark (W=0)
        strong = med_res[np.abs(med_res) > 3.0]
        wm_color = 255.0 if (strong.size == 0 or float(np.mean(strong)) >= 0.0) else 0.0

        alphas = []
        for res, bg in zip(raw_res, bgs):
            denom = wm_color - bg
            valid = np.abs(denom) > 25.0
            a = np.where(valid, res / np.where(valid, denom, 1.0), 0.0)
            alphas.append(np.clip(a, 0.0, 0.85))
        # Take median across images, then average across RGB channels for clean grayscale alpha map
        alpha_rgb = np.median(np.stack(alphas, axis=0), axis=0).astype(np.float32)
        alpha_gray = np.median(alpha_rgb, axis=2, keepdims=True)
        return alpha_gray, wm_color

    def _invert_one(
        self,
        rgb: np.ndarray,
        alpha_map: np.ndarray,
        wm_color: float,
        strength: float,
        alpha_cap: float,
        noise_gate: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact linear watermark inversion: B = (I - a_eff * W) / (1 - a_eff)."""
        gate = max(0.0, noise_gate / 255.0)
        soft = np.clip((alpha_map - gate) / max(0.01, gate + 0.03), 0.0, 1.0)
        a_eff = np.clip(alpha_map * soft * strength, 0.0, min(0.85, alpha_cap))

        f = rgb.astype(np.float32)
        restored = (f - a_eff * wm_color) / np.maximum(0.15, 1.0 - a_eff)
        out_u8 = np.clip(np.round(restored), 0, 255).astype(np.uint8)
        mask_u8 = (a_eff[:, :, 0] > 0.08).astype(np.uint8) * 255
        return out_u8, mask_u8

    def run(self, ctx, inputs):
        folder = str(inputs["folder"] or "").strip()
        if not folder or not os.path.isdir(folder):
            raise ValueError("请先选择一个包含多张同源带水印图片的文件夹（建议 5 张以上）")

        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        files = sorted(
            os.path.join(folder, fn)
            for fn in os.listdir(folder)
            if fn.lower().endswith(exts) and os.path.isfile(os.path.join(folder, fn))
        )
        if len(files) < 2:
            raise ValueError("文件夹内可用图片少于 2 张，多图统计反推至少需要 2 张（建议 5~20 张）同源图片")

        target_rgb = inputs.get("target_image")
        if target_rgb is None:
            for fp in files:
                target_rgb = _read_rgb(fp)
                if target_rgb is not None:
                    break
        if target_rgb is None:
            raise RuntimeError("文件夹内没有可解码的有效图片")
        th, tw = target_rgb.shape[:2]

        max_samples = max(2, int(inputs["max_samples"]))
        sample_imgs: list[np.ndarray] = []
        same_size_files: list[str] = []
        for fp in files:
            im = _read_rgb(fp)
            if im is None:
                continue
            if im.shape[:2] == (th, tw):
                same_size_files.append(fp)
                if len(sample_imgs) < max_samples:
                    sample_imgs.append(im)

        # If fewer than 2 exact same-size images, resize other images to (tw, th) for normalized watermark estimation
        resized_used = False
        if len(sample_imgs) < 2:
            resized_used = True
            sample_imgs.clear()
            for fp in files[:max_samples]:
                im = _read_rgb(fp)
                if im is not None:
                    if im.shape[:2] != (th, tw):
                        im = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
                    sample_imgs.append(im)

        strength = float(inputs["strength"])
        alpha_est = float(inputs["alpha_est"])
        noise_gate = float(inputs["noise_gate"])
        blur_k = int(inputs["blur_k"])
        do_batch = bool(inputs["batch_export"])
        do_lama = bool(inputs["lama_refine"])

        alpha_map, wm_color = self._estimate_alpha_and_color(sample_imgs, blur_k)
        out_rgb, wm_mask = self._invert_one(target_rgb, alpha_map, wm_color, strength, max(0.5, alpha_est * 2.0), noise_gate)

        # Optional LaMa secondary refinement
        lama_used = False
        if do_lama and np.any(wm_mask > 127):
            lama_entry = ctx.get_model("lama_inpaint")
            if lama_entry is not None and lama_entry.exists:
                from core.runtime import get_runtime_manager
                from model_uis.lama_inpaint import run_lama_inpaint
                rt = get_runtime_manager()
                sess, _ = rt.get_session(lama_entry.model_path)
                spec = rt.get_spec(lama_entry.model_path)
                out_rgb = run_lama_inpaint(sess, spec, out_rgb, wm_mask, dilate_px=2, feather_px=2, keep_unmasked=True)
                lama_used = True

        # Visualize extracted watermark alpha map
        tpl_vis = np.repeat(np.clip(alpha_map * 255.0 * 2.2, 0, 255).astype(np.uint8), 3, axis=2)

        exported_count = 0
        export_dir = ""
        if do_batch:
            export_dir = str(Path("exports") / "dewatermarked")
            os.makedirs(export_dir, exist_ok=True)
            targets = same_size_files if same_size_files else files
            for fp in targets:
                im = _read_rgb(fp)
                if im is None:
                    continue
                if im.shape[:2] != (th, tw):
                    continue
                fixed, _ = self._invert_one(im, alpha_map, wm_color, strength, max(0.5, alpha_est * 2.0), noise_gate)
                _save_rgb(os.path.join(export_dir, os.path.basename(fp)), fixed)
                exported_count += 1

        return {
            "compare": (target_rgb, out_rgb),
            "template_vis": tpl_vis,
            "info": {
                "参与反推图片数": len(sample_imgs),
                "尺寸对齐方式": "缩放对齐" if resized_used else "原尺寸精确对齐",
                "提取水印像素占比": f"{float(np.mean(wm_mask > 127)) * 100:.2f}%",
                "联动 LaMa 二次精修": lama_used,
                "批量导出数量": exported_count,
                "批量导出目录": export_dir or "-",
            },
        }
