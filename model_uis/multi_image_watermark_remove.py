"""多图统计反推无损去平铺半透明水印管线（支持白/黑/灰/彩色及带阴影水印，可选联动 LaMa 精修）.

v2 修复要点：
1. 迭代反演（默认 3 轮）：用反演结果重新估背景，消除 medianBlur 被水印污染导致的 α 系统性低估
2. 固定颜色模式模板可视化改用 α（原代码错误地显示了 residual）
3. 软阈值过渡宽度 0.025 → 0.008，避免水印抗锯齿边缘被削弱
4. α clip 上限 0.85 → 0.90，强水印区域反演充分
5. 通用模式平滑区 α 兜底（var_b 小时退回残差估计）
6. 批量导出统一存 PNG，避免 JPEG 二次压缩破坏反演结果
7. 批量导出同步联动 LaMa，与预览一致
8. 保留彩色水印三通道 α（不再 median(axis=2) 压扁）
"""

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
    Select,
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
        "程序自动反推全图水印模板与透明度并做精确逆运算还原底图。"
        "内置迭代反演消除背景估计偏差；可用方向键微调「水印抵消强度」补偿残留偏差。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            FileInput("folder", label="1. 包含多张同源带水印图片的文件夹（用于统计反推水印）", mode="folder"),
            ImageInput("target_image", label="2. 指定预览目标图（留空则默认取文件夹第 1 张图）", allow_camera=False, preview_height=300.0),
            Select(
                "wm_mode",
                label="水印颜色与反推模式",
                options=[
                    "自动线性反推（通用：支持白/黑/灰/彩色及带描边阴影水印）",
                    "纯白色半透明水印精确反推 (W = 255)",
                    "纯黑色半透明水印精确反推 (W = 0)",
                ],
                default=0,
            ),
            SteppedSlider("strength", label="水印抵消强度（默认 1.0 即精确反演；残留时微调）", min_val=0.50, max_val=2.00, default=1.00, step=0.05),
            SteppedSlider("noise_gate", label="背景降噪门限（0=全量抵消；调大只消除明显笔画）", min_val=0.0, max_val=25.0, default=2.5, step=0.5, fmt="%.1f"),
            SteppedSlider("blur_k", label="局部背景估计窗口 (px，略大于水印笔画宽度；水印密集时需加大)", min_val=7, max_val=65, default=19, step=2, is_int=True),
            SteppedSlider("max_samples", label="参与统计的最大图片数（越多模板越干净）", min_val=3, max_val=60, default=20, step=1, is_int=True),
            SteppedSlider("iters", label="迭代反演轮数（默认 3；残余明显时可加大）", min_val=1, max_val=6, default=3, step=1, is_int=True),
            Checkbox("batch_export", label="同时批量处理文件夹全部同尺寸图片并保存到 exports/dewatermarked/", default=False),
            Checkbox("lama_refine", label="联动本地 LaMa 对高强度水印残影做二次精修（需已下载 LaMa）", default=False),
        ]

    def build_outputs(self):
        return [
            ImageOutput("compare", label="去水印前后对比（并排 / 卷帘对比 / 放大细节 / 保存 PNG）", height=440.0),
            ImageOutput("template_vis", label="反推提取出的全图水印模板（检查是否清晰对齐）", height=320.0),
            JsonOutput("info", label="统计反推与导出信息", height=140.0),
        ]

    def _local_bg(self, im: np.ndarray, blur_k: int) -> np.ndarray:
        k = max(3, int(blur_k) | 1)
        if k <= 31:
            return cv2.medianBlur(im, k).astype(np.float32)
        return cv2.GaussianBlur(im.astype(np.float32), (k, k), 0)

    # ------------------------------------------------------------------
    # 核心修复 1：迭代反演 + 用反演后的干净图重新估背景
    # ------------------------------------------------------------------
    def _fit_watermark_fixed_color(
        self, imgs: list[np.ndarray], blur_k: int, stack_i: np.ndarray,
        wm_c: float, n_iters: int,
    ) -> dict:
        model = None
        for it in range(max(1, n_iters)):
            if model is None:
                stack_bg = np.stack([self._local_bg(im, blur_k) for im in imgs], axis=0)
            else:
                cleaned_imgs = []
                for im in imgs:
                    c, _ = self._invert_one(im, model, 1.0, 0.0, blur_k)
                    cleaned_imgs.append(c)
                stack_bg = np.stack([self._local_bg(c, blur_k) for c in cleaned_imgs], axis=0)

            stack_res = stack_i - stack_bg
            denom = wm_c - stack_bg
            valid = np.abs(denom) > 20.0
            alphas = np.where(valid, stack_res / np.where(valid, denom, 1.0), 0.0)
            alphas = np.clip(alphas, 0.0, 0.90)                     # 上限 0.85 → 0.90
            alpha_new = np.median(alphas, axis=0).astype(np.float32)
            alpha_new = np.median(alpha_new, axis=2, keepdims=True)  # 单色水印 → 单通道

            new_model = {
                "kind": "fixed_color",
                "alpha": alpha_new,
                "wm_color": wm_c,
                "residual": np.median(stack_res, axis=0),
            }
            if model is not None:
                diff = float(np.mean(np.abs(new_model["alpha"] - model["alpha"])))
                model = new_model
                if diff < 0.003:
                    break
            else:
                model = new_model
        return model

    def _fit_watermark_general(
        self, imgs: list[np.ndarray], blur_k: int, stack_i: np.ndarray,
        n_iters: int,
    ) -> dict:
        model = None
        for it in range(max(1, n_iters)):
            if model is None:
                stack_bg = np.stack([self._local_bg(im, blur_k) for im in imgs], axis=0)
            else:
                cleaned_imgs = []
                for im in imgs:
                    c, _ = self._invert_one(im, model, 1.0, 0.0, blur_k)
                    cleaned_imgs.append(c)
                stack_bg = np.stack([self._local_bg(c, blur_k) for c in cleaned_imgs], axis=0)

            stack_res = stack_i - stack_bg
            med_res = np.median(stack_res, axis=0).astype(np.float32)

            # OLS 估计 alpha（保留三通道，不再 median 压扁）
            mean_i = np.mean(stack_i, axis=0)
            mean_b = np.mean(stack_bg, axis=0)
            db = stack_bg - mean_b[None, ...]
            di = stack_i - mean_i[None, ...]
            var_b = np.mean(db * db, axis=0)
            cov_ib = np.mean(db * di, axis=0)
            has_var = var_b > 120.0
            slope = np.where(has_var, cov_ib / np.where(has_var, var_b, 1.0), 1.0)
            slope = np.clip(slope, 0.35, 1.0)
            alpha_new = np.clip(1.0 - slope, 0.0, 0.90).astype(np.float32)

            # 核心修复 5：平滑区（var_b 小）退回残差估计
            denom_res = np.maximum(1.0, np.abs(mean_b[None, ...] - stack_bg))
            alpha_res_est = np.median(stack_res / denom_res, axis=0).astype(np.float32)
            alpha_res_est = np.clip(alpha_res_est, 0.0, 0.90)
            alpha_new = np.where(has_var, alpha_new, alpha_res_est)

            new_model = {
                "kind": "general",
                "residual": med_res,
                "alpha_ols": alpha_new,
                "mean_b": mean_b,
            }
            if model is not None:
                diff = float(np.mean(np.abs(new_model["alpha_ols"] - model["alpha_ols"])))
                model = new_model
                if diff < 0.003:
                    break
            else:
                model = new_model
        return model

    def _fit_watermark(self, imgs: list[np.ndarray], blur_k: int, mode: str, n_iters: int) -> dict:
        stack_i = np.stack([im.astype(np.float32) for im in imgs], axis=0)
        if "纯白色" in mode or "纯黑色" in mode:
            wm_c = 255.0 if "纯白色" in mode else 0.0
            return self._fit_watermark_fixed_color(imgs, blur_k, stack_i, wm_c, n_iters)
        return self._fit_watermark_general(imgs, blur_k, stack_i, n_iters)

    def _invert_one(
        self,
        rgb: np.ndarray,
        model: dict,
        strength: float,
        noise_gate: float,
        blur_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        f = rgb.astype(np.float32)

        if model["kind"] == "fixed_color":
            alpha = model["alpha"]
            wm_c = float(model["wm_color"])
            gate = max(0.0, noise_gate / 255.0)
            # 核心修复 3：过渡宽度 0.025 → 0.008，保留水印边缘
            mask_w = np.clip((alpha - gate) / 0.008, 0.0, 1.0)
            a_eff = np.clip(alpha * mask_w * strength, 0.0, 0.90)
            restored = (f - a_eff * wm_c) / np.maximum(0.10, 1.0 - a_eff)
            out_u8 = np.clip(np.round(restored), 0, 255).astype(np.uint8)
            mask_u8 = (a_eff[:, :, 0] > 0.04).astype(np.uint8) * 255
            return out_u8, mask_u8

        # 通用模式
        med_res = model["residual"]
        alpha_ols = model["alpha_ols"]
        mean_b = model["mean_b"]
        mag = np.max(np.abs(med_res), axis=2, keepdims=True)
        mask_w = np.clip((mag - noise_gate) / 4.0, 0.0, 1.0)

        bg = self._local_bg(rgb, blur_k)
        delta_bg = mean_b - bg
        est_shift = (med_res + alpha_ols * delta_bg) * mask_w * strength
        restored = f - est_shift

        a_eff = np.clip(alpha_ols * mask_w * min(1.5, strength), 0.0, 0.85)
        restored = bg + (restored - bg) / np.maximum(0.25, 1.0 - a_eff)

        out_u8 = np.clip(np.round(restored), 0, 255).astype(np.uint8)
        mask_u8 = (mag[:, :, 0] > max(6.0, noise_gate * 2.0)).astype(np.uint8) * 255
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

        wm_mode = str(inputs["wm_mode"])
        strength = float(inputs["strength"])
        noise_gate = float(inputs["noise_gate"])
        blur_k = int(inputs["blur_k"])
        n_iters = int(inputs["iters"])
        do_batch = bool(inputs["batch_export"])
        do_lama = bool(inputs["lama_refine"])

        model = self._fit_watermark(sample_imgs, blur_k, wm_mode, n_iters)
        out_rgb, wm_mask = self._invert_one(target_rgb, model, strength, noise_gate, blur_k)

        # LaMa 精修
        lama_used = False
        lama_entry = None
        lama_avail = False
        if do_lama:
            lama_entry = ctx.get_model("lama_inpaint")
            lama_avail = lama_entry is not None and getattr(lama_entry, "exists", False)
            if lama_avail and np.any(wm_mask > 127):
                from core.runtime import get_runtime_manager
                from model_uis.lama_inpaint import run_lama_inpaint
                rt = get_runtime_manager()
                sess, _ = rt.get_session(lama_entry.model_path)
                spec = rt.get_spec(lama_entry.model_path)
                out_rgb = run_lama_inpaint(sess, spec, out_rgb, wm_mask, dilate_px=2, feather_px=2, keep_unmasked=True)
                lama_used = True

        # 核心修复 2：固定颜色模式模板可视化改用 α
        if model["kind"] == "fixed_color":
            tpl = np.clip(model["alpha"][:, :, 0] * 255.0, 0, 255).astype(np.uint8)
            tpl_vis = cv2.cvtColor(tpl, cv2.COLOR_GRAY2RGB)
            peak_val = float(np.max(model["alpha"]))
            peak_label = f"{peak_val:.3f} (α)"
        else:
            res_vis = model["residual"]
            tpl_vis = np.clip(128.0 + res_vis * 2.8, 0, 255).astype(np.uint8)
            peak_val = float(np.max(np.abs(res_vis)))
            peak_label = f"{peak_val:.1f} / 255"

        exported_count = 0
        export_dir = ""
        if do_batch:
            export_dir = str(Path("exports") / "dewatermarked")
            os.makedirs(export_dir, exist_ok=True)
            targets = same_size_files if same_size_files else files

            # 核心修复 7：批量也准备 LaMa
            lama_setup = None
            if do_lama and lama_avail and lama_entry is not None:
                from core.runtime import get_runtime_manager
                from model_uis.lama_inpaint import run_lama_inpaint
                rt = get_runtime_manager()
                sess, _ = rt.get_session(lama_entry.model_path)
                spec = rt.get_spec(lama_entry.model_path)
                lama_setup = (sess, spec, run_lama_inpaint)

            for fp in targets:
                im = _read_rgb(fp)
                if im is None or im.shape[:2] != (th, tw):
                    continue
                fixed, mask_i = self._invert_one(im, model, strength, noise_gate, blur_k)
                if lama_setup is not None and np.any(mask_i > 127):
                    sess, spec, run_lama = lama_setup
                    fixed = run_lama(sess, spec, fixed, mask_i, dilate_px=2, feather_px=2, keep_unmasked=True)
                # 核心修复 6：统一输出 PNG，避免 JPEG 二次压缩
                out_name = os.path.splitext(os.path.basename(fp))[0] + ".png"
                _save_rgb(os.path.join(export_dir, out_name), fixed)
                exported_count += 1

        return {
            "compare": (target_rgb, out_rgb),
            "template_vis": tpl_vis,
            "info": {
                "反推模式": wm_mode,
                "参与反推图片数": len(sample_imgs),
                "迭代轮数": n_iters,
                "尺寸对齐方式": "缩放对齐（水印可能错位，效果较差）" if resized_used else "原尺寸精确对齐",
                "峰值水印强度": peak_label,
                "提取水印像素占比": f"{float(np.mean(wm_mask > 127)) * 100:.2f}%",
                "联动 LaMa 二次精修": lama_used,
                "批量导出数量": exported_count,
                "批量导出目录": export_dir or "-",
                "批量导出格式": "PNG（无损）" if do_batch else "-",
            },
        }