"""MobileNetV4-Small 图像分类专属 UI (Hugging Face 精选测试模型)."""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

from ui_sdk import ImageInput, ModelUI, SteppedSlider, TopKBarOutput


class MobileNetV4ClassifierUI(ModelUI):
    title = "MobileNetV4-Small 图像分类 (ImageNet-1000)"
    description = "读取同目录 config.json 类别标签，输出 Top-K 概率条形图。"

    def build_inputs(self):
        return [
            ImageInput("image", label="输入图片", allow_camera=True, tooltip="选择本地图片、Ctrl+V 粘贴剪贴板或摄像头抓拍"),
            SteppedSlider("topk", label="Top-K 数量", min_val=1, max_val=15, default=5, step=1, is_int=True, tooltip="展示概率最高的前 K 个 ImageNet 分类结果"),
        ]

    def build_outputs(self):
        return [
            TopKBarOutput("topk_bar", label="Top-K 分类概率"),
        ]

    def _load_labels(self, ctx) -> dict[int, str]:
        labels = ctx.get_cache("id2label")
        if labels is not None:
            return labels
        labels = {}
        for cand in (ctx.path_in_dir("config.json"), os.path.join(os.path.dirname(ctx.model_dir), "config.json")):
            if os.path.isfile(cand):
                try:
                    data = json.loads(open(cand, encoding="utf-8").read())
                    for k, v in (data.get("id2label") or {}).items():
                        labels[int(k)] = str(v)
                    break
                except Exception:
                    pass
        ctx.set_cache("id2label", labels)
        return labels

    def run(self, ctx, inputs):
        rgb = inputs["image"]
        if rgb is None:
            raise ValueError("请先选择或粘贴一张输入图片")

        inp = ctx.spec.inputs[0]
        img = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        tensor = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32)

        logits = ctx.ort_session.run(None, {inp.name: tensor})[0][0]
        logits = logits - np.max(logits)
        probs = np.exp(logits) / (np.sum(np.exp(logits)) + 1e-9)

        k = int(inputs["topk"])
        top_idx = np.argsort(probs)[::-1][:k]
        labels = self._load_labels(ctx)
        items = [(labels.get(int(i), f"Class #{int(i)}"), float(probs[i])) for i in top_idx]
        return {"topk_bar": items}
