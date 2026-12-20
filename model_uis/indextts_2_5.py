"""IndexTTS-2.5 (ONNX) B站开源工业级高自然度声音克隆专属 UI."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

from ui_sdk import (
    AudioInput,
    AudioOutput,
    JsonOutput,
    ModelUI,
    MultilineTextInput,
    Select,
    SteppedSlider,
)


def _write_wav_16k(path: str, samples: np.ndarray, sr: int) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(max(8000, int(sr)))
        wf.writeframes(pcm.tobytes())


def _read_wav_float(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


class IndexTTS25OnnxUI(ModelUI):
    title = "IndexTTS-2.5 工业级高自然度声音克隆 (ONNX)"
    description = (
        "B站开源 IndexTTS-2.5 纯 ONNX 推理界面（支持中文/英文/日语/粤语，音色与情感解耦，多音字极准）。"
        "依赖官方轻量纯 ONNX 推理包 `index-tts-2.5-onnx`（无需 PyTorch）。"
    )
    needs_ort_session = False

    def build_inputs(self):
        return [
            AudioInput(
                "ref_audio",
                label="参考人声",
                sample_rate=22050,
                tooltip="导入或录制 5~12 秒目标说话人的清晰人声样本",
            ),
            MultilineTextInput(
                "text",
                label="合成文本",
                default="大家好，欢迎体验 IndexTTS 2.5，它能自然流畅地还原说话人的音色与语气。",
                height=115.0,
                tooltip="输入要合成的文本（支持中文、英文、日语及多音字精准朗读）",
            ),
            AudioInput(
                "emo_audio",
                label="情感参考 (可选)",
                sample_rate=22050,
                tooltip="可选：导入另一段带有特定情绪的音频，实现「用参考人声的音色 + 情感参考的情绪」合成",
            ),
            SteppedSlider(
                "emo_alpha",
                label="情感权重",
                min_val=0.0,
                max_val=1.0,
                default=0.80,
                step=0.05,
                tooltip="情感参考音频的影响权重（仅提供「情感参考」时生效）",
            ),
            Select(
                "device",
                label="计算设备",
                options=["自动优先 GPU (CUDA)", "仅使用 CPU"],
                default=0,
                tooltip="IndexTTS-2.5 FP32 完整版在 RTX GPU 上使用 CUDA 推理速度远快于 CPU",
            ),
        ]

    def build_outputs(self):
        return [
            AudioOutput("audio", label="克隆语音输出（可缩放选区播放 · 保存 WAV / MP3）"),
            JsonOutput("info", label="IndexTTS-2.5 合成信息", height=120.0),
        ]

    def run(self, ctx, inputs):
        import importlib.util

        if importlib.util.find_spec("index_tts_2_5_onnx") is None:
            raise RuntimeError(
                "尚未安装纯 ONNX 推理驱动包 `index-tts-2.5-onnx`。\n"
                f"请在终端运行一次：\n{sys.executable} -m pip install index-tts-2.5-onnx\n"
                "安装完成后直接重新点击「运行推理」即可（无需 PyTorch）。"
            )

        aud = inputs["ref_audio"]
        ref_samples = aud.get("samples") if isinstance(aud, dict) else None
        ref_sr = int(aud.get("sample_rate", 22050)) if isinstance(aud, dict) else 22050
        if ref_samples is None or len(ref_samples) < int(0.5 * ref_sr):
            raise ValueError("请先导入或录制一段 5~12 秒的参考人声")

        text = str(inputs["text"] or "").strip()
        if not text:
            raise ValueError("请输入要合成的文本内容")

        use_cuda = "GPU" in str(inputs["device"]) or "CUDA" in str(inputs["device"])
        emo_aud = inputs.get("emo_audio")
        emo_samples = emo_aud.get("samples") if isinstance(emo_aud, dict) else None
        emo_sr = int(emo_aud.get("sample_rate", 22050)) if isinstance(emo_aud, dict) else 22050
        emo_alpha = float(inputs["emo_alpha"])

        model_dir = ctx.model_dir
        if not os.path.isfile(os.path.join(model_dir, "bigvgan.onnx")):
            raise FileNotFoundError(f"IndexTTS-2.5 模型目录不完整，未找到 bigvgan.onnx: {model_dir}")

        with tempfile.TemporaryDirectory(prefix="indextts_") as td:
            ref_path = os.path.join(td, "ref.wav")
            out_path = os.path.join(td, "out.wav")
            _write_wav_16k(ref_path, np.asarray(ref_samples, dtype=np.float32), ref_sr)

            cmd = [
                sys.executable, "-m", "index_tts_2_5_onnx",
                "synth",
                "--model-dir", model_dir,
                "--ref", ref_path,
                "--text", text,
                "--out", out_path,
                "--device", "cuda" if use_cuda else "cpu",
            ]
            if emo_samples is not None and len(emo_samples) >= int(0.5 * emo_sr):
                emo_path = os.path.join(td, "emo.wav")
                _write_wav_16k(emo_path, np.asarray(emo_samples, dtype=np.float32), emo_sr)
                cmd.extend(["--emo-ref", emo_path, "--emo-alpha", f"{emo_alpha:.2f}"])

            ctx.report_progress(0.15, "正在调用 IndexTTS-2.5 ONNX 推理...")
            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="ignore")
            while proc.poll() is None:
                if ctx.is_cancelled:
                    proc.terminate()
                    ctx.check_cancelled()
                time.sleep(0.2)
            _, stderr = proc.communicate()
            if proc.returncode != 0 or not os.path.isfile(out_path):
                raise RuntimeError(f"IndexTTS-2.5 推理失败:\n{(stderr or '')[-800:]}")

            wav, sr = _read_wav_float(out_path)
            elapsed = time.perf_counter() - t0
            dur = len(wav) / float(max(1, sr))

        return {
            "audio": (wav, sr),
            "info": {
                "计算设备": "CUDA" if use_cuda else "CPU",
                "合成音频时长": f"{dur:.2f}s",
                "采样率": f"{sr} Hz",
                "合成耗时": f"{elapsed:.2f}s (RTF={elapsed / max(0.01, dur):.2f})",
            },
        }
