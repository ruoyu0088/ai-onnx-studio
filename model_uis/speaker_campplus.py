import os
import math
import numpy as np
import scipy.signal

from ui_sdk import (
    ModelUI,
    AudioInput,
    SteppedSlider,
    NumberInput,
    Checkbox,
    Select,
    TextOutput,
    TableOutput,
    JsonOutput,
)


class CustomModelUI(ModelUI):
    title = "3D-Speaker CAM++ 声纹提取"
    description = (
        "基于阿里达摩院 3D-Speaker CAM++ 模型的说话人声纹提取工具。"
        "支持中文、日语等 16 kHz 语音，提取 192 维声纹向量，"
        "可用于会议说话人聚类、声纹比较和身份匹配。"
    )

    needs_ort_session = True

    SAMPLE_RATE = 16000
    FEATURE_DIM = 80
    EMBEDDING_DIM = 192

    # ---------------------------------------------------------
    # UI 输入定义
    # ---------------------------------------------------------

    def build_inputs(self):
        return [
            AudioInput(
                "audio",
                label="输入语音（支持文件选择和麦克风录音）",
                sample_rate=16000,
            ),

            Select(
                "mode",
                label="分析模式",
                options=[
                    "提取单段语音声纹",
                    "分段提取声纹（会议说话人分析）",
                ],
                default=0,
            ),

            SteppedSlider(
                "segment_duration",
                label="分段时长（秒）",
                min_val=1.0,
                max_val=10.0,
                default=3.0,
                step=0.5,
                fmt="%.1f",
            ),

            SteppedSlider(
                "segment_overlap",
                label="分段重叠比例",
                min_val=0.0,
                max_val=0.75,
                default=0.25,
                step=0.05,
                fmt="%.2f",
            ),

            NumberInput(
                "min_segment_duration",
                label="最短有效语音段（秒）",
                default=1.0,
                min_val=0.5,
                max_val=10.0,
                step=0.5,
            ),

            Checkbox(
                "normalize_embedding",
                label="对输出声纹向量进行 L2 归一化",
                default=True,
            ),

            Checkbox(
                "remove_silence",
                label="自动过滤低能量静音片段",
                default=True,
            ),

            SteppedSlider(
                "silence_threshold",
                label="静音检测阈值（相对 RMS）",
                min_val=0.01,
                max_val=0.30,
                default=0.05,
                step=0.01,
                fmt="%.2f",
            ),
        ]

    # ---------------------------------------------------------
    # UI 输出定义
    # ---------------------------------------------------------

    def build_outputs(self):
        return [
            TextOutput(
                "summary",
                label="声纹分析报告",
            ),

            TableOutput(
                "segments",
                label="分段声纹提取结果",
            ),

            JsonOutput(
                "embedding",
                label="192 维声纹向量",
            ),

            TableOutput(
                "similarity",
                label="分段声纹相似度矩阵",
            ),
        ]

    # ---------------------------------------------------------
    # 音频预处理
    # ---------------------------------------------------------

    def _prepare_audio(self, audio_data):
        if audio_data is None:
            raise ValueError("请先选择或录制一段语音。")

        samples = audio_data.get("samples")

        if samples is None:
            raise ValueError(
                "没有获取到音频数据，请重新选择音频文件或录制语音。"
            )

        audio = np.asarray(samples, dtype=np.float32).reshape(-1)

        if audio.size == 0:
            raise ValueError("输入音频为空，请选择有效的音频文件。")

        if not np.all(np.isfinite(audio)):
            raise ValueError("音频包含无效数值，请检查音频文件。")

        original_rate = int(
            audio_data.get("sample_rate", self.SAMPLE_RATE)
        )

        if original_rate <= 0:
            raise ValueError("音频采样率无效。")

        if original_rate != self.SAMPLE_RATE:
            gcd = math.gcd(original_rate, self.SAMPLE_RATE)

            audio = scipy.signal.resample_poly(
                audio,
                self.SAMPLE_RATE // gcd,
                original_rate // gcd,
            ).astype(np.float32)

        if len(audio) < int(0.5 * self.SAMPLE_RATE):
            raise ValueError(
                "音频长度不足 0.5 秒，无法提取可靠的声纹特征。"
            )

        peak = float(np.max(np.abs(audio)))

        if peak < 1e-7:
            raise ValueError("音频没有检测到有效声音。")

        if peak > 10.0:
            audio = audio / peak

        return np.ascontiguousarray(audio, dtype=np.float32)

    # ---------------------------------------------------------
    # 80 维 FBank 特征提取
    # ---------------------------------------------------------

    def _mel_filterbank(self, sample_rate, n_fft, n_mels):
        """
        构建 Kaldi 风格的 Mel 滤波器组。

        采用 25ms 窗口、10ms 帧移、512 点 FFT。
        """

        low_freq = 20.0
        high_freq = sample_rate / 2.0

        def hz_to_mel(freq):
            return 1127.0 * np.log1p(freq / 700.0)

        def mel_to_hz(mel):
            return 700.0 * np.expm1(mel / 1127.0)

        mel_min = hz_to_mel(low_freq)
        mel_max = hz_to_mel(high_freq)

        mel_points = np.linspace(
            mel_min,
            mel_max,
            n_mels + 2,
        )

        hz_points = mel_to_hz(mel_points)

        frequencies = (
            np.arange(n_fft // 2 + 1)
            * sample_rate / n_fft
        )

        filters = np.zeros(
            (n_mels, len(frequencies)),
            dtype=np.float32,
        )

        for i in range(n_mels):

            left = hz_points[i]
            center = hz_points[i + 1]
            right = hz_points[i + 2]

            rising = (
                (frequencies - left)
                / max(center - left, 1e-8)
            )

            falling = (
                (right - frequencies)
                / max(right - center, 1e-8)
            )

            filters[i] = np.maximum(
                0.0,
                np.minimum(rising, falling),
            )

        return filters

    def _extract_fbank(self, audio):
        """
        提取 [T, 80] 的 Log Mel FBank 特征。

        注意：
        这里实现的是通用 Mel FBank 近似。
        如果模型导出时采用特定 Kaldi FBank 参数，
        应与训练时的参数保持一致。
        """

        sample_rate = self.SAMPLE_RATE

        frame_length = 400
        frame_shift = 160
        n_fft = 512

        if len(audio) < frame_length:
            audio = np.pad(
                audio,
                (0, frame_length - len(audio)),
            )

        # Kaldi 风格的预加重。
        emphasized = np.empty_like(audio)

        emphasized[0] = audio[0]

        emphasized[1:] = (
            audio[1:] - 0.97 * audio[:-1]
        )

        # 分帧。
        num_frames = 1 + (
            len(emphasized) - frame_length
        ) // frame_shift

        indices = (
            np.arange(num_frames)[:, None] * frame_shift
            + np.arange(frame_length)[None, :]
        )

        frames = emphasized[indices]

        # Povey 窗近似。
        window = np.hanning(frame_length) ** 0.85

        frames = frames * window[None, :]

        # FFT。
        spectrum = np.fft.rfft(
            frames,
            n=n_fft,
            axis=1,
        )

        power = (
            np.abs(spectrum) ** 2
        ).astype(np.float32)

        # Mel 滤波器组。
        filters = self._mel_filterbank(
            sample_rate,
            n_fft,
            self.FEATURE_DIM,
        )

        mel_energy = np.matmul(
            power,
            filters.T,
        )

        mel_energy = np.maximum(
            mel_energy,
            1e-10,
        )

        fbank = np.log(mel_energy)

        # 全局均值归一化。
        fbank -= np.mean(
            fbank,
            axis=0,
            keepdims=True,
        )

        return np.ascontiguousarray(
            fbank,
            dtype=np.float32,
        )

    # ---------------------------------------------------------
    # 静音过滤
    # ---------------------------------------------------------

    def _remove_silence(self, audio, threshold=0.05):
        """
        根据短时 RMS 能量过滤静音。

        返回压缩后的音频。
        """

        frame_length = 400
        frame_shift = 160

        if len(audio) < frame_length:
            return audio

        num_frames = (
            len(audio) - frame_length
        ) // frame_shift + 1

        indices = (
            np.arange(num_frames)[:, None] * frame_shift
            + np.arange(frame_length)[None, :]
        )

        frames = audio[indices]

        rms = np.sqrt(
            np.mean(frames ** 2, axis=1)
        )

        max_rms = float(np.max(rms))

        if max_rms < 1e-8:
            return audio

        active = rms > max_rms * threshold

        # 静音边缘保留少量上下文。
        margin = 5

        expanded = active.copy()

        for offset in range(1, margin + 1):
            expanded[offset:] |= active[:-offset]
            expanded[:-offset] |= active[offset:]

        active_indices = np.flatnonzero(expanded)

        if len(active_indices) == 0:
            return audio

        parts = []

        for index in active_indices:

            start = index * frame_shift
            end = start + frame_length

            parts.append(audio[start:end])

        return np.concatenate(parts).astype(np.float32)

    # ---------------------------------------------------------
    # 音频分段
    # ---------------------------------------------------------

    def _split_audio(
        self,
        audio,
        segment_duration,
        overlap,
        min_duration,
    ):
        """按照指定时长和重叠比例切分音频。"""

        segment_size = int(
            segment_duration * self.SAMPLE_RATE
        )

        overlap_size = int(
            segment_size * overlap
        )

        step = max(
            1,
            segment_size - overlap_size,
        )

        segments = []

        start = 0

        while start < len(audio):

            end = min(
                start + segment_size,
                len(audio),
            )

            chunk = audio[start:end]

            duration = len(chunk) / self.SAMPLE_RATE

            if duration >= min_duration:

                segments.append({
                    "start": start / self.SAMPLE_RATE,
                    "end": end / self.SAMPLE_RATE,
                    "audio": chunk,
                })

            if end >= len(audio):
                break

            start += step

        return segments

    # ---------------------------------------------------------
    # ONNX 推理
    # ---------------------------------------------------------

    def _infer_embedding(self, ctx, fbank):
        """
        ONNX 输入：
            x: [N, T, 80]

        ONNX 输出：
            embedding: [N, 192]
        """

        session = ctx.ort_session

        if session is None:
            raise RuntimeError(
                "ONNX 推理会话不可用，请检查模型是否正确加载。"
            )

        inputs_info = session.get_inputs()

        if not inputs_info:
            raise RuntimeError("模型没有输入节点。")

        input_name = inputs_info[0].name

        outputs_info = session.get_outputs()

        if not outputs_info:
            raise RuntimeError("模型没有输出节点。")

        output_name = outputs_info[0].name

        x = np.asarray(
            fbank,
            dtype=np.float32,
        )

        if x.ndim != 2 or x.shape[1] != self.FEATURE_DIM:
            raise RuntimeError(
                "FBank 特征维度错误，预期 [T, 80]，实际为 {}。".format(
                    x.shape
                )
            )

        x = np.expand_dims(x, axis=0)

        x = np.ascontiguousarray(
            x,
            dtype=np.float32,
        )

        result = session.run(
            [output_name],
            {input_name: x},
        )[0]

        embedding = np.asarray(
            result,
            dtype=np.float32,
        )

        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)

        if embedding.ndim != 2:
            raise RuntimeError(
                "声纹输出维度异常：{}".format(
                    embedding.shape
                )
            )

        if embedding.shape[1] != self.EMBEDDING_DIM:
            raise RuntimeError(
                "声纹维度不匹配，预期 192，实际为 {}。".format(
                    embedding.shape[1]
                )
            )

        if not np.all(np.isfinite(embedding)):
            raise RuntimeError(
                "声纹模型输出包含无效数值。"
            )

        return embedding[0]

    # ---------------------------------------------------------
    # 声纹相似度
    # ---------------------------------------------------------

    def _cosine_similarity(self, a, b):
        """计算两个声纹向量的余弦相似度。"""

        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0

        return float(
            np.dot(a, b) / (norm_a * norm_b)
        )

    # ---------------------------------------------------------
    # 主运行接口
    # ---------------------------------------------------------

    def run(self, ctx, inputs):

        # 1. 检查音频。
        audio = self._prepare_audio(
            inputs.get("audio")
        )

        # 2. 读取用户配置。
        mode = inputs.get(
            "mode",
            "提取单段语音声纹",
        )

        segment_duration = float(
            inputs.get("segment_duration", 3.0)
        )

        overlap = float(
            inputs.get("segment_overlap", 0.25)
        )

        min_duration = float(
            inputs.get("min_segment_duration", 1.0)
        )

        normalize = bool(
            inputs.get("normalize_embedding", True)
        )

        remove_silence = bool(
            inputs.get("remove_silence", True)
        )

        silence_threshold = float(
            inputs.get("silence_threshold", 0.05)
        )

        segment_duration = max(
            1.0,
            min(10.0, segment_duration),
        )

        overlap = max(
            0.0,
            min(0.75, overlap),
        )

        min_duration = max(
            0.5,
            min(10.0, min_duration),
        )

        # 3. 根据模式创建分段。
        if mode == "提取单段语音声纹":

            audio_segments = [{
                "start": 0.0,
                "end": len(audio) / self.SAMPLE_RATE,
                "audio": audio,
            }]

        else:

            audio_segments = self._split_audio(
                audio,
                segment_duration,
                overlap,
                min_duration,
            )

        if not audio_segments:
            raise ValueError(
                "没有找到满足最短时长要求的有效音频片段，"
                "请降低最短语音段时长或检查录音。"
            )

        # 4. 提取声纹。
        embeddings = []
        rows = []

        for index, segment in enumerate(
            audio_segments,
            start=1,
        ):

            chunk = segment["audio"]

            # 可选静音过滤。
            if remove_silence:
                processed = self._remove_silence(
                    chunk,
                    silence_threshold,
                )
            else:
                processed = chunk

            if len(processed) < int(
                0.5 * self.SAMPLE_RATE
            ):
                continue

            # FBank。
            fbank = self._extract_fbank(
                processed
            )

            # ONNX 推理。
            embedding = self._infer_embedding(
                ctx,
                fbank,
            )

            # L2 归一化。
            if normalize:

                norm = np.linalg.norm(embedding)

                if norm > 1e-10:
                    embedding = embedding / norm

            embeddings.append(embedding)

            rows.append({
                "片段": index,
                "开始时间": "{:.2f}".format(
                    segment["start"]
                ),
                "结束时间": "{:.2f}".format(
                    segment["end"]
                ),
                "时长": "{:.2f}".format(
                    segment["end"] - segment["start"]
                ),
                "特征维度": embedding.shape[0],
                "特征范数": "{:.4f}".format(
                    np.linalg.norm(embedding)
                ),
                "状态": "成功",
            })

        if not embeddings:
            raise ValueError(
                "所有音频片段均未通过有效语音检查，"
                "请尝试关闭静音过滤或调整分段时长。"
            )

        # 5. 计算声纹相似度矩阵。
        count = len(embeddings)

        similarity_rows = []

        for i in range(count):

            row = {
                "片段": "片段 {}".format(i + 1),
            }

            for j in range(count):

                similarity = self._cosine_similarity(
                    embeddings[i],
                    embeddings[j],
                )

                row["片段 {}".format(j + 1)] = (
                    "{:.4f}".format(similarity)
                )

            similarity_rows.append(row)

        # 6. 输出声纹。
        if count == 1:

            final_embedding = embeddings[0]

        else:

            # 生成整段录音的平均声纹。
            final_embedding = np.mean(
                np.stack(embeddings, axis=0),
                axis=0,
            )

            if normalize:

                norm = np.linalg.norm(
                    final_embedding
                )

                if norm > 1e-10:
                    final_embedding /= norm

        # 7. 构建摘要。
        similarities = []

        for i in range(count):
            for j in range(i + 1, count):
                similarities.append(
                    self._cosine_similarity(
                        embeddings[i],
                        embeddings[j],
                    )
                )

        if similarities:
            mean_similarity = float(
                np.mean(similarities)
            )
        else:
            mean_similarity = 1.0

        summary_lines = [
            "3D-Speaker CAM++ 声纹提取完成",
            "",
            "音频时长：{:.2f} 秒".format(
                len(audio) / self.SAMPLE_RATE
            ),
            "分析模式：{}".format(mode),
            "有效声纹片段：{}".format(count),
            "声纹维度：192",
            "特征归一化：{}".format(
                "开启" if normalize else "关闭"
            ),
            "",
            "平均片段间余弦相似度：{:.4f}".format(
                mean_similarity
            ),
            "",
            "注意事项：",
            "1. CAM++ 提取的是说话人声纹，不是语音转文字模型。",
            "2. 相似度越接近 1，两个片段的声纹越相似。",
            "3. 相似度不能直接等同于说话人身份判断。",
            "4. 当前模型不会自动识别真实人物身份。",
            "5. 会议场景建议先使用 Pyannote 分离说话人时间段，"
            "再对各时间段提取声纹。",
            "6. 不同说话人可能在同一片段中同时发言，"
            "此时提取的声纹可能混合。",
        ]

        summary = "\n".join(summary_lines)

        # 8. 保存缓存，方便后续与其他模型协同。
        ctx.set_cache(
            "speaker_campplus_last_result",
            {
                "embedding": final_embedding.copy(),
                "segment_embeddings": [
                    item.copy() for item in embeddings
                ],
                "segments": audio_segments,
                "sample_rate": self.SAMPLE_RATE,
            },
        )

        # 9. 返回 UI。
        return {
            "summary": summary,

            "segments": rows,

            "embedding": {
                "dimension": self.EMBEDDING_DIM,
                "model": "3D-Speaker CAM++",
                "sample_rate": self.SAMPLE_RATE,
                "vector": final_embedding.tolist(),
                "segment_count": count,
            },

            "similarity": similarity_rows,
        }
