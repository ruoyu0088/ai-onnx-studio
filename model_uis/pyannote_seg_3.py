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
    SubtitleOutput,
    TableOutput,
    TextOutput,
)


class CustomModelUI(ModelUI):
    title = "Pyannote 3.0 说话人切分"
    description = (
        "基于 Pyannote Segmentation 3.0 的多人语音活动检测。"
        "识别最多三个局部说话人，输出各自的发言起止时间及重叠发言信息。"
    )

    needs_ort_session = True

    SAMPLE_RATE = 16000
    WINDOW_SIZE = 160000
    WINDOW_SHIFT = 16000
    RECEPTIVE_FIELD_SIZE = 991
    RECEPTIVE_FIELD_SHIFT = 270
    NUM_SPEAKERS = 3
    NUM_CLASSES = 7

    # Powerset 类别映射：
    # 0: 无人说话
    # 1: Speaker 1
    # 2: Speaker 2
    # 3: Speaker 3
    # 4: Speaker 1 + Speaker 2
    # 5: Speaker 1 + Speaker 3
    # 6: Speaker 2 + Speaker 3
    POWERSet_MAPPING = np.asarray([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
    ], dtype=np.float32)

    def build_inputs(self):
        return [
            AudioInput(
                "audio",
                label="输入会议录音（自动转换为 16 kHz）",
                sample_rate=16000,
            ),

            SteppedSlider(
                "threshold",
                label="说话人活动阈值",
                min_val=0.1,
                max_val=0.9,
                default=0.5,
                step=0.05,
                fmt="%.2f",
            ),

            NumberInput(
                "merge_gap",
                label="合并间隔（秒）",
                default=0.25,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
            ),

            NumberInput(
                "min_duration",
                label="最短发言时长（秒）",
                default=0.20,
                min_val=0.05,
                max_val=5.0,
                step=0.05,
            ),

            Checkbox(
                "show_overlap",
                label="保留多人同时说话的重叠时间段",
                default=True,
            ),

            Checkbox(
                "window_weighting",
                label="启用窗口加权融合（推荐）",
                default=True,
            ),
        ]

    def build_outputs(self):
        return [
            SubtitleOutput(
                "subtitles",
                label="说话人时间轴",
            ),

            TableOutput(
                "segments",
                label="发言时间段明细",
            ),

            TextOutput(
                "summary",
                label="分析结果摘要",
            ),
        ]

    # ---------------------------------------------------------
    # 音频预处理
    # ---------------------------------------------------------

    def _resample(self, audio, original_rate):
        """将音频重采样至 16 kHz。"""

        if original_rate == self.SAMPLE_RATE:
            return audio.astype(np.float32, copy=False)

        if original_rate <= 0:
            raise ValueError("音频采样率无效。")

        gcd = math.gcd(int(original_rate), self.SAMPLE_RATE)

        up = self.SAMPLE_RATE // gcd
        down = int(original_rate) // gcd

        result = scipy.signal.resample_poly(
            audio,
            up,
            down,
        )

        return result.astype(np.float32)

    def _prepare_audio(self, audio_data):
        """检查音频、转换采样率并进行基础预处理。"""

        if audio_data is None:
            raise ValueError("请先选择或录制一段输入音频。")

        samples = audio_data.get("samples")

        if samples is None:
            raise ValueError("没有获取到有效音频数据，请重新选择或录制音频。")

        audio = np.asarray(samples, dtype=np.float32)

        if audio.size == 0:
            raise ValueError("输入音频为空，请选择有效的音频文件。")

        if not np.all(np.isfinite(audio)):
            raise ValueError("音频包含 NaN 或无穷大数据，请检查输入文件。")

        audio = audio.reshape(-1)

        original_rate = int(
            audio_data.get("sample_rate", self.SAMPLE_RATE)
        )

        if original_rate != self.SAMPLE_RATE:
            audio = self._resample(audio, original_rate)

        if audio.size < 1600:
            raise ValueError("音频长度不足 0.1 秒，无法进行有效的说话人分析。")

        peak = float(np.max(np.abs(audio)))

        if peak < 1e-7:
            raise ValueError("输入音频几乎没有声音，请检查录音文件。")

        # 防止异常幅度导致推理数值不稳定。
        if peak > 10.0:
            audio = audio / peak

        return np.ascontiguousarray(audio, dtype=np.float32)

    # ---------------------------------------------------------
    # ONNX 模型推理
    # ---------------------------------------------------------

    def _get_model_parameters(self, ctx):
        """优先读取 ONNX 模型自身的 metadata。"""

        session = ctx.ort_session

        if session is None:
            raise RuntimeError("没有获取到 ONNX Runtime 推理会话。")

        metadata = session.get_modelmeta().custom_metadata_map

        params = {
            "sample_rate": int(
                metadata.get("sample_rate", self.SAMPLE_RATE)
            ),
            "window_size": int(
                metadata.get("window_size", self.WINDOW_SIZE)
            ),
            "receptive_field_size": int(
                metadata.get(
                    "receptive_field_size",
                    self.RECEPTIVE_FIELD_SIZE,
                )
            ),
            "receptive_field_shift": int(
                metadata.get(
                    "receptive_field_shift",
                    self.RECEPTIVE_FIELD_SHIFT,
                )
            ),
            "num_speakers": int(
                metadata.get("num_speakers", self.NUM_SPEAKERS)
            ),
            "num_classes": int(
                metadata.get("num_classes", self.NUM_CLASSES)
            ),
            "powerset_max_classes": int(
                metadata.get("powerset_max_classes", 2)
            ),
        }

        if params["num_speakers"] != 3:
            raise RuntimeError(
                "当前 UI 实现要求模型支持 3 个局部说话人，"
                "实际模型配置为 {} 个。".format(
                    params["num_speakers"]
                )
            )

        if params["num_classes"] != 7:
            raise RuntimeError(
                "当前模型输出类别数量异常，预期为 7，实际为 {}。".format(
                    params["num_classes"]
                )
            )

        return params

    def _make_windows(self, audio, window_size, window_shift):
        """生成 10 秒窗口，默认每隔 1 秒滑动一次。"""

        total_samples = len(audio)

        if total_samples <= window_size:
            chunk = np.zeros(window_size, dtype=np.float32)
            chunk[:total_samples] = audio
            return [chunk], [0]

        windows = []
        starts = []

        start = 0

        while start + window_size <= total_samples:
            windows.append(
                audio[start:start + window_size]
            )
            starts.append(start)
            start += window_shift

        # 保留末尾未覆盖的音频。
        if starts[-1] + window_size < total_samples:
            last_start = starts[-1] + window_shift

            last_audio = audio[last_start:]

            last_chunk = np.zeros(
                window_size,
                dtype=np.float32,
            )

            length = min(len(last_audio), window_size)

            last_chunk[:length] = last_audio[:length]

            windows.append(last_chunk)
            starts.append(last_start)

        return windows, starts

    def _run_onnx(self, ctx, audio, params):
        """批量执行 ONNX 推理，返回每个窗口的输出。"""

        session = ctx.ort_session

        input_info = session.get_inputs()[0]
        output_info = session.get_outputs()[0]

        input_name = input_info.name
        output_name = output_info.name

        windows, starts = self._make_windows(
            audio,
            params["window_size"],
            int(params["window_size"] * 0.1),
        )

        results = []

        # 分批执行，避免长录音一次性占用过多内存。
        batch_size = 8

        for i in range(0, len(windows), batch_size):

            batch = np.stack(
                windows[i:i + batch_size],
                axis=0,
            )

            # 模型输入要求 [N, 1, T]。
            batch = np.expand_dims(batch, axis=1)

            batch = np.ascontiguousarray(
                batch,
                dtype=np.float32,
            )

            output = session.run(
                [output_name],
                {input_name: batch},
            )[0]

            output = np.asarray(output, dtype=np.float32)

            if output.ndim != 3:
                raise RuntimeError(
                    "模型输出维度错误，预期 [N, T, 7]，实际为 {}。".format(
                        output.shape
                    )
                )

            if output.shape[0] != len(batch):
                raise RuntimeError("模型输出批次大小异常。")

            if output.shape[2] != params["num_classes"]:
                raise RuntimeError(
                    "模型输出类别数量与 metadata 不一致。"
                )

            if not np.all(np.isfinite(output)):
                raise RuntimeError("ONNX 推理结果包含无效数值。")

            results.extend(output)

        return results, starts

    # ---------------------------------------------------------
    # Powerset 解码与窗口融合
    # ---------------------------------------------------------

    def _decode_and_merge(
        self,
        predictions,
        starts,
        audio_length,
        params,
        use_weighting=True,
    ):
        """
        将 7 类 powerset 输出解码为 3 个说话人的活动概率。

        使用 argmax + 多标签映射，再通过重叠窗口加权融合。
        """

        shift = params["receptive_field_shift"]

        total_frames = int(
            math.ceil(audio_length / shift)
        ) + 2

        classification = np.zeros(
            (total_frames, 3),
            dtype=np.float64,
        )

        counts = np.zeros(
            total_frames,
            dtype=np.float64,
        )

        mapping = self.POWERSet_MAPPING

        for prediction, sample_start in zip(
            predictions,
            starts,
        ):

            # [T, 7] -> [T]
            class_indices = np.argmax(
                prediction,
                axis=-1,
            )

            # [T] -> [T, 3]
            labels = mapping[class_indices]

            num_frames = labels.shape[0]

            start_frame = int(
                sample_start / shift + 0.5
            )

            end_frame = start_frame + num_frames

            if end_frame > total_frames:
                extra = end_frame - total_frames

                classification = np.pad(
                    classification,
                    ((0, extra), (0, 0)),
                )

                counts = np.pad(
                    counts,
                    (0, extra),
                )

                total_frames = end_frame

            if use_weighting:
                weights = np.hamming(num_frames)
            else:
                weights = np.ones(
                    num_frames,
                    dtype=np.float64,
                )

            classification[start_frame:end_frame] += (
                labels * weights[:, None]
            )

            counts[start_frame:end_frame] += weights

        classification /= np.maximum(
            counts[:, None],
            1e-12,
        )

        # 只保留实际音频对应的时间范围。
        valid_frames = int(
            math.ceil(audio_length / shift)
        )

        classification = classification[:valid_frames]

        return classification

    # ---------------------------------------------------------
    # 时间段提取
    # ---------------------------------------------------------

    def _extract_segments(
        self,
        probabilities,
        threshold,
        merge_gap,
        min_duration,
        show_overlap,
        params,
        audio_duration,
    ):
        """将逐帧活动结果转换为发言时间段。"""

        frame_shift = (
            params["receptive_field_shift"]
            / params["sample_rate"]
        )

        frame_offset = (
            params["receptive_field_size"]
            / params["sample_rate"]
            * 0.5
        )

        max_gap_frames = int(
            merge_gap / frame_shift
        )

        min_duration_frames = max(
            1,
            int(math.ceil(min_duration / frame_shift)),
        )

        all_segments = []

        for speaker_idx in range(3):

            active = (
                probabilities[:, speaker_idx] >= threshold
            )

            # 找到活动区间。
            indices = np.flatnonzero(active)

            if len(indices) == 0:
                continue

            groups = []

            group_start = int(indices[0])
            group_end = int(indices[0])

            for index in indices[1:]:

                index = int(index)

                if index - group_end - 1 <= max_gap_frames:
                    group_end = index
                else:
                    groups.append(
                        (group_start, group_end)
                    )

                    group_start = index
                    group_end = index

            groups.append(
                (group_start, group_end)
            )

            for start_frame, end_frame in groups:

                frame_count = end_frame - start_frame + 1

                if frame_count < min_duration_frames:
                    continue

                start_time = (
                    start_frame * frame_shift + frame_offset
                )

                end_time = (
                    end_frame * frame_shift + frame_offset
                )

                start_time = max(
                    0.0,
                    min(start_time, audio_duration),
                )

                end_time = max(
                    start_time,
                    min(end_time, audio_duration),
                )

                if end_time - start_time < min_duration:
                    continue

                confidence = float(
                    np.mean(
                        probabilities[
                            start_frame:end_frame + 1,
                            speaker_idx,
                        ]
                    )
                )

                all_segments.append({
                    "speaker": "Speaker {}".format(
                        speaker_idx + 1
                    ),
                    "speaker_id": speaker_idx + 1,
                    "start": start_time,
                    "end": end_time,
                    "duration": end_time - start_time,
                    "confidence": confidence,
                })

        # 按时间排序。
        all_segments.sort(
            key=lambda item: (
                item["start"],
                item["speaker_id"],
            )
        )

        # 标记多人重叠发言。
        for segment in all_segments:

            overlapping = []

            for other in all_segments:

                if other is segment:
                    continue

                overlap_start = max(
                    segment["start"],
                    other["start"],
                )

                overlap_end = min(
                    segment["end"],
                    other["end"],
                )

                if overlap_end > overlap_start:
                    overlapping.append(other["speaker"])

            segment["overlap"] = sorted(
                set(overlapping)
            )

        if not show_overlap:
            # 不改变原始说话人结果，仅移除重叠区间的标记信息。
            for segment in all_segments:
                segment["overlap"] = []

        return all_segments

    # ---------------------------------------------------------
    # 统计信息
    # ---------------------------------------------------------

    def _make_summary(
        self,
        segments,
        audio_duration,
        probabilities,
    ):
        """生成分析摘要。"""

        speaker_stats = {}

        for segment in segments:

            speaker = segment["speaker"]

            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    "duration": 0.0,
                    "count": 0,
                }

            speaker_stats[speaker]["duration"] += (
                segment["duration"]
            )

            speaker_stats[speaker]["count"] += 1

        overlap_count = sum(
            1 for item in segments if item["overlap"]
        )

        lines = [
            "Pyannote 3.0 说话人分析完成",
            "",
            "音频总时长：{:.2f} 秒".format(
                audio_duration
            ),
            "识别到的局部说话人：{} 人".format(
                len(speaker_stats)
            ),
            "发言片段总数：{}".format(
                len(segments)
            ),
            "检测到重叠发言的片段：{}".format(
                overlap_count
            ),
            "",
            "各说话人统计：",
        ]

        for speaker in sorted(speaker_stats):

            stats = speaker_stats[speaker]

            lines.append(
                "{}：{} 个片段，累计 {:.2f} 秒".format(
                    speaker,
                    stats["count"],
                    stats["duration"],
                )
            )

        if len(speaker_stats) == 0:
            lines.append("没有检测到符合当前阈值的发言。")

        lines.extend([
            "",
            "说明：",
            "1. Speaker 1/2/3 是每个 10 秒窗口内的局部说话人槽位。",
            "2. 当前模型只负责说话人活动切分，不负责声纹身份聚类。",
            "3. 不同窗口的相同编号不保证代表同一个真实人物。",
            "4. 如需跨窗口保持人物身份一致，需要额外的 3D-Speaker 声纹模型。",
        ])

        return "\n".join(lines)

    # ---------------------------------------------------------
    # 主推理接口
    # ---------------------------------------------------------

    def run(self, ctx, inputs):

        # 1. 检查音频。
        audio = self._prepare_audio(
            inputs.get("audio")
        )

        # 2. 读取模型参数。
        params = self._get_model_parameters(ctx)

        if params["sample_rate"] != self.SAMPLE_RATE:
            raise RuntimeError(
                "当前模型采样率不是 16000 Hz，无法使用当前预处理配置。"
            )

        if params["window_size"] != self.WINDOW_SIZE:
            raise RuntimeError(
                "当前模型窗口长度与预期不一致：{}".format(
                    params["window_size"]
                )
            )

        audio_duration = len(audio) / self.SAMPLE_RATE

        # 3. 读取用户参数。
        threshold = float(
            inputs.get("threshold", 0.5)
        )

        merge_gap = float(
            inputs.get("merge_gap", 0.25)
        )

        min_duration = float(
            inputs.get("min_duration", 0.20)
        )

        show_overlap = bool(
            inputs.get("show_overlap", True)
        )

        use_weighting = bool(
            inputs.get("window_weighting", True)
        )

        threshold = float(
            np.clip(threshold, 0.01, 0.99)
        )

        merge_gap = max(0.0, merge_gap)
        min_duration = max(0.05, min_duration)

        # 4. ONNX 推理。
        predictions, starts = self._run_onnx(
            ctx,
            audio,
            params,
        )

        if not predictions:
            raise RuntimeError("ONNX 模型没有返回有效推理结果。")

        # 5. Powerset 解码与窗口融合。
        probabilities = self._decode_and_merge(
            predictions=predictions,
            starts=starts,
            audio_length=len(audio),
            params=params,
            use_weighting=use_weighting,
        )

        # 6. 提取发言时间段。
        segments = self._extract_segments(
            probabilities=probabilities,
            threshold=threshold,
            merge_gap=merge_gap,
            min_duration=min_duration,
            show_overlap=show_overlap,
            params=params,
            audio_duration=audio_duration,
        )

        # 7. 转换为 UI 输出格式。
        subtitles = []
        rows = []

        for index, segment in enumerate(segments, start=1):

            speaker = segment["speaker"]

            start = segment["start"]
            end = segment["end"]

            overlap = segment["overlap"]

            label = speaker

            if overlap:
                label += "（同时发言：{}）".format(
                    ", ".join(overlap)
                )

            subtitles.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "text": label,
            })

            rows.append({
                "序号": index,
                "说话人": speaker,
                "开始时间": "{:.3f}".format(start),
                "结束时间": "{:.3f}".format(end),
                "持续时间": "{:.3f}".format(
                    segment["duration"]
                ),
                "置信度": "{:.1f}%".format(
                    segment["confidence"] * 100
                ),
                "重叠发言": (
                    ", ".join(overlap)
                    if overlap else "无"
                ),
            })

        # 8. 摘要。
        summary = self._make_summary(
            segments,
            audio_duration,
            probabilities,
        )

        # 缓存本次分析结果，供后续扩展使用。
        ctx.set_cache(
            "pyannote_seg_3_last_result",
            {
                "duration": audio_duration,
                "segments": segments,
                "threshold": threshold,
            },
        )

        return {
            "subtitles": subtitles,
            "segments": rows,
            "summary": summary,
        }
