# AI ONNX Studio

<p align="center">
  <img src="assets/app_icon.png" alt="AI ONNX Studio" width="96" />
</p>

**AI ONNX Studio** 是一款基于 **Dear ImGui (`imgui-bundle` + `imgui-kit`)** 与 **ONNX Runtime** 打造的通用本地 AI 模型桌面工作台，帮助你快速搜索、下载、加载、测试并交互式体验各类视觉、语音识别、说话人分离与语音合成/声音克隆 ONNX 模型。

---

## 核心特性

### 1. 模型探索与一键下载
* **Hugging Face 在线搜索 & 精选模型库**：支持官方源与 `hf-mirror.com` 镜像切换、断点续传下载以及 `.tar.bz2`/`.zip` 自动解压注册。
* **本地模型库与自动发现**：导入任意 `.onnx` 文件，自动解析输入/输出张量规格、元数据与伴随文件（带磁盘缓存，秒级加载）。

### 2. 多后端推理与自动 GPU 加速
* 支持 **CUDA (RTX GPU)**、**DirectML** 与 **CPU** 自动择优，启动自动预加载便携版 CUDA/cuDNN 运行库。
* 全程异步后台推理 + 实时进度条 + 一键取消 + 线程优先级控制，大参数量模型运算时界面依然流畅响应。
* 内置 **性能测速 (Benchmark)** 页面，支持对比不同 Execution Provider 的平均延迟、P95 与 FPS。

### 3. 键鼠友好的声明式 AI UI SDK (`ui_sdk/`)
* **零鼠标负担微调**：所有滑块组件（`SteppedSlider`）均支持直接键入数值、`[-]`/`[+]` 步进按钮以及方向键微调；全部输入控件采用紧凑单行布局并附带悬停 Tooltip 说明。
* **丰富的输入/输出可视化组件**：
  * **图像 / 视频**：支持缩放/平移/大图弹窗精调的 `InteractiveImageCanvas`、画框 (`ImageBoxInput`)、标点 (`ImagePointInput`)、画笔遮罩 (`ImageMaskPaintInput`)、视频选帧与片段裁切 (`VideoFrameInput`)、卷帘/并排对比 (`ImageOutput`)、检测框 (`DetectionOverlay`)、分割遮罩 (`MaskOverlay`)。
  * **音频 / 会议 / 配音**：可 32x 缩放与拖拽选区的交互式波形输入/输出 (`AudioInput` / `AudioOutput`)，支持麦克风录音、选区试听、WAV/MP3 导出，以及带自动换行与点击单句回放的多人对话纪要 (`TranscriptOutput`)。
  * **数据与参数**：支持一键复制/导出 CSV 的表格 (`TableOutput`)、Top-K 柱状图 (`TopKBarOutput`)、JSON 面板 (`JsonOutput`)，以及**通用预设保存/读取**与**一键复制参数快照**。

### 4. AI 辅助定制专属 UI (`ai_codegen/`)
* 任意新下载的 `.onnx` 模型都会先自动生成通用测试界面 (`auto_ui.py`)。
* 点击 **「AI 定制 UI」** 可一键复制包含模型张量规格、SDK 完整文档与自定义需求的结构化提示词，将 ChatGPT / DeepSeek / Claude 等模型返回的代码粘贴回来后，程序会自动 AST 校验、保存到 `model_uis/<model_key>.py` 并**热重载**生效。

---

## 内置精选模型与专属界面

| 类别 | 模型 / 管线 | 能力简介 |
| :--- | :--- | :--- |
| **语音合成 & 声音克隆 (TTS)** | **F5-TTS (ONNX)** | 高自然度中/英零样本声音克隆，CUDA GPU 加速，支持自动识别参考文本 |
| | **Chatterbox Multilingual (ONNX)** | 23 语种（含中/英/日）声音克隆 + 情感表现力滑块 |
| | **IndexTTS-2.5 (ONNX)** | B站工业级声音克隆，支持音色与情感解耦 |
| | **ZipVoice Distill (ONNX)** | 轻量极速中/英零样本声音克隆（sherpa-onnx 原生） |
| | **Kokoro-82M Multi-Lang v1.1** | 103 种预设音色离线中/英朗读 |
| **多人会议 & 语音识别 (ASR)** | **多人会议说话人分离 + 中/日语识别管线** | Pyannote 3.0 切分 + TitaNet/CAM++ 声纹聚类（含抗杂音离群保护）+ Whisper/SenseVoice/Paraformer |
| | **Whisper-Turbo / Small · SenseVoice-Small · Paraformer** | 离线多语种高精度语音转文字 |
| **画质修复 & 图像处理** | **Swin2SR (4x / 2x) · Real-ESRGAN 4x · GFPGAN v1.4** | 超分辨率放大与人脸细节修复，支持自定义分块大小与卷帘对比 |
| | **LaMa Inpainting** | 画笔涂抹去杂物 / 图像修复 |
| **目标检测 / 跟踪 / 抠图** | **YuNet · ViTTrack · DETR-ResNet50 · RMBG-1.4 · MobileNetV4** | 人脸检测关键点、视频单目标跟踪、通用检测、智能抠图与分类 |

---

## 快速开始

### 1. 环境准备
推荐使用 Python 3.11+（本项目在 Windows + Python 3.14 + RTX 4060 下验证通过）：

```bash
pip install -r requirements.txt
```

如需 **RTX GPU (CUDA)** 加速，安装 `onnxruntime-gpu` 及对应 CUDA/cuDNN 运行库（如 CUDA 13 + cuDNN 9）：

```bash
pip install onnxruntime-gpu nvidia-cublas nvidia-cuda-runtime nvidia-cufft nvidia-cudnn-cu13
```

> 注：音频/视频解码与 MP3 导出需要系统 PATH 中已安装 `ffmpeg`；桌面外壳依赖 `imgui-kit`。

### 2. 启动程序

```bash
python main.py
```

---

## 项目结构

```text
ai_onnx_gui/
├── main.py              # 程序入口
├── config.toml          # 路径、镜像、推理设备与主题配置
├── core/                # 模型注册表、HF Hub 下载器、ONNX 解析、多后端运行时与预设管理
├── ui_sdk/              # 声明式 AI 输入/输出组件库与自动 UI 生成器
├── ai_codegen/          # AI 定制 UI 提示词构建、代码提取与热重载器
├── ui/                  # 桌面主窗口、游乐场、模型探索、本地库与测速页
├── model_uis/           # 各模型专属 UI 脚本（每个模型独立单文件，Git 友好）
└── assets/              # 应用图标资源
```

## License

MIT License
