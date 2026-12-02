# AI 智能辅助眼镜挑战 · v2 全栈多模态（Transformer 主干）

> 用**公开第一人称数据集 + 真实模型推理**跑通一条可复现的 AI 眼镜全链路：
> `RT-DETR(Transformer) → Qwen3-VL → whisper → RNNoise → 骨传导 DSP → 手环触觉`。
> v2 的六个模块**全部真实跑通**，视频里每个检测框、VLM 描述、ASR 结果、DSP 音频都来自真实模型/算法输出。

---

## 结论先行

| 问题 | 结论 |
|---|---|
| 有"开箱即用、全链路成熟"的开源 AI 眼镜仓库吗 | **没有**。语音段（小智 ESP32）、穿戴端（Omi/OpenGlass）、系统骨架分别成熟，没有全栈 |
| v2 用什么检测器 | **RT-DETR-L**（Detection Transformer：HGNetV2 + Transformer Encoder/Decoder），满足"Transformer 主干"要求 |
| 它和 YOLO11n 什么关系 | YOLO11n 是纯 CNN（v1 用）；v2 换成 Transformer 主干，COCO mAP 39.5→53.0，代价是 5.75ms→22.54ms |
| VLM / ASR / 降噪真跑了吗 | **真跑了**：Qwen3-VL 30B-A3B（5 帧）、whisper small（3 路对比）、pyrnnoise（真实降噪） |
| 骨传导算法有现成库吗 | **没有**。成熟的是降噪/ASR/TTS；骨传导输出靠自研 DSP（EQ+压缩+限幅）+ 佩戴实测 |
| 端到端 VLA 接了吗 | **没有**。视频里的动作策略是"检测→规则"融合，不是端到端 VLA 网络（见免责） |
| 本机（Legion 3050Ti 4GB）能跑吗 | **不能**。所有重活都在 DGX GB10；本机只做开发客户端与渲染 |

---

## 效果演示（v2 主演示）

| 文件 | 说明 |
|---|---|
| [`assets/ai_glasses_v2_FULLSTACK_60s.mp4`](assets/ai_glasses_v2_FULLSTACK_60s.mp4) | **v2 主演示**：60 秒，真实第一人称冲咖啡，六模块全栈，HUD 显示真实模型输出 |
| [`assets/ai_glasses_coffee_60s.mp4`](assets/ai_glasses_coffee_60s.mp4) | v1 演示：YOLO11n 检测 + 演示层字幕（对比用） |
| [`data/v2_audio/04_bone_dsp.wav`](data/v2_audio/04_bone_dsp.wav) | 真实骨传导 DSP 输出（EQ+压缩+限幅后） |

v2 视频里每个面板都是真实数据：

- **RT-DETR-L · Transformer Detector**：8183 个真实框，22.54ms/帧，HGNetV2+Transformer
- **Qwen3-VL 30B**：5 关键帧真实中文描述，如"双手在大理石台面上用勺子搅拌杯中的咖啡"
- **骨传导 DSP**：真实 EQ（220Hz+5dB / 1kHz+2dB / 3.8kHz-6dB）+ 压缩 + 限幅 + 提示音混音
- **whisper ASR**：真实识别结果（干净 TTS 完全正确；3dB 风噪下 1 字错）
- **Fusion → Haptic**：1074 条融合事件，265 骨传导提示 / 912 触觉事件

---

## v2 系统架构（真实执行）

```mermaid
flowchart TB
    V[第一人称冲咖啡视频\n1074帧] --> DET[RT-DETR-L\nTransformer Encoder+Decoder]
    DET -->|8183 真实框| FUSE[融合规则\n风险→提示/触觉]
    V -->|5 关键帧| VLM[Qwen3-VL 30B-A3B\nOllama 本地推理]
    VLM -->|中文场景描述| HUD[HUD 字幕]
    TTS[edge-tts 中文指令] --> NOISE[风噪 SNR=3dB]
    NOISE --> NR[pyrnnoise\nRMS 0.129→0.069]
    NR --> ASR[whisper small\n三路 ASR 对比]
    NR --> DSP[骨传导 DSP\nEQ+压缩+限幅]
    DSP --> AUDIO[真实提示音 wav]
    FUSE --> HAPTIC[手环触觉\n短振/双振/长振]
    FUSE --> HUD
```

职责边界：安全逻辑（检测/风险/告警）全本地；VLM 低频触发；ASR 与骨传导 DSP 在算力端处理。

---

## 快速开始

### 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# v2 额外依赖（GPU 机器）：ultralytics openai-whisper pyrnnoise，Ollama + qwen3-vl:30b-a3b
```

### 2. 下载真实数据

```bash
python scripts/download_data.py --what coffee      # 冲咖啡连续视频（约 9MB）
python scripts/download_data.py --what ego4d       # Ego4D 随机视角帧（约 480MB）
```

### 3. v2 全栈真实推理（GPU 机器，约 40 秒）

```bash
# RT-DETR Transformer 检测 + Qwen3-VL 描述 + 融合
python scripts/v2_dgx_pipeline.py --all

# 音频全栈：TTS -> 加噪 -> RNNoise -> whisper -> 骨传导 DSP
python scripts/v2_audio_dsp.py --tts-wav v2/tts_command.wav --asr \
       --whisper-model small --whisper-dir /path/to/whisper/models
```

### 4. 渲染 v2 演示视频（CPU，约 2.5 分钟）

```bash
python scripts/make_coffee_video_v2.py
# 输出 outputs/ai_glasses_v2_FULLSTACK_60s.mp4
```

### 5. v1 复现（YOLO11n 基线）

```bash
python scripts/dgx_infer_coffee.py --out data/coffee_dets.json --weight yolo11n.pt
python scripts/make_coffee_video.py
```

---

## 目录

```
.
├── README.md
├── requirements.txt
├── docs/
│   ├── 01-系统架构.md        # 分体架构、五层算法栈、延迟预算
│   ├── 02-算法说明.md        # YOLO11n 架构、CNN vs Transformer 边界
│   ├── 03-部署指南.md        # ONNX / TensorRT / RKNN / HEF / ESP32
│   ├── 04-芯片选型.md        # 2026 小算力芯片对比
│   ├── 05-实验记录.md        # v1 DGX 真实推理/训练（含负结论）
│   ├── 06-数据集.md          # Ego4D / 冲咖啡 / EgoObjects 获取
│   ├── 07-v2全栈多模态.md    # v2 六模块真实实现与 ASR 诚实结果
│   └── source/               # 原始需求文档
├── scripts/
│   ├── v2_dgx_pipeline.py        # v2: RT-DETR + Qwen3-VL + 融合
│   ├── v2_audio_dsp.py           # v2: TTS+降噪+ASR+骨传导DSP+触觉
│   ├── make_coffee_video_v2.py   # v2 渲染（主演示）
│   ├── download_data.py          # 一键下载真实数据
│   ├── dgx_infer_coffee.py       # v1: YOLO11n 逐帧推理
│   ├── dgx_infer_ego4d.py        # v1: Ego4D 帧推理
│   ├── dgx_train_ego4d.py        # v1: 自标注蒸馏训练
│   ├── make_coffee_video.py      # v1 渲染
│   └── make_real_video.py        # 早期 120s 版（对比用）
├── data/                     # 真实推理结果 JSON + v2 音频
├── assets/                   # v1/v2 演示视频与图表
├── report/                   # 完整技术报告
└── notebooks/                # 原始复现 notebook
```

---

## 实测数据（DGX GB10）

### v2（Transformer 全栈）

| 项 | 数值 |
|---|---|
| RT-DETR-L 检测 | 1074 帧 → **8183 框**，22.54ms/帧（44.4 FPS），p95 24.75ms |
| Qwen3-VL 30B | 5 关键帧真实中文描述，1.23–1.26s/帧 |
| pyrnnoise 降噪 | RMS 0.129 → 0.069（-47%） |
| whisper ASR | 干净 TTS 完全正确；3dB 风噪下"行人→行员"1 字错，降噪后仍错 |
| 骨传导 DSP | 三段 EQ + 5:1 压缩 + 0.9 峰值限幅 + 提示音混音 |
| 融合事件 | 1074 条（265 骨传导提示 / 912 触觉事件） |

### v1（YOLO11n 基线）

| 项 | 数值 |
|---|---|
| 推理吞吐 | 173.8 FPS（5.75ms，YOLO11n，640 输入） |
| 冲咖啡视频 | 1074 帧 → 3482 框 |
| Ego4D 子集 | 477 帧 → 1397 框，104.3 FPS |
| 自标注蒸馏 | 15 epochs，mAP50 0.9695 → 0.8941（**下降 7.5 点**） |

> 自标注下降是负结论不是粉饰：teacher 给自己的伪标签打分虚高，student 学带噪标签必然回落。

---

## 免责与边界

- **真实部分**：画面（公开数据集）、全部检测框、VLM 描述、whisper ASR、RNNoise 降噪、
  骨传导 DSP 音频 —— 全部来自真实模型/算法输出。
- **演示部分**：HUD 布局、触控涟漪、骨传导波纹动画是程序化渲染；手环触觉是事件映射，
  没有真实 BLE 硬件在环。
- **不是端到端 VLA**：动作策略是"检测→规则"融合，不是 RT-2/OpenVLA 级别网络输出。
- **音轨**：含真实 TTS + 真实 DSP 处理音频，但骨传导换能器的漏音/可懂度/压迫感必须实物实测。
- 数据集遵循各自许可（见 [数据集说明](docs/06-数据集.md)）。

## License

代码 MIT。数据集与原始文档版权归各自权利人。
