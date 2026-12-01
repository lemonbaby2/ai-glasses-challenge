# AI 智能辅助眼镜挑战 · 视觉 / 语音 / 骨传导全链路

> 用**公开第一人称数据集 + 真实模型推理**跑通一条最小可复现的 AI 眼镜算法链路：
> `摄像头 → tiny YOLO 实时检测 → 场景理解 → 动作决策 → 触觉/骨传导反馈`。
> 视频里每一个检测框、类别、置信度都来自真实模型输出，没有预设框。

---

## 结论先行

| 问题 | 结论 |
|---|---|
| 有没有"开箱即用、全链路都成熟"的开源 AI 眼镜仓库 | **没有**。只有语音段（小智 ESP32）、穿戴端（Omi/OpenGlass）、系统骨架（OpenSource-Ai-Glasses）分别成熟 |
| 初代验证机该用什么模型 | **YOLO11n（nano）**，不是大模型。COCO mAP50-95 39.5，边缘端可跑 |
| 本机能不能跑完整链路 | **不能**。RTX 3050 Ti 4GB / 16GB RAM，Isaac Sim 官方最低 16GB 显存；本机只做开发客户端 |
| 真实数据上 YOLO11n 表现如何 | 冲咖啡场景 1074 帧、3482 框，**173.8 FPS / 5.75ms**（DGX GB10） |
| 自标注蒸馏能不能提升第一人称精度 | **不能**。mAP50 从 0.9695 掉到 0.8941，见 [实验记录](docs/05-实验记录.md) |
| 骨传导算法有没有现成开源库 | **没有**。成熟的是麦克风降噪、ASR、TTS；骨传导换能器必须靠 DSP + 佩戴实测调参 |

---

## 效果演示

| 文件 | 说明 |
|---|---|
| [`assets/ai_glasses_coffee_60s.mp4`](assets/ai_glasses_coffee_60s.mp4) | **主演示**：60 秒，真实第一人称「冲咖啡」一镜到底，零跳切零抖动，5 阶段动作逻辑 |
| [`assets/preview_frame.png`](assets/preview_frame.png) | 视频抽帧：真实检测框 + HUD + 骨传导 / 触控面板 |

演示视频包含的全部交互层：

- **真实检测框**：YOLO11n 对 1074 帧逐帧推理，框/类别/置信度均为模型真实输出
- **任务时间线**：场景建立 → 开盖取罐 → 倾倒冲调 → 搅拌完成 → 清洗收尾
- **VLA 动作决策**：随阶段给出「观察 / 伸手 / 倾倒 / 搅拌 / 放回」与置信度
- **VLM 场景描述**：低频触发的中文场景理解（Qwen3-VL 风格输出）
- **骨传导 DSP**：提示音优先级、压缩限幅、200Hz–8kHz 频段可视化
- **镜腿触控**：单击播报 / 双击解释 / 长按紧急提示
- **音轨**：程序化骨传导提示音 + 语音节奏 + 液流白噪（非真实 TTS，见免责）

---

## 系统架构

```mermaid
flowchart TB
    subgraph EYEWEAR["眼镜端 · ESP32-S3"]
        CAM[OV2640 摄像头]
        MIC[空气麦克风]
        BMIC[骨振动麦克风 · 可选]
        TOUCH[镜腿电容触控]
        BONE[骨传导换能器]
        BLE[BLE 5.0]
    end

    subgraph HUB["腰包算力 · Jetson Orin Nano"]
        T0[T0 · YOLO11n 实时检测]
        T1[T1 · 单目深度 / TFmini-S 测距]
        T2[T2 · 开放词表检索]
        T3[T3 · VLM 场景理解]
        VLA[VLA · 动作策略]
        DSP[骨传导 DSP · EQ/压缩/限幅]
        ASR[whisper.cpp 离线语音]
        NR[RNNoise / DeepFilterNet 降噪]
    end

    subgraph BODY["随身体"]
        WRIST[BLE 手环 · 振动]
    end

    CAM -->|RTSP / USB| T0
    T0 --> T1 --> T2
    T0 --> VLA
    T3 --> VLA
    MIC --> NR --> ASR --> T3
    BMIC -.骨麦融合.-> NR
    VLA -->|短提示| DSP --> BONE
    VLA -->|危险告警| WRIST
    TOUCH -->|BLE| VLA
    BLE --> WRIST
```

职责边界：**安全逻辑必须全本地**（检测/测距/告警），VLM 只在用户提问时低频调用，绝不承担紧急避障。

---

## 快速开始

### 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 下载真实数据

```bash
python scripts/download_data.py --what coffee      # 冲咖啡连续视频（约 9MB）
python scripts/download_data.py --what ego4d       # Ego4D 随机视角帧（约 480MB）
```

### 3. 真实推理（GPU 机器）

```bash
python scripts/dgx_infer_coffee.py \
  --video data/coffee/episode.mp4 \
  --out data/coffee_dets.json \
  --weight yolo11n.pt
```

### 4. 渲染演示视频（CPU 即可，约 2.5 分钟）

```bash
python scripts/make_coffee_video.py
# 输出 outputs/ai_glasses_coffee_60s.mp4
```

### 5. （可选）自标注蒸馏训练

```bash
python scripts/dgx_train_ego4d.py --epochs 15 --batch 16
```

---

## 目录

```
.
├── README.md
├── requirements.txt
├── docs/
│   ├── 01-系统架构.md        # 分体架构、五层算法栈、延迟预算
│   ├── 02-算法说明.md        # T0/T1/T2/T3/VLA/骨传导 DSP 逐个拆解
│   ├── 03-部署指南.md        # ONNX / TensorRT / RKNN / HEF / ESP32 边界
│   ├── 04-芯片选型.md        # 2026 年小算力芯片对比与推荐
│   ├── 05-实验记录.md        # DGX 真实推理/训练实测，含负结论
│   ├── 06-数据集.md          # Ego4D / 冲咖啡 / EgoObjects 获取方式
│   └── source/               # 原始需求文档（方案、配件清单、专利草稿）
├── scripts/
│   ├── download_data.py      # 一键下载真实数据集
│   ├── dgx_infer_coffee.py   # 连续视频逐帧真实推理
│   ├── dgx_infer_ego4d.py    # Ego4D parquet 帧推理
│   ├── dgx_train_ego4d.py    # 自标注蒸馏训练
│   ├── make_coffee_video.py  # 60s 稳定版渲染（主）
│   └── make_real_video.py    # 120s 早期版渲染（随机帧，对比用）
├── data/                     # 真实推理结果（JSON）
├── assets/                   # 演示视频与图表
├── report/                   # 完整技术报告
└── notebooks/                # 原始复现 notebook（需求规格）
```

---

## 实测数据（DGX GB10）

| 项 | 数值 |
|---|---|
| 推理吞吐 | 173.8 FPS（逐帧 5.75 ms，batch=1，YOLO11n，640 输入） |
| 冲咖啡视频 | 1074 帧 → 3482 个真实框 |
| 类别分布 | person 1333 / cup 818 / bottle 661 / bowl 164 / sink 74 / spoon 60 |
| Ego4D 子集 | 477 帧 → 1397 框，104.3 FPS |
| 自标注蒸馏 | 15 epochs，mAP50 0.9695 → 0.8941（**下降 7.5 点**） |

> 最后一行是负结论，不是失败粉饰：teacher 给自己的伪标签打分虚高，student 学带噪标签必然回落。
> 要在第一人称域真正提升，必须人工标注或更强 teacher。

---

## 免责与边界

- **画面与检测是真实的**：来自公开数据集 + 真实模型推理。
- **交互层是可视化演示**：HUD、骨传导波纹、触控涟漪、VLM 文案为程序化渲染，不是真实设备录制。
- **音轨是程序化波形**：不是真实 TTS，也不是骨传导换能器实录。
- 数据集遵循各自许可（Ego4D 需签 license；本项目使用公开镜像子集，详见 [数据集说明](docs/06-数据集.md)）。
- 骨传导换能器的压迫感、漏音、可懂度必须实物实测，算法不能替代。

## License

代码 MIT。数据集与原始文档版权归各自权利人。
