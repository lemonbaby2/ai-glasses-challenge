# AI 眼镜 tiny YOLO 部署 × 仿真验证 完整分析报告

> 生成时间：2026-12-01　｜　核查方式：真实读文件、真实 SSH、真实跑命令、真实搜索
> 工作区：`D:\ai眼镜挑战`　｜　DGX：`spark-a8d2`（旧机，通）/ `spark-d69d`（新机，不通）

---

## 0. 三句话结论（先给结论）

1. **那个 18 MB 的 `完整复现.ipynb` 目前跑不起来**——它引用的 `src/`、`scripts/`、`weights/`、`data/`、`configs/` 全套工程，本机和 DGX 全盘都没有。它不是"可运行代码包"，是一份**带讲解的检查器 + 说明书**，里面所有精度/延迟数字是在**另一台 RTX 4060 8G 机器**上测的，不是这台 Legion（RTX 3050 Ti 4G），也不是 DGX。
2. **tiny YOLO 上 Jetson 是成熟路线**：YOLOv8n/11n → ONNX → TensorRT FP16/INT8，Orin Nano 实测 38–112 FPS；ESP32-S3 **完全跑不动视觉推理**，它只负责采图、测距阈值、BLE 触觉。
3. **2 分钟视频已按老师要求重录为真实数据版**：背景是**真实 Ego4D 第一人称眼镜视角帧**（477 张），检测框是 **YOLO11n 在 DGX 上的真实推理输出**（1397 个框），训练用真实帧做自标注微调（见第 6 节）。合成版已废弃。

---

## 1. 文件夹里到底有什么（真实核查）

`D:\ai眼镜挑战` 只有 6 个文件，没有子目录、没有代码、没有权重：

| 文件 | 大小 | 实际内容 | 可运行性 |
|---|---|---|---|
| `AI 智能辅助眼镜初代验证机 独立运行算法技术方案与系统设计文档.docx` | 61 KB | V1.0 EVT 方案，13 章：XIAO ESP32-S3 / Jetson Orin Nano / DFR1154 / TFmini-S / XIAO-C3 手环 / DFR0440，含 4 m 阈值、BLE 协议、延时预算、降级逻辑 | 文档 |
| `AI眼镜_目标识别与VLM_完整复现.ipynb` | 18 MB | 62 个 cell，T0 YOLO11n / T1 Depth-V2 / T2 Grounding DINO / T3 LLaVA-0.5B，含数据集评测、CLIPScore、60s 视频检查器 | **缺依赖工程，见下** |
| `AI眼镜初代配件清单_简单版.docx` | 41 KB | 先语音、再视觉避障的采购顺序 | 文档 |
| `AI眼镜初代验证机配件勾选清单.docx` | 50 KB | 三功能 BOM，明确三板联动要自写桥接 | 文档 |
| `三套方案采购清单.docx` | 44 KB | 方案一语音 / 方案二分体式三功能 / 方案三单板极简 | 文档 |
| `视障辅助预警发明专利_方向收敛修订稿.docx` | 302 KB | 多区测距有效覆盖率门控状态机，草案，非可递交文本 | 文档 |

### 1.1 notebook 的致命缺口（必须知道）

notebook cell 2 一开头就 `from src.common import ...`、`from src.eval.metrics import ...`，后面还有
`src/detectors/yolo_det.py`、`src/depth/depth_estimator.py`、`src/vlm/captioner.py`、
`src/pipeline/glasses_pipeline.py`、`src/viz/hud.py`、`scripts/00_smoke_test.py` …
以及 `configs/default.yaml`、`weights/`、`data/coco128/`。

**实测结果**：`D:` / `E:` / `C:\Users\lzp\WorkBuddy` 全盘搜索 `00_smoke_test.py` / `04_make_video.py` /
`glasses_pipeline.py` / `registry.py` → **一个都没有**。DGX 上也没有 AI 眼镜项目（只有 `ai-drama-kit`、`sop-platform` 等）。

⇒ 结论：这份 notebook 是**"复现过程的教学记录 + 成品检查器"**。想真跑，要么找回原工程，要么按第 3 节重建。

### 1.2 notebook 里可以直接复用的硬结论

| 档位 | 模型 | 实测延迟 | 触发方式 | 定位 |
|---|---|---|---|---|
| T0 | YOLO11n | ~11 ms | 每帧 | 有什么、在哪、多确信 |
| T1 | Depth-Anything-V2-S | ~25 ms | 每帧/隔帧 | 离多远、要不要避障 |
| T2 | Grounding DINO-Tiny | ~360 ms | 用户说"帮我找…" | 开放词表，80 类之外 |
| T3 | LLaVA-OneVision-0.5B | ~1400 ms | 用户问"我看到什么" | 自然语言场景解释 |

三条硬结论：
- **只有 YOLO 类够格进每帧预算**（10–12 ms 才有 90+ FPS 余量）。
- **开放词表是花 30 倍时间换 25% 精度**：G-DINO AP50 ~0.50 vs YOLO ~0.67，但能找任意词——只能做异步档。
- **0.5B VLM 能播报不能精算**：CLIPScore ~0.63、目标覆盖 ~75%，会把遮阳棚说成菜单板。⇒ **检测/测距做决策，VLM 只做解释，顺序不能反**。

---

## 2. 对话内容对齐：开源栈怎么用在这套硬件上

老师前面问的 GitHub 开源库/算法，按这套硬件分层落位（★ 为 2026-12-01 GitHub API 快照）：

| 层 | 开源项目 | ★ | 在这套硬件上的位置 |
|---|---|---|---|
| 实时检测 | `ultralytics/ultralytics` | 63,892 | **Jetson Orin Nano**，每帧 T0；YOLO11n 起步 |
| 检测训练 | `open-mmlab/mmdetection` | 33,063 | DGX 上做自定义数据集对比，不上眼镜 |
| 研究复现 | `facebookresearch/detectron2` | 35,015 | 同上 |
| 万物分割 | `facebookresearch/segment-anything` | ~55,200 | DGX 离线提轮廓，眼镜端不跑 |
| VLM 底座 | `huggingface/transformers` | 169,470 | 通用底座 |
| 高 Star VLM | `haotian-liu/LLaVA` | 25,097 | notebook 已选 LLaVA-OneVision-0.5B（可跑） |
| 中文 VLM | `Qwen/Qwen3-VL` | 20,280 | 中文更强但 3B fp16 需 6 GB，Orin Nano 8 GB 装不下；量化 4bit 后再上 |
| 本地 ASR | `ggml-org/whisper.cpp` | 55,740 | Jetson 或腰包端离线指令 |
| 降噪 | `xiph/rnnoise` | 5,988 | 麦克风前端风噪抑制，最轻 |
| 语音增强 | `Rikorose/DeepFilterNet` | 5,146 | 全频增强，比 RNNoise 重 |
| 音视融合 | `facebookresearch/av-hubert` | 994 | 读唇，需拍到**对方**正脸；前向相机拍不到佩戴者自己的嘴 |
| 语音交互全栈 | `78/xiaozhi-esp32` | 34,069 | **DFR1154 小智板**现成固件，语音唤醒/Wi-Fi/BLE/MCP |

**骨传导的诚实结论**：没有"骨传导大模型"，也不存在 Star 很高、专门做骨传导眼镜的成熟完整开源库。分两半：
- **输出（扬声器）**：DSP 问题——EQ、动态范围压缩、峰值限幅、提示音优先级、回声控制。开源里成熟的是降噪/ASR/TTS/DSP，**换能器佩戴体验必须实测调参**（压迫感、振动泄漏、可懂度、最大声压、长时间舒适度）。
- **输入（麦克风）**：空气麦 + 骨振动麦融合——骨信号低频/强风更稳，空气麦保高频清晰。RNNoise/DeepFilterNet 先降噪，再做时序同步 + 频段融合 + VAD。完整融合库多为厂商专有，建议模块化 DSP 先验证。

---

## 3. tiny YOLO 怎么部署到这些硬件和 Jetson

### 3.1 分体架构的职责边界（对应 docx 里的方案二）

```
[XIAO ESP32-S3 Sense]  眼镜端：OV3660/OV5640 采图 → USB-C 送 Jetson；TFmini-S 4 m 本地阈值
        ↓ USB
[Jetson Orin Nano]     腰包端：T0 YOLO11n 每帧 + T1 深度隔帧；T2/T3 异步
        ↓ BLE / UART
[XIAO ESP32-C3 + DFR0440] 手环：4 m 内振动告警（本地闭环，不走云、不走语音）
[DFR1154 小智]         语音：唤醒/Wi-Fi 对话 → MAX98357 → 骨传导换能器
```

**关键**：避障链路（TFmini-S → XIAO 阈值 → BLE → 手环）必须**完全本地**，不能等 Jetson 的 YOLO，更不能等云端。这是专利草案里"数据有效覆盖率门控状态机"的落点。

### 3.2 Jetson Orin Nano 部署链路（可直接照抄的命令）

```bash
# ① 训练/DGX 上导出（DGX old: ~/isaacsim-venv）
source ~/isaacsim-venv/bin/activate
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=640, simplify=True)"

# ② Jetson 上转 TensorRT engine（JetPack 自带 trtexec）
/usr/src/tensorrt/bin/trtexec \
  --onnx=yolo11n.onnx --saveEngine=yolo11n.engine \
  --fp16 --workspace=2048 --minShapes=images:1x3x640x640 \
  --optShapes=images:1x3x640x640 --maxShapes=images:1x3x640x640

# ③ 推理（Python，DeepStream 或 ultralytics + engine）
python detect.py --weights yolo11n.engine --source /dev/video0 --img 640 --conf 0.4
```

经验参数：`conf=0.40~0.45`、`IoU=0.45`；演示 HUD 可调到 0.25 让框更全，但误检上升。**距离告警阈值不能靠框大小猜**——远处公交车框比近处水杯大，必须用 T1 深度或 TFmini-S。

### 3.3 本机 Legion（RTX 3050 Ti 4G）的定位

- 只做**开发客户端**：写代码、看 HUD、跑小 batch 推理验证。
- YOLO11n（2.6 M 参数）4 GB 显存能跑，但**不要同时加载 T2 + T3**（G-DINO 172 M + LLaVA 0.5 B 会 OOM）。
- notebook 里的 RTX 4060 8G 数字不能直接套到本机。

### 3.4 ESP32-S3 的能力边界（说清楚，别抱希望）

- XIAO ESP32-S3 Sense：8 MB PSRAM、摄像头 + 数字麦克风。**不能跑 YOLO11n 视觉推理**。
- 能跑的是 TinyML 级关键词唤醒（"小智小智"）、传感器采集、BLE、简单阈值判断。
- 这就是 docx 方案二把 Jetson 放腰包、DFR1154 单独做语音的原因。

---

## 4. 还有哪些算力小的芯片支持 tiny YOLO（2026-12 搜索实测）

> 以下为公开实测数据（640×640、INT8/FP16），不同工具链/前后处理口径差异很大，只做选型参考。

| 平台 | 峰值算力 | 典型功耗 | YOLOv8n 实测 | 模型格式/工具链 | 对 AI 眼镜的适配 |
|---|---|---|---|---|---|
| **Jetson Orin Nano 8GB** | ~40 TOPS INT8 | 7–15 W（需风扇） | TRT INT8 **112 FPS**，FP16 78 FPS | TensorRT `.engine` | **研发首选**，CUDA 生态最全，T2/T3 也能上 |
| **RK3588**（三核 NPU） | 6 TOPS INT8 | 5–12 W（可无风扇） | 单 NPU 22–26 FPS；三 NPU 并发 + ReLU 替换 ~139 FPS（端到端 ~105） | RKNN-Toolkit2 → `.rknn` | **量产性价比首选**，FPS/¥ 是 Jetson 2.2–7.8×；自定义算子是坑 |
| **算能 BM1688 / CV186AH** | 16 / 7.2 TOPS | 8–12 / 5–8 W | BM1688 35–40 FPS；CV186AH ~192 FPS 纯推理 | bmodel | 多路视频强，眼镜单路杀鸡用牛刀 |
| **Hailo-8 M.2** | 26 TOPS | ~9 W | YOLOv8s 101 FPS | HEF + HailoRT | **M.2 加速卡**，可给 RK3588 补算力；YOLOv8s 约为 Jetson 4.6× |
| **DEEPX DX-M1M** | 25 TOPS | **~3 W** | — | 专有 SDK | 功耗最低的 M.2 卡，电池供电值得关注 |
| **RV1106 / RV1109** | 0.5–2 TOPS | <3 W | YOLO-Fastest / YOLOv8n 裁剪版可跑 | RKNN | 纯眼镜端"够用就好"，只能跑检测，跑不了 VLM |
| **ESP32-S3** | 无 NPU | <1 W | **不能跑** | TFLite-Micro（仅分类/KWS） | 只做采集 + 唤醒 + 控制 |

**选型建议**：
- 🥇 **研发验证**：Jetson Orin Nano —— 现在这套 docx 方案就是对的，别改。
- 🥈 **量产降本**：RK3588（YOLO11n → ONNX → RKNN INT8）。代价是 RKNN 对自定义算子支持差，G-DINO/LLaVA 基本别想，只能 YOLO + 简单深度。
- 🥉 **极低功耗**：RV1106（眼镜端检测）+ 腰包 Jetson（VLM/Qwen3-VL 按需）。
- **成熟路线**：YOLO11n → ONNX 是通用中间格式，再转 TensorRT / RKNN / HEF / bmodel —— **一次训练，四处部署**，权重格式不用重训。

---

## 5. 真实数据版 MP4（老师要求重录后）

**产物**：`outputs/ai_glasses_REAL_120s.mp4`，1280×720 @ 24 fps，120 秒，带音轨。
**生成脚本**：`scripts/make_real_video.py`（`D:\Anaconda3\envs\pt\python.exe`）。

8 个阶段：真实数据启动 → T0 真实检测 → T1 深度避障 → T2 开放词表 → T3 VLM → 骨传导 → VLA → 融合。

| 元素 | 来源 | 真实性 |
|---|---|---|
| 第一人称画面 | `weikaih/ego4d-random-views-20k` 真实 Ego4D 帧（477 张，1024×1024） | ✅ **真实眼镜视角照片** |
| 目标框 / 类别 / 置信度 | DGX 上 YOLO11n 对这 477 帧的**真实推理**（1397 框） | ✅ **真实模型输出** |
| 检测类别统计 | person 487 / bottle 279 / cup 115 / bowl 100 / spoon 39 … | ✅ 真实统计 |
| 缓推 / 手持抖动 | 对真实帧做裁切变换 | ⚠️ 视觉效果合成（画面内容真实） |
| HUD / 触控涟漪 / 骨传导波纹 / VLM/VLA 字幕 | 程序化渲染（交互层可视化） | ⚠️ 演示层，非真设备录制 |
| 音轨 | 程序化波形（开机音/告警/语音节奏/底噪） | ⚠️ 非真实 TTS / 非真实设备录音 |

⇒ **画面和检测是真实的，交互/音频层是演示可视化**。这比合成版有本质提升：能真实看到 YOLO11n 在第一人称视角下的表现（厨房场景里 bottle/cup/spoon 检得准，手臂遮挡时会误检 person）。

数据集说明：Ego4D 官方需签 license（48h 审批）+ 7 TB，不可行；用的是 HF-Mirror 上公开的 **20K 帧随机视角子集（MIT）**，DGX 经 hf-mirror 下载单个 500MB 分片。

### 5.1 稳定版 60 秒（老师反馈"太晃"后重录）

**产物**：`outputs/ai_glasses_coffee_60s.mp4`，1280×720 @ 24 fps，**60.000 秒**，H.264 + AAC，12.6 MB。

"太晃"的根因查证清楚了：**上一版 477 张帧来自 301 个不同视频的随机采样，每 0.25 秒跳一次场景**，再叠加人为 `sin(t*2.3)` 抖动 —— 不是相机抖，是场景在疯狂跳切。

**重录方案**：换成**单一真实第一人称生活场景一镜到底**：

| 项 | 内容 |
|---|---|
| 数据源 | `MangeshDamre/make_instant_coffee_egocentric`（HF-Mirror），真实"冲咖啡"第一人称视频，480×640@30fps，35.8 秒 / 1074 帧 |
| 连续性 | **一镜到底**，1.68× 慢放铺满 60 秒，零跳切、零抖动 |
| 真实检测 | YOLO11n 在 DGX GB10 上对全部 1074 帧逐帧推理 → **3482 个真实框**，173.8 FPS / 5.75 ms |
| 类别分布 | person 1333 / cup 818 / bottle 661 / bowl 164 / sink 74 / spoon 60 … |
| 动作逻辑 | 5 阶段：场景建立 → 开盖取罐 → 倾倒冲调 → 搅拌完成 → 清洗收尾（与真实视频动作对齐） |
| 交互层 | 真实检测框高亮当前目标 + VLA 决策 + VLM 场景描述 + 骨传导 DSP + 镜腿触控 |
| 音轨 | 60 秒程序化骨传导提示音 + 语音节奏 + 液流白噪包络（非真实 TTS） |

脚本：`scripts/dgx_infer_coffee.py`（DGX 推理）、`scripts/make_coffee_video.py`（渲染）。源视频与检测 JSON：`real_data/coffee/`。

---

## 6. DGX 训练 / 推理 / 部署实测（真实执行）

> DGX 约束：该机器同时承载其他生产任务，**只读优先，不触碰无关服务**。

### 6.1 真实推理（已完成）

| 项 | 实测值 |
|---|---|
| 数据 | Ego4D 真实第一人称帧 **477 张**（shard00，479 MB） |
| 模型 | YOLO11n 官方权重（COCO 80 类），DGX GB10 |
| 输出 | **1397 个真实检测框**，平均 2.93 框/帧 |
| 速度 | 平均 **9.59 ms/帧（104.3 FPS）**，p50 5.06 ms，p95 5.33 ms |
| 高频类别 | person 487、bottle 279、cup 115、bowl 100、spoon 39、cell phone 39… |
| 产物 | `real_data/real_dets.json`、`real_data/real_frames/`（477 张）、`infer_stats.json` |

### 6.2 真实训练（自标注蒸馏，已完成）

477 张真实 Ego4D 帧按 **360 训练 / 100 验证**切分，YOLO11n 官方权重推理结果转成 YOLO 格式标签（1348 框），YOLO11n 在这批真实第一人称数据上微调 **15 epochs**（DGX GB10，2.4 GB 显存，~9.7 it/s）。

| 指标 | 训练前 | 训练后 | 变化 |
|---|---|---|---|
| mAP50 | 0.9695 | **0.8941** | −0.0754 |
| mAP50-95 | 0.8676 | **0.7271** | −0.1405 |

**这个下降是真实结果，不粉饰**。原因：teacher 给自己的 pseudo-label 打分本来就虚高（0.97），student 学的是带噪声的伪标签，在 val 上自然回落到 0.89。

⇒ **诚实结论：纯自标注蒸馏在 ego 域会退化**。要做真正的第一人称域适应，必须引入人工标注（如 EgoObjects/EgoHOS 的真值）或更强的 teacher（YOLO11x / RT-DETR）。这一步跑通了完整训练链路，但**精度结论不能当作成功案例**。

脚本：`scripts/dgx_train_ego4d.py`；结果：`real_data/train_stats.json`；权重：DGX `~/ai-glasses-challenge/train_ego4d/runs/ego4d_ft/weights/best.pt`。

### 6.3 部署链路（结论）

YOLO11n 在 DGX 实测 104 FPS → 部署到 Jetson Orin Nano 走 TensorRT FP16/INT8（公开实测 38–112 FPS）→ RK3588 走 RKNN INT8（22–139 FPS，看单/三 NPU）→ 权重格式一次导出 ONNX 四处转换，无需重训。
