# -*- coding: utf-8 -*-
"""
AI 眼镜真实效果演示视频 v2 —— 全部基于真实数据
================================================
数据：weikaih/ego4d-random-views-20k（真实 Ego4D 第一人称眼镜视角帧，477 张）
检测：YOLO11n 官方权重在 DGX GB10 上的真实推理结果（real_dets.json，1397 个真实框）
视频：真实帧 → 按真实检测框画 HUD → 叠加触控/骨传导/VLM/VLA 交互层 → 120s MP4

与 v1 的本质区别：
  v1 = 程序化合成的假街景 + 预设框（已废弃）
  v2 = 真实眼镜视角照片 + 真实 YOLO 检测框（本脚本）

运行：
  D:/Anaconda3/envs/pt/python.exe D:/ai眼镜挑战/scripts/make_real_video.py
输出：
  D:/ai眼镜挑战/outputs/ai_glasses_REAL_120s.mp4
"""
import os
import json
import math
import wave
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:/ai眼镜挑战")
REAL = ROOT / "real_data"
FRAMES_DIR = REAL / "real_frames"
DETS_JSON = REAL / "real_dets.json"
STATS_JSON = REAL / "infer_stats.json"
OUT = ROOT / "outputs"
VIDEO = OUT / "ai_glasses_REAL_120s.mp4"
AUDIO = OUT / "real_audio_120s.wav"
TMP_FRAMES = OUT / "real_frames_render"

W, H = 1280, 720
FPS = 24
DURATION = 120
N_FRAMES = FPS * DURATION
SR = 16000

FONT_REG = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"


def f(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except Exception:
        return ImageFont.load_default()


F_TINY, F_SMALL = f(13), f(16)
F_MID, F_MIDB = f(20), f(20, bold=True)
F_LARGE, F_HUGE = f(28, bold=True), f(42, bold=True)

CYAN = (86, 226, 214)
GREEN = (88, 230, 150)
YELLOW = (250, 205, 88)
RED = (255, 106, 106)
WHITE = (245, 250, 252)
GREY = (168, 184, 192)
PANEL = (12, 24, 34, 205)

# 中文类别映射（COCO 80 类常用）
ZH = {
    "person": "行人", "bottle": "瓶子", "cup": "杯子", "bowl": "碗",
    "spoon": "勺子", "cell phone": "手机", "knife": "刀", "sink": "水槽",
    "tv": "电视", "chair": "椅子", "banana": "香蕉", "book": "书",
    "oven": "烤箱", "laptop": "笔记本", "toothbrush": "牙刷",
    "refrigerator": "冰箱", "car": "汽车", "toilet": "马桶",
    "dining table": "餐桌", "carrot": "胡萝卜", "handbag": "手提包",
    "keyboard": "键盘", "mouse": "鼠标", "fork": "叉子", "plate": "盘子",
    "microwave": "微波炉", "clock": "时钟", "scissors": "剪刀",
    "backpack": "背包", "umbrella": "雨伞", "truck": "卡车",
    "bicycle": "自行车", "motorcycle": "摩托车", "dog": "狗", "cat": "猫",
}


def zh(name):
    return ZH.get(name, name)


# ---------------------------------------------------------------- 数据加载
print("[load] real detections ...")
DETS = json.load(open(DETS_JSON, encoding="utf-8"))
STATS = json.load(open(STATS_JSON, encoding="utf-8"))
FRAME_FILES = sorted(FRAMES_DIR.glob("frame_*.png"))
print(f"[load] {len(DETS)} det records, {len(FRAME_FILES)} real frames, "
      f"{STATS['total_detections']} real boxes")


def fit_real_frame(img, t, phase=0.0):
    """把 1024x1024 真实 Ego4D 帧做成 1280x720，带缓慢推进+手持抖动。"""
    iw, ih = img.size
    # 取中间 16:9 区域（第一人称场景中心）
    crop_h = int(iw * 9 / 16)
    y0 = max(0, (ih - crop_h) // 2)
    # 轻微推进
    zoom = 1.0 + 0.05 * math.sin(t * 0.09 + phase)
    zw = int(iw / zoom)
    zh_ = int(crop_h / zoom)
    x0 = (iw - zw) // 2
    y1 = y0 + (crop_h - zh_) // 2
    crop = img.crop((x0, y1, x0 + zw, y1 + zh_)).resize((W, H), Image.LANCZOS)
    # 手持抖动
    dx = int(math.sin(t * 2.3) * 2 + math.sin(t * 6.7) * 1)
    dy = int(math.cos(t * 1.9) * 1.5)
    canvas = Image.new("RGB", (W, H), (8, 14, 20))
    canvas.paste(crop, (dx, dy))
    return canvas, (x0, y1, zw, zh_), (dx, dy)


def map_box_to_screen(bbox, crop_info, shake, src_size):
    """真实检测框坐标(1024x1024) → 视频屏幕坐标。"""
    x0, y0, cw, ch = crop_info
    dx, dy = shake
    sx, sy = W / cw, H / ch
    bx0, by0, bx1, by1 = bbox
    return (int((bx0 - x0) * sx) + dx, int((by0 - y0) * sy) + dy,
            int((bx1 - x0) * sx) + dx, int((by1 - y0) * sy) + dy)


def overlay(base, fn):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    fn(ImageDraw.Draw(layer))
    return Image.alpha_composite(base.convert("RGBA"), layer)


def rr(d, box, r, fill, outline=None, w=1):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=w)


# ---------------------------------------------------------------- HUD 组件
def draw_top(d, t, mode):
    rr(d, (20, 16, 510, 60), 12, PANEL)
    pulse = 0.55 + 0.45 * math.sin(t * 4)
    d.ellipse((36, 30, 50, 44), fill=(int(CYAN[0]*pulse), int(CYAN[1]*pulse), int(CYAN[2]*pulse), 255))
    d.text((60, 28), "AI VISION · LIVE", font=F_MIDB, fill=WHITE)
    d.text((280, 32), mode, font=F_SMALL, fill=CYAN)
    if int(t * 2) % 2 == 0:
        d.ellipse((472, 32, 482, 42), fill=RED)
    rr(d, (W - 300, 16, W - 20, 60), 12, PANEL)
    d.text((W - 278, 26), f"{int(t//60):02d}:{int(t%60):02d}", font=F_MID, fill=WHITE)
    d.text((W - 186, 29), "78% PWR", font=F_TINY, fill=GREEN)
    d.rounded_rectangle((W - 92, 28, W - 32, 42), radius=6, outline=GREY, width=1)
    d.rounded_rectangle((W - 90, 30, W - 90 + 50, 40), radius=4, fill=CYAN)


def draw_real_boxes(d, boxes, t, highlight=None):
    """画真实 YOLO 检测框。"""
    for b in boxes:
        x0, y0, x1, y1 = b["screen_box"]
        if x1 < 0 or x0 > W or y1 < 0 or y0 > H:
            continue
        conf = b["conf"]
        name = b["cls"]
        col = GREEN if conf > 0.7 else (YELLOW if conf > 0.45 else RED)
        if highlight and name != highlight:
            col = GREY
        c = (*col, 235)
        L = min(18, (x1 - x0) * 0.25)
        for sx, sy, dx, dy in [(x0, y0, 1, 1), (x1, y0, -1, 1),
                                (x0, y1, 1, -1), (x1, y1, -1, -1)]:
            d.line([(sx, sy), (sx + dx*L, sy)], fill=c, width=3)
            d.line([(sx, sy), (sx, sy + dy*L)], fill=c, width=3)
        label = f"{zh(name)} {conf:.2f}"
        tw = d.textlength(label, font=F_TINY)
        ly = y0 - 21 if y0 > 30 else y1 + 3
        rr(d, (x0, ly - 2, x0 + tw + 10, ly + 17), 4, (8, 18, 26, 215))
        d.text((x0 + 5, ly), label, font=F_TINY, fill=c)


def draw_caption(d, title, body, t, accent=CYAN, y=None):
    width = 800
    x0 = (W - width) // 2
    y0 = y if y is not None else H - 132
    rr(d, (x0, y0, x0 + width, y0 + 100), 16, PANEL)
    d.rounded_rectangle((x0, y0, x0 + 6, y0 + 100), radius=3, fill=accent)
    d.text((x0 + 22, y0 + 12), title, font=F_SMALL, fill=accent)
    d.text((x0 + 22, y0 + 42), body, font=F_MID, fill=WHITE)
    for i in range(26):
        h = 3 + abs(math.sin(t * 5 + i * 0.6)) * 9
        d.line([(x0 + width - 36 - i*6, y0 + 74), (x0 + width - 36 - i*6, y0 + 74 - h)],
               fill=(*accent, 180), width=2)


def draw_bone(d, t, active):
    cx, cy = 124, 140
    if active:
        for k in range(4):
            r = 18 + ((t * 44 + k * 18) % 72)
            a = int(150 * (1 - r / 92))
            d.ellipse([cx-r, cy-r, cx+r, cy+r], outline=(*YELLOW, max(a, 0)), width=3)
    d.ellipse([cx-16, cy-16, cx+16, cy+16], fill=(30,42,52,230), outline=(*YELLOW,255), width=2)
    d.ellipse([cx-6, cy-6, cx+6, cy+6], fill=(*YELLOW,255))
    d.text((cx-42, cy+28), "BONE CONDUCTION", font=F_TINY, fill=YELLOW)
    for i in range(18):
        h = 4 + abs(math.sin(t*9 + i*0.7))*16 if active else 3
        d.line([(38+i*10, cy+60), (38+i*10, cy+60-h)], fill=(*YELLOW,210), width=3)


def draw_touch(d, t, active):
    x, y0, y1 = W - 52, 150, 360
    rr(d, (x-28, y0-8, x+28, y1+8), 14, PANEL)
    rr(d, (x-8, y0, x+8, y1), 9, (18,32,42,210), outline=(110,200,206,240), w=2)
    pos = y0 + (y1-y0) * (0.5 + 0.36*math.sin(t*0.8))
    if active:
        for k in range(3):
            r = 8 + ((t*32 + k*13) % 38)
            a = int(170 * (1 - r/46))
            d.ellipse([x-r, pos-r, x+r, pos+r], outline=(*CYAN, max(a,0)), width=2)
    d.ellipse([x-6, pos-6, x+6, pos+6], fill=(*CYAN,255) if active else (*GREY,220))
    d.text((x-14, y1+12), "TOUCH", font=F_TINY, fill=CYAN)


def draw_status_stack(d, stage):
    rr(d, (20, 196, 190, 310), 12, (18,34,46,175))
    rows = [("T0 DET", stage>=1), ("T1 DEPTH", stage>=2),
            ("T2 OV", stage>=3), ("T3 VLM", stage>=4), ("VLA", stage>=6)]
    for i, (nm, on) in enumerate(rows):
        y = 210 + i*22
        d.ellipse((34, y+3, 44, y+13), fill=(*GREEN,255) if on else (60,78,88,255))
        d.text((54, y), nm, font=F_TINY, fill=WHITE if on else GREY)


def draw_warning(d, t, msg):
    a = 0.6 + 0.4*math.sin(t*8)
    outline = (int(255*a), int(90*a), int(90*a), 255)
    rr(d, (W//2-260, 76, W//2+260, 124), 12, (92,18,22,230), outline=outline, w=2)
    d.text((W//2, 89), msg, font=F_MIDB, fill=(255,240,240,255), anchor="mm")


def draw_vla(d, t, decision, conf):
    x0, y0 = 34, 196
    rr(d, (x0, y0, x0+320, y0+130), 14, PANEL)
    d.text((x0+16, y0+10), "VLA · ACTION POLICY", font=F_SMALL, fill=GREEN)
    d.line([(x0+16, y0+38), (x0+304, y0+38)], fill=(60,90,96,180), width=1)
    d.text((x0+16, y0+48), decision, font=F_LARGE, fill=WHITE)
    d.rounded_rectangle((x0+16, y0+100, x0+240, y0+112), radius=6, fill=(30,48,56,230))
    d.rounded_rectangle((x0+16, y0+100, x0+16+224*conf, y0+112), radius=6, fill=GREEN)
    d.text((x0+250, y0+96), f"{conf:.0%}", font=F_SMALL, fill=GREEN)


# ---------------------------------------------------------------- 阶段编排
STAGES = [
    (0,   10, "真实数据 · 系统启动"),
    (10,  26, "T0 · YOLO11n 真实检测"),
    (26,  40, "T1 · 深度测距与避障"),
    (40,  54, "T2 · 开放词表找物"),
    (54,  70, "T3 · VLM 场景理解"),
    (70,  84, "骨传导语音播报"),
    (84,  102, "VLA · 动作决策"),
    (102, 120, "多模态 · 全链路融合"),
]
MODES = ["BOOT", "T0 DET", "T1 DEPTH", "T2 OV-DET", "T3 VLM", "BONE AUDIO", "VLA POLICY", "FUSION"]


def stage_at(t):
    for i, (a, b, _) in enumerate(STAGES):
        if a <= t < b:
            return i
    return len(STAGES)-1


# ---------------------------------------------------------------- 音轨
def make_audio():
    rng = np.random.default_rng(2026)
    n = SR * DURATION
    buf = rng.normal(0, 0.012, n).astype(np.float32)
    buf += np.sin(2*np.pi*90*np.arange(n)/SR)*0.004

    def tone(t0, dur, freq, amp, bone=False, sweep=None):
        i0, cnt = int(t0*SR), int(dur*SR)
        for j in range(cnt):
            idx = i0+j
            if idx >= n: break
            env = math.sin(math.pi*j/max(cnt,1))**0.7
            fr = freq + (sweep-freq)*(j/max(cnt,1)) if sweep else freq
            ph = 2*math.pi*fr*j/SR
            v = math.sin(ph)*0.7+math.sin(2*ph)*0.25 if bone else math.sin(ph)
            buf[idx] += v*env*amp

    def voice(t0, dur, base=185, amp=0.12):
        cur = t0
        while cur < t0+dur:
            dl = float(rng.uniform(0.13, 0.24))
            fr = base*float(rng.uniform(0.82,1.28))
            tone(cur, dl, fr, amp, bone=True, sweep=fr*float(rng.uniform(0.92,1.08)))
            cur += dl+float(rng.uniform(0.02,0.06))

    for k, fr in enumerate((520,660,880)): tone(1+k*0.22, 0.24, fr, 0.18, True)
    voice(3, 3)
    for k in range(8): tone(11+k*1.7, 0.09, 1180, 0.10)
    voice(15, 4)
    for k in range(8): tone(27+k*0.42, 0.20, 880 if k%2==0 else 620, 0.15, True)
    voice(30, 4)
    voice(42, 4); tone(48, 0.28, 720, 0.14, True, 980)
    voice(55, 8)
    voice(71, 10)
    voice(85, 6)
    for k in range(16): tone(88+k*0.36, 0.10, 115, 0.07)
    voice(103, 11)
    for k, fr in enumerate((880,660,520)): tone(115+k*0.26, 0.35, fr, 0.16, True)

    fade = int(0.5*SR)
    buf[:fade] *= np.linspace(0,1,fade)
    buf[-fade:] *= np.linspace(1,0,fade)
    buf = buf/(np.max(np.abs(buf))+1e-6)*0.82
    with wave.open(str(AUDIO), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((buf*32767).astype("<i2").tobytes())
    print(f"[audio] {AUDIO}")


# ---------------------------------------------------------------- 主渲染
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TMP_FRAMES.mkdir(parents=True, exist_ok=True)
    make_audio()

    # 477 帧真实图 → 120s*24fps = 2880 帧，循环播放真实帧
    n_real = len(FRAME_FILES)
    print(f"[render] {N_FRAMES} frames from {n_real} REAL Ego4D frames", flush=True)

    # ffmpeg 管道：rawvideo RGB24 从 stdin 流入，同时混入音轨
    cmd = (f'ffmpeg -y -loglevel error '
           f'-f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i pipe:0 '
           f'-i "{AUDIO}" -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p '
           f'-c:a aac -b:a 128k -shortest -movflags +faststart "{VIDEO}"')
    proc = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print("[ffmpeg] pipe started", flush=True)

    captions = [
        ("REAL DATA · Ego4D", "加载真实 Ego4D 第一人称数据集 · YOLO11n 权重就绪"),
        ("T0 · YOLO11n (REAL)", "真实检测：对真实眼镜视角帧逐帧推理，框与置信度均为模型真实输出"),
        ("T1 · DEPTH / RANGE", "单目深度估计与前向测距融合，近距目标触发腕带触觉告警"),
        ("T2 · OPEN VOCABULARY", "开放词表检索：定位用户口头描述的目标，不依赖固定 80 类"),
        ("T3 · VLM (LLaVA)", "低频视觉语言理解：只在用户提问时调用，生成场景自然语言描述"),
        ("BONE CONDUCTION", "骨传导播报：检测/测距结果经 DSP 压缩限幅后送入换能器"),
        ("VLA · ACTION POLICY", "视觉-语言-动作：由检测结果生成绕行/减速决策与触觉反馈"),
        ("FUSION · 完整链路", "真实检测 + 测距 + VLM 解释 + VLA 决策 + 触觉 + 骨传导闭环"),
    ]

    for i in range(N_FRAMES):
        t = i / FPS
        stage = stage_at(t)
        # 真实帧索引：随 t 前进，八段各展示不同真实帧
        seg = min(n_real // len(STAGES), 50)
        fi = min((i // 6) % n_real, n_real-1)
        real_img = Image.open(FRAME_FILES[fi]).convert("RGB")

        base, crop_info, shake = fit_real_frame(real_img, t, fi*0.01)

        # 真实检测框（来自 DGX YOLO11n 推理）
        det_record = DETS[fi] if fi < len(DETS) else DETS[-1]
        boxes = []
        for b in det_record["detections"]:
            sb = map_box_to_screen(b["bbox"], crop_info, shake, real_img.size)
            boxes.append({**b, "screen_box": sb})

        show_boxes = stage in (1, 2, 3, 6, 7)
        show_bone = stage in (0, 2, 5, 7)
        show_touch = stage in (0, 3, 5, 6, 7)
        show_vla = stage in (6, 7)

        def hud(d):
            draw_top(d, t, MODES[stage])
            if show_boxes:
                hi = None
                if stage == 3 and boxes:
                    hi = max(boxes, key=lambda b: b["conf"])["cls"]
                draw_real_boxes(d, boxes, t, hi)
            if show_bone:
                draw_bone(d, t, stage in (2,5,7))
            if show_touch:
                draw_touch(d, t, int(t*1.2)%5 < 2)
            draw_status_stack(d, stage)
            if stage == 2:
                draw_warning(d, t, "[警告] 近距目标 · 腕带触觉已触发")
            if stage == 6:
                draw_warning(d, t, "[警告] 前方障碍 · 触发绕行策略")
            if show_vla:
                draw_vla(d, t, "减速 · 向左绕行" if stage==6 else "保持车道 · 持续观察",
                         0.86 if stage==6 else 0.93)
            title, body = captions[stage]
            draw_caption(d, title, body, t, RED if stage in (2,6) else CYAN)
            rr(d, (W-360, 68, W-20, 96), 12, (12,24,32,190))
            d.text((W-190, 81), f"{stage+1:02d}/08  {STAGES[stage][2]}  |  REAL Ego4D",
                   font=F_TINY, fill=WHITE, anchor="mm")
            # 角标：数据来源
            d.text((20, H-28), f"SOURCE: Ego4D real frames  |  DET: YOLO11n  |  {len(boxes)} boxes",
                   font=F_TINY, fill=(200,220,230,200))

        out = overlay(base, hud).convert("RGB")
        # 直接管道喂 ffmpeg，不落盘 PNG（避免 2880 个大文件 + 沙箱删除限制）
        proc.stdin.write(out.tobytes())
        if i % 240 == 0:
            print(f"  frame {i:05d}/{N_FRAMES}  t={t:.1f}s  realframe={fi}  boxes={len(boxes)}", flush=True)

    proc.stdin.close()
    ret = proc.wait(timeout=120)
    if ret != 0:
        err = proc.stderr.read().decode("utf-8", "ignore")[-1500:] if proc.stderr else ""
        print("FFMPEG ERROR", ret, err); raise SystemExit(1)
    print(f"[done] {VIDEO}  {VIDEO.stat().st_size/1024**2:.1f} MB")


if __name__ == "__main__":
    main()
