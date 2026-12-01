# -*- coding: utf-8 -*-
"""
AI 眼镜第一人称仿真演示视频生成器
================================
1280x720 @ 24fps, 120 秒。全部程序化合成，无外部素材依赖。

包含 8 个阶段：
  0 开机自检 / 唤醒        1 T0 目标检测        2 T1 深度测距避障
  3 T2 开放词表找物        4 T3 VLM 场景理解     5 骨传导语音播报
  6 VLA 动作决策           7 多模态融合 / 收尾

视觉：第一人称街景(2.5D视差+手持抖动) + AR HUD + 检测框/距离/字幕/告警
交互：镜腿触控条 + 涟漪动画
声学：骨传导同心波纹 + 波形条 + 120s WAV 音轨(提示音/告警/语音节奏/环境底噪)
VLM / VLA：字幕卡 + 决策路径箭头

运行：
  D:/Anaconda3/envs/pt/python.exe D:/ai眼镜挑战/scripts/make_glasses_video.py
输出：
  D:/ai眼镜挑战/outputs/ai_glasses_demo_120s.mp4
"""

import os
import math
import random
import struct
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ---------------------------------------------------------------- 全局参数
W, H = 1280, 720
FPS = 24
DURATION = 120
N_FRAMES = FPS * DURATION
SR = 16000                      # 音频采样率

ROOT = Path(r"D:/ai眼镜挑战")
OUT_DIR = ROOT / "outputs"
FRAME_DIR = OUT_DIR / "frames"
VIDEO_PATH = OUT_DIR / "ai_glasses_demo_120s.mp4"
AUDIO_PATH = OUT_DIR / "ai_glasses_audio_120s.wav"

FONT_REG = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"
FONT_LIGHT = "C:/Windows/Fonts/msyhl.ttc"


def f(size, bold=False, light=False):
    path = FONT_BOLD if bold else (FONT_LIGHT if light else FONT_REG)
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


F_TINY = f(13)
F_SMALL = f(16)
F_MID = f(20)
F_MIDB = f(20, bold=True)
F_LARGE = f(28, bold=True)
F_HUGE = f(44, bold=True)

# 颜色（浅色主题 HUD，深色半透明底）
CYAN = (86, 226, 214)
GREEN = (88, 230, 150)
YELLOW = (250, 205, 88)
RED = (255, 106, 106)
WHITE = (245, 250, 252)
GREY = (168, 184, 192)
PANEL = (12, 24, 34, 205)
PANEL_LIGHT = (18, 34, 46, 175)


# ---------------------------------------------------------------- 工具函数
def clamp(v, a, b):
    return max(a, min(b, v))


def smooth(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease_in_out(t):
    return 0.5 - 0.5 * math.cos(math.pi * clamp(t, 0.0, 1.0))


def rgba_overlay(base, draw_fn):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_fn(d)
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def rounded(d, box, radius, fill, outline=None, width=1):
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text(d, xy, s, font, fill=WHITE, anchor=None):
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def lerp_color(c1, c2, t):
    t = clamp(t, 0, 1)
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


# ---------------------------------------------------------------- 场景绘制
class Scene:
    """程序化第一人称街景，自带前进运镜与手持抖动。"""

    def __init__(self):
        rng = random.Random(20261201)
        self.pedestrians = [
            {"x": -0.28, "z0": 8, "speed": 0.9, "color": (48, 92, 122), "phase": rng.random() * 6},
            {"x": 0.22, "z0": 12, "speed": 0.6, "color": (110, 74, 68), "phase": rng.random() * 6},
            {"x": -0.05, "z0": 18, "speed": 1.1, "color": (70, 70, 90), "phase": rng.random() * 6},
            {"x": 0.36, "z0": 24, "speed": 0.5, "color": (60, 110, 96), "phase": rng.random() * 6},
        ]
        self.buildings = []
        for side in (-1, 1):
            for k in range(7):
                self.buildings.append({
                    "side": side,
                    "z": 8 + k * 9,
                    "w": rng.uniform(2.5, 5.0),
                    "h": rng.uniform(6, 16),
                    "tone": rng.uniform(0.72, 1.0),
                    "win": rng.randint(2, 4),
                })
        self.lamps = [{"side": s, "z": z} for s in (-1, 1) for z in (10, 28, 46, 64)]
        self.vx = 0.0

    def project(self, x, z, t):
        """透视投影：z 为前方距离(米)，x 为横向(米)。"""
        zz = max(z, 1.2)
        scale = 300.0 / zz
        sx = W / 2 + x * scale
        sy = 330 + (1.6 / zz) * 300
        return sx, sy, scale

    def draw(self, t, phase_shift=0.0):
        """返回 (image, 目标列表)。目标含 bbox/类别/距离，供 HUD 使用。"""
        self.vx = t * 1.7
        shake_x = math.sin(t * 2.1) * 2.2 + math.sin(t * 7.3) * 0.8
        shake_y = math.cos(t * 1.7) * 1.5

        img = Image.new("RGB", (W, H), (0, 0, 0))
        d = ImageDraw.Draw(img)

        # 天空渐变
        sky_top = (150, 196, 224)
        sky_bot = (224, 236, 240)
        for y in range(0, 340):
            c = lerp_color(sky_top, sky_bot, y / 340.0)
            d.line([(0, y), (W, y)], fill=c)

        # 远景云
        for i in range(4):
            cx = ((i * 340 + t * 6) % (W + 300)) - 150
            cy = 70 + (i % 3) * 46
            d.ellipse([cx, cy, cx + 150, cy + 30], fill=(236, 244, 247))

        # 地面
        d.rectangle([0, 330, W, H], fill=(104, 110, 112))
        # 人行道与道路分界
        d.polygon([(0, 360), (W, 360), (W, H), (0, H)], fill=(92, 98, 102))
        d.polygon([(0, 330), (W, 330), (W * 0.62, 330), (W * 0.38, 330)], fill=(120, 126, 128))

        # 道路透视线（车道线，随前进滚动）
        vp_x, vp_y = W / 2 + shake_x, 330 + shake_y
        for lane_off in (-1.7, 1.7):
            d.line([(vp_x, vp_y), (vp_x + lane_off * 90, H)], fill=(210, 214, 210), width=4)
        dash_phase = (self.vx * 9) % 12
        for k in range(14):
            zz = 2.0 + k * 2.2 - dash_phase * 0.12
            if zz < 1.5:
                continue
            px, py, sc = self.project(0, zz, t)
            hh = max(2, 14 / zz * 3)
            d.rectangle([px - 2 + shake_x, py + shake_y, px + 2 + shake_x, py + hh + shake_y],
                        fill=(226, 228, 220))

        # 建筑（两侧，随视差移动）
        for b in self.buildings:
            rel_z = b["z"] - (self.vx % 72)
            if rel_z < 2:
                rel_z += 72
            if rel_z > 70:
                continue
            x_world = b["side"] * (3.6 + b["w"] * 0.4)
            px, py, sc = self.project(x_world, rel_z, t)
            bw = b["w"] * sc
            bh = b["h"] * sc
            if bw < 2 or bh < 2:
                continue
            bx = px - bw / 2 + shake_x * (20 / rel_z)
            by = py - bh + shake_y * (20 / rel_z)
            base_tone = int(120 * b["tone"])
            col = (base_tone + 22, base_tone + 30, base_tone + 40)
            d.rectangle([bx, by, bx + bw, py + shake_y], fill=col)
            d.rectangle([bx, by, bx + bw, by + 3], fill=(base_tone + 45, base_tone + 52, base_tone + 62))
            # 窗户
            cols = b["win"]
            for r in range(int(bh // 34)):
                for c in range(cols):
                    wx = bx + 7 + c * (bw - 14) / max(cols, 1)
                    wy = by + 10 + r * 34
                    if wy + 16 > py:
                        break
                    lit = ((r + c + k) % 4 == 0)
                    wc = (232, 224, 178) if lit else (base_tone + 8, base_tone + 14, base_tone + 24)
                    d.rectangle([wx, wy, wx + 13, wy + 19], fill=wc)

        # 路灯
        for lamp in self.lamps:
            rel_z = lamp["z"] - (self.vx % 64)
            if rel_z < 2:
                rel_z += 64
            if rel_z > 64:
                continue
            x_world = lamp["side"] * 2.9
            px, py, sc = self.project(x_world, rel_z, t)
            ph = 5.0 * sc
            d.line([(px + shake_x, py + shake_y), (px + shake_x, py - ph + shake_y)],
                   fill=(66, 72, 78), width=max(1, int(sc * 0.08)))
            d.ellipse([px - sc * 0.22 + shake_x, py - ph - sc * 0.12 + shake_y,
                       px + sc * 0.22 + shake_x, py - ph + sc * 0.1 + shake_y],
                      fill=(244, 226, 168))

        # 行人 + 目标框数据
        targets = []
        for i, p in enumerate(self.pedestrians):
            rel_z = p["z0"] - ((self.vx * p["speed"]) % 40)
            if rel_z < 2:
                rel_z += 40
            if rel_z > 40:
                continue
            x_world = p["x"] + math.sin(t * 0.5 + p["phase"]) * 0.22
            px, py, sc = self.project(x_world, rel_z, t)
            px += shake_x * (18 / rel_z)
            py += shake_y * (18 / rel_z)
            body_h = 1.72 * sc
            body_w = 0.46 * sc
            if body_h < 8:
                continue
            # 头
            hr = body_h * 0.13
            d.ellipse([px - hr, py - body_h, px + hr, py - body_h + hr * 2], fill=(218, 184, 160))
            # 身体
            d.rounded_rectangle([px - body_w / 2, py - body_h + hr * 1.7,
                                 px + body_w / 2, py - body_h * 0.38],
                                radius=body_w * 0.18, fill=p["color"])
            # 腿
            d.line([(px - body_w * 0.18, py - body_h * 0.38), (px - body_w * 0.25, py)],
                   fill=(44, 52, 64), width=max(1, int(body_w * 0.16)))
            d.line([(px + body_w * 0.18, py - body_h * 0.38), (px + body_w * 0.25, py)],
                   fill=(44, 52, 64), width=max(1, int(body_w * 0.16)))
            targets.append({
                "cls": "person", "conf": 0.86 + 0.09 * math.sin(i + t * 0.4),
                "dist": rel_z,
                "box": (px - body_w * 0.72, py - body_h * 1.08,
                        px + body_w * 0.72, py + body_h * 0.04),
            })

        # 车辆（一辆骑行者/电动车，中景）
        rel_z = 13 - ((self.vx * 1.3) % 24)
        if rel_z < 2:
            rel_z += 24
        px, py, sc = self.project(-1.1, rel_z, t)
        bw, bh = 1.5 * sc, 1.1 * sc
        d.rounded_rectangle([px - bw / 2 + shake_x, py - bh + shake_y,
                             px + bw / 2 + shake_x, py + shake_y], radius=bh * 0.2,
                            fill=(214, 88, 82))
        d.ellipse([px - bw * 0.34 + shake_x, py - bh * 0.1 + shake_y,
                   px - bw * 0.12 + shake_x, py + bh * 0.2 + shake_y], fill=(36, 40, 46))
        d.ellipse([px + bw * 0.12 + shake_x, py - bh * 0.1 + shake_y,
                   px + bw * 0.34 + shake_x, py + bh * 0.2 + shake_y], fill=(36, 40, 46))
        targets.append({
            "cls": "bicycle", "conf": 0.78,
            "dist": rel_z,
            "box": (px - bw * 0.7 + shake_x, py - bh * 1.3 + shake_y,
                    px + bw * 0.7 + shake_x, py + bh * 0.3 + shake_y),
        })

        # 门 / 台阶（固定地标，用于找物与避障演示）
        door_z = 10 - ((self.vx * 0.5) % 45)
        if door_z < 2:
            door_z += 45
        dx, dy, dsc = self.project(3.0, door_z, t)
        dh, dw = 2.2 * dsc, 1.1 * dsc
        if dh > 16:
            d.rectangle([dx - dw / 2 + shake_x, dy - dh + shake_y,
                         dx + dw / 2 + shake_x, dy + shake_y], fill=(196, 202, 206))
            d.rectangle([dx - dw * 0.42 + shake_x, dy - dh * 0.92 + shake_y,
                         dx + dw * 0.42 + shake_x, dy - dh * 0.06 + shake_y], fill=(70, 104, 118))
            targets.append({
                "cls": "door", "conf": 0.91, "dist": door_z,
                "box": (dx - dw * 0.6 + shake_x, dy - dh * 1.05 + shake_y,
                        dx + dw * 0.6 + shake_x, dy + dh * 0.06 + shake_y),
            })

        # 暗角，突出 HUD
        vig = Image.new("L", (W, H), 0)
        vd = ImageDraw.Draw(vig)
        for i in range(60):
            a = int(70 * (1 - i / 60) ** 1.4)
            vd.rectangle([i, i, W - i, H - i], outline=a, width=1)
        img = Image.composite(Image.new("RGB", (W, H), (10, 18, 24)), img, vig)

        return img.convert("RGBA"), targets


# ---------------------------------------------------------------- HUD 组件
def draw_detection_boxes(d, targets, alpha=1.0, highlight_cls=None):
    for tg in targets:
        x0, y0, x1, y1 = tg["box"]
        c = tg["conf"]
        if highlight_cls and tg["cls"] != highlight_cls:
            c = 0.30
        col = GREEN if c > 0.72 else (YELLOW if c > 0.45 else RED)
        if tg["dist"] < 6:
            col = RED
        col = tuple(int(v * alpha) for v in col) + (int(230 * alpha),)
        # 四角括号
        L = min(20, (x1 - x0) * 0.28)
        for (sx, sy, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1),
                                 (x0, y1, 1, -1), (x1, y1, -1, -1)]:
            d.line([(sx, sy), (sx + dx * L, sy)], fill=col, width=3)
            d.line([(sx, sy), (sx, sy + dy * L)], fill=col, width=3)
        label = f"{tg['cls']} {c:.2f}  {tg['dist']:.1f}m"
        tw = d.textlength(label, font=F_TINY)
        ly = y0 - 22 if y0 > 34 else y1 + 4
        d.rounded_rectangle([x0, ly - 2, x0 + tw + 12, ly + 18], radius=4,
                            fill=(8, 18, 26, int(215 * alpha)))
        d.text((x0 + 6, ly), label, font=F_TINY, fill=col)


def draw_top_status(d, t, mode_label, rec=True):
    rounded(d, (22, 18, 500, 62), 12, PANEL)
    # 呼吸灯
    pulse = 0.55 + 0.45 * math.sin(t * 4)
    d.ellipse((38, 32, 52, 46), fill=(int(CYAN[0] * pulse), int(CYAN[1] * pulse), int(CYAN[2] * pulse), 255))
    text(d, (62, 30), "AI VISION · LIVE", F_MIDB, WHITE)
    d.text((270, 34), mode_label, font=F_SMALL, fill=CYAN)
    if rec:
        if int(t * 2) % 2 == 0:
            d.ellipse((462, 34, 472, 44), fill=RED)
        else:
            d.ellipse((462, 34, 472, 44), fill=(90, 40, 40, 255))

    rounded(d, (W - 300, 18, W - 22, 62), 12, PANEL)
    text(d, (W - 278, 28), f"{int(t // 60):02d}:{int(t % 60):02d}", F_MID, WHITE)
    # 电量 / 温度
    text(d, (W - 190, 31), "78%  PWR", F_TINY, GREEN)
    d.rounded_rectangle((W - 96, 30, W - 34, 44), radius=6, outline=GREY, width=1)
    d.rounded_rectangle((W - 94, 32, W - 94 + 52, 42), radius=4, fill=CYAN)


def draw_bottom_caption(d, title, body, t, accent=CYAN, width=760):
    x0 = (W - width) // 2
    y0 = H - 138
    rounded(d, (x0, y0, x0 + width, y0 + 104), 16, PANEL)
    d.rounded_rectangle((x0, y0, x0 + 6, y0 + 104), radius=3, fill=accent)
    text(d, (x0 + 24, y0 + 14), title, F_SMALL, accent)
    text(d, (x0 + 24, y0 + 46), body, F_MID, WHITE)
    # 波形装饰
    for i in range(30):
        h = 3 + abs(math.sin(t * 5 + i * 0.6)) * 9
        d.line([(x0 + width - 40 - i * 6, y0 + 78), (x0 + width - 40 - i * 6, y0 + 78 - h)],
               fill=(*accent, 180), width=2)


def draw_touch_bar(d, t, active, label="TOUCH"):
    """镜腿右侧触控条 + 涟漪。"""
    x = W - 58
    y0, y1 = 150, 370
    rounded(d, (x - 30, y0 - 8, x + 30, y1 + 8), 14, PANEL)
    rounded(d, (x - 9, y0, x + 9, y1), 9, (18, 32, 42, 210), outline=(110, 200, 206, 240), width=2)
    # 触控位置
    pos = y0 + (y1 - y0) * (0.5 + 0.38 * math.sin(t * 0.7))
    if active:
        for k in range(3):
            r = 8 + ((t * 34 + k * 13) % 40)
            a = int(170 * (1 - r / 48))
            d.ellipse([x - r, pos - r, x + r, pos + r], outline=(*CYAN, max(a, 0)), width=2)
    d.ellipse([x - 7, pos - 7, x + 7, pos + 7], fill=((*CYAN, 255) if active else (*GREY, 220)))
    d.text((x - 16, y1 + 12), label, font=F_TINY, fill=CYAN)
    d.text((x - 24, y0 - 26), "M", font=F_TINY, fill=GREY)
    d.text((x - 24, y1 + 32), "S", font=F_TINY, fill=GREY)


def draw_bone_conduction(d, t, speaking, label="BONE AUDIO"):
    """太阳穴骨传导换能器 + 同心声波 + 波形条。"""
    cx, cy = 132, 148
    if speaking:
        for k in range(4):
            r = 20 + ((t * 46 + k * 18) % 74)
            a = int(150 * (1 - r / 95))
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*YELLOW, max(a, 0)), width=3)
    d.ellipse([cx - 17, cy - 17, cx + 17, cy + 17], fill=(30, 42, 52, 230), outline=(*YELLOW, 255), width=2)
    d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(*YELLOW, 255))
    text(d, (cx - 44, cy + 30), label, F_TINY, YELLOW)
    # 声压波形
    bars = 20
    for i in range(bars):
        if speaking:
            h = 4 + abs(math.sin(t * 9 + i * 0.7)) * 17 * (0.65 + 0.35 * math.sin(t * 1.6))
        else:
            h = 3
        d.line([(38 + i * 10, cy + 62), (38 + i * 10, cy + 62 - h)], fill=(*YELLOW, 210), width=3)


def draw_risk_banner(d, t, level, msg):
    if level <= 0:
        return
    a = 0.55 + 0.45 * math.sin(t * 8)
    outline = (int(255 * a), int(90 * a), int(90 * a), 255)
    rounded(d, (W // 2 - 250, 82, W // 2 + 250, 132), 12, (92, 18, 22, 230), outline=outline, width=2)
    d.text((W // 2, 96), msg, font=F_MIDB, fill=(255, 240, 240, 255), anchor="mm")


def draw_vla_decision(d, t, decision, confidence):
    """VLA 动作决策面板 + 路径箭头。"""
    x0, y0 = 40, 210
    rounded(d, (x0, y0, x0 + 340, y0 + 152), 14, PANEL)
    text(d, (x0 + 18, y0 + 12), "VLA · ACTION POLICY", F_SMALL, GREEN)
    d.line([(x0 + 18, y0 + 42), (x0 + 322, y0 + 42)], fill=(60, 90, 96, 180), width=1)
    text(d, (x0 + 18, y0 + 52), decision, F_LARGE, WHITE)
    # 置信度条
    d.rounded_rectangle((x0 + 18, y0 + 112, x0 + 260, y0 + 126), radius=7, fill=(30, 48, 56, 230))
    d.rounded_rectangle((x0 + 18, y0 + 112, x0 + 18 + 242 * confidence, y0 + 126),
                        radius=7, fill=GREEN)
    text(d, (x0 + 272, y0 + 108), f"{confidence:.0%}", F_SMALL, GREEN)
    # 路径箭头（俯视）
    ax, ay, sc = 1080, 540, 1.0
    pts = [(ax, ay + 90), (ax, ay + 30), (ax - 48, ay - 20), (ax - 44, ay - 76)]
    for i in range(len(pts) - 1):
        d.line([pts[i], pts[i + 1]], fill=(*GREEN, 220), width=5)
    d.polygon([(ax - 44, ay - 92), (ax - 58, ay - 66), (ax - 30, ay - 66)], fill=(*GREEN, 230))
    text(d, (ax - 72, ay + 106), "绕行路径", F_TINY, GREEN)


def draw_stage_badge(d, idx, total, name):
    rounded(d, (W // 2 - 118, H - 176, W // 2 + 118, H - 148), 12, (12, 24, 32, 190))
    text(d, (W // 2, H - 170), f"{idx:02d}/{total:02d}  {name}", F_TINY, GREY, anchor="mm")


def draw_fade(d, alpha):
    if alpha <= 0:
        return
    a = int(255 * clamp(alpha, 0, 1))
    d.rectangle([0, 0, W, H], fill=(6, 14, 20, a))


# ---------------------------------------------------------------- 音轨生成
def add_tone(buf, t0, dur, freq, amp, kind="sine", sweep=None):
    i0 = int(t0 * SR)
    n = int(dur * SR)
    for j in range(n):
        idx = i0 + j
        if idx >= len(buf):
            break
        env = math.sin(math.pi * j / max(n, 1)) ** 0.7
        f0 = freq
        if sweep:
            f0 = freq + (sweep - freq) * (j / max(n, 1))
        phase = 2 * math.pi * f0 * (j / SR)
        if kind == "square":
            v = 1.0 if math.sin(phase) >= 0 else -1.0
        elif kind == "bone":
            v = math.sin(phase) * 0.7 + math.sin(2 * phase) * 0.25 + math.sin(3 * phase) * 0.05
        else:
            v = math.sin(phase)
        buf[idx] += v * env * amp


def add_voice(buf, t0, text_len, base_freq=190, amp=0.12):
    """用音节节奏模拟中文语音播报（非真实 TTS，但节奏/声学包络可信）。"""
    syll = max(1, int(text_len / 1.6))
    cursor = t0
    for i in range(syll):
        dur = random.uniform(0.13, 0.23)
        freq = base_freq * random.uniform(0.82, 1.28)
        add_tone(buf, cursor, dur, freq, amp, kind="bone", sweep=freq * random.uniform(0.92, 1.08))
        cursor += dur + random.uniform(0.02, 0.06)
        if cursor > t0 + text_len:
            break


def make_audio():
    rng = random.Random(42)
    random.seed(20261201)
    n = SR * DURATION
    buf = np.zeros(n, dtype=np.float32)

    # 环境底噪（风噪 + 白噪）
    white = np.random.normal(0, 0.012, n).astype(np.float32)
    wind = np.sin(2 * np.pi * 90 * np.arange(n) / SR) * 0.004
    buf += white + wind

    # 阶段 0：开机三连音 + 唤醒语音
    for k, fr in enumerate((520, 660, 880)):
        add_tone(buf, 1.0 + k * 0.22, 0.24, fr, 0.18, kind="bone")
    add_voice(buf, 3.0, 3.0, 175, 0.10)

    # 阶段 1：检测提示音（短促滴）
    for k in range(6):
        add_tone(buf, 8.5 + k * 1.9, 0.09, 1180, 0.10, kind="sine")
    add_voice(buf, 12.0, 3.4, 185, 0.10)

    # 阶段 2：避障告警（双音交替）+ 骨传导播报
    for k in range(8):
        add_tone(buf, 22.0 + k * 0.42, 0.20, 880 if k % 2 == 0 else 620,
                 0.15, kind="bone")
    add_voice(buf, 27.0, 3.6, 205, 0.13)

    # 阶段 3：开放词表语音指令 + 确认音
    add_voice(buf, 34.5, 4.0, 170, 0.12)
    add_tone(buf, 40.0, 0.28, 720, 0.14, kind="bone", sweep=980)

    # 阶段 4：VLM 场景描述播报
    add_voice(buf, 47.0, 7.0, 180, 0.12)

    # 阶段 5：骨传导播报（明显声波）
    add_voice(buf, 62.0, 9.0, 195, 0.16)
    for k in range(4):
        add_tone(buf, 64 + k * 2.2, 0.12, 880, 0.09, kind="bone")

    # 阶段 6：VLA 决策提示 + 手环振动节奏（低频）
    add_voice(buf, 79.0, 5.0, 175, 0.12)
    for k in range(16):
        add_tone(buf, 82 + k * 0.36, 0.10, 115, 0.07, kind="square")

    # 阶段 7：总结播报 + 收尾音
    add_voice(buf, 96.0, 10.0, 185, 0.13)
    for k, fr in enumerate((880, 660, 520)):
        add_tone(buf, 115.0 + k * 0.26, 0.35, fr, 0.16, kind="bone")

    # 淡入淡出
    fade = int(0.5 * SR)
    buf[:fade] *= np.linspace(0, 1, fade)
    buf[-fade:] *= np.linspace(1, 0, fade)

    peak = np.max(np.abs(buf)) + 1e-6
    buf = buf / peak * 0.82
    pcm = (buf * 32767).astype("<i2")
    with wave.open(str(AUDIO_PATH), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"[audio] {AUDIO_PATH}  {DURATION}s  {SR}Hz")


# ---------------------------------------------------------------- 阶段编排
STAGES = [
    (0,   8,  "开机自检 · 语音唤醒"),
    (8,   20, "T0 YOLO11n 实时目标检测"),
    (20,  32, "T1 单目深度 · 近距离避障"),
    (32,  44, "T2 Grounding DINO 开放词表"),
    (44,  58, "T3 LLaVA 场景理解 · VLM 字幕"),
    (58,  72, "骨传导语音播报 · 降噪链路"),
    (72,  92, "VLA 动作决策 · 触觉反馈"),
    (92,  120, "多模态融合 · 完整链路"),
]


def stage_at(t):
    for i, (a, b, name) in enumerate(STAGES):
        if a <= t < b:
            return i, name
    return len(STAGES) - 1, STAGES[-1][2]


def render_frame(t):
    stage, stage_name = stage_at(t)
    scene = _scene
    img, targets = scene.draw(t)

    # 全局淡入淡出
    fade_alpha = 0.0
    if t < 1.2:
        fade_alpha = 1 - smooth(t / 1.2)
    if t > DURATION - 1.6:
        fade_alpha = smooth((t - (DURATION - 1.6)) / 1.6)

    # 各阶段启用的模块
    show_det = stage in (1, 2, 3, 6, 7)
    show_depth = stage in (2, 7)
    show_bone = stage in (0, 2, 5, 7)
    show_touch = stage in (0, 3, 5, 6, 7)
    show_vla = stage in (6, 7)
    speaking = stage in (0, 2, 3, 4, 5, 7)

    # 检测框
    if show_det:
        hi = None
        if stage == 3:
            hi = "door"
        alpha = 0.45 + 0.55 * min(1.0, (t - STAGES[stage][0]) / 2.0)
        img = rgba_overlay(img, lambda d: draw_detection_boxes(d, targets, alpha, hi))

    # 深度热力提示（近距目标红圈 + 距离标注）
    if show_depth:
        near = [tg for tg in targets if tg["dist"] < 16]
        def _depth(d):
            for tg in near:
                x0, y0, x1, y1 = tg["box"]
                z = tg["dist"]
                r = max(10, int(90 / z))
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                col = RED if z < 8 else CYAN
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(*col, 150), width=2)
                d.text((cx + r + 4, cy - 9), f"z={z:.1f}m", font=F_TINY, fill=col)
        img = rgba_overlay(img, _depth)

    # VLA 决策
    if show_vla:
        decision = "减速 · 向左绕行" if stage == 6 else "保持车道 · 持续观察"
        conf = 0.86 if stage == 6 else 0.93
        img = rgba_overlay(img, lambda d: draw_vla_decision(d, t, decision, conf))

    # HUD 主层
    mode_labels = ["BOOT", "T0 DET", "T1 DEPTH", "T2 OV-DET", "T3 VLM",
                   "BONE AUDIO", "VLA POLICY", "FUSION"]
    def _hud(d):
        draw_top_status(d, t, mode_labels[stage])
        if show_bone:
            draw_bone_conduction(d, t, speaking)
        if show_touch:
            draw_touch_bar(d, t, active=(int(t * 1.2) % 5 < 2))
        if stage == 2 and 22 <= t < 31:
            draw_risk_banner(d, t, 1, "[警告] 前方 1.8 m 行人 · 建议减速")
        if stage == 6 and 78 <= t < 91:
            draw_risk_banner(d, t, 1, "[警告] 右前方来车 · 触发绕行策略")

        # 字幕
        captions = {
            0: ("SYSTEM", "初始化完成 · 检测到「小智小智」唤醒词，进入辅助模式"),
            1: ("T0 · YOLO11n", "识别到 3 名行人、1 辆非机动车；最近目标 6.4 m"),
            2: ("T1 · DEPTH-V2", "单目深度估计：前方 1.8 m 行人接近，腕带触觉已告警"),
            3: ("T2 · GROUNDING DINO", "已按指令定位「右侧的门」：置信度 0.91，距离 12.0 m"),
            4: ("T3 · LLaVA-OneVision", "画面描述：一条城市街道，两侧有建筑与路灯，行人正在前方通行"),
            5: ("BONE CONDUCTION", "骨传导播报：前方路况已通过换能器输出，开放耳道仍能听见环境声"),
            6: ("VLA · ACTION", "视觉-语言-动作策略：检测到近距离障碍，规划向左绕行路径"),
            7: ("FUSION · 全链路", "检测 / 测距 / VLM 解释 / VLA 决策 / 触觉 / 骨传导，多模态闭环就绪"),
        }
        title, body = captions[stage]
        draw_bottom_caption(d, title, body, t,
                            accent=(RED if stage in (2, 6) else CYAN))
        draw_stage_badge(d, stage + 1, len(STAGES), stage_name)

        # 左侧状态栈
        rounded(d, (22, 210, 196, 336), 12, PANEL_LIGHT)
        rows = [("T0 DET", stage >= 1), ("T1 DEPTH", stage >= 2),
                ("T2 OV", stage >= 3), ("T3 VLM", stage >= 4),
                ("VLA", stage >= 6)]
        for i, (name, on) in enumerate(rows):
            y = 224 + i * 22
            d.ellipse((36, y + 3, 46, y + 13), fill=(*GREEN, 255) if on else (60, 78, 88, 255))
            d.text((56, y), name, font=F_TINY, fill=WHITE if on else GREY)

        if fade_alpha > 0:
            draw_fade(d, fade_alpha)

    return rgba_overlay(img, _hud).convert("RGB")


_scene = Scene()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    make_audio()

    print(f"[render] {N_FRAMES} frames, {W}x{H} @ {FPS}fps -> {DURATION}s")
    for i in range(N_FRAMES):
        t = i / FPS
        fr = render_frame(t)
        fr.save(FRAME_DIR / f"f_{i:05d}.png", compress_level=1)
        if i % 240 == 0:
            print(f"  frame {i:05d}/{N_FRAMES}  t={t:6.1f}s")
    print("[render] done")

    cmd = (f'ffmpeg -y -loglevel error -framerate {FPS} '
           f'-i "{FRAME_DIR / "f_%05d.png"}" -i "{AUDIO_PATH}" '
           f'-c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p '
           f'-c:a aac -b:a 128k -shortest -movflags +faststart "{VIDEO_PATH}"')
    print("[encode]", cmd)
    import subprocess
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print("FFMPEG ERROR:", r.stderr[-1500:])
        raise SystemExit(1)
    print(f"[done] {VIDEO_PATH}  {VIDEO_PATH.stat().st_size/1024**2:.1f} MB")


if __name__ == "__main__":
    main()
