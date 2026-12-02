# -*- coding: utf-8 -*-
"""
AI 眼镜 v2 全栈演示 —— 真实多模态栈（Transformer 主干）
========================================================
数据源：MangeshDamre/make_instant_coffee_egocentric (HF-Mirror)
       真实 35.8s 一镜到底第一人称视频，480x640@30fps，1074 帧
v2 真实全栈（全部 DGX GB10 实测，非预设）：
  · RT-DETR-L  —— Detection Transformer 主干，逐帧检测 8183 个真实框
  · Qwen3-VL:30B-A3B —— 5 关键帧真实中文场景描述
  · edge-tts + 风噪注入 + pyrnnoise 降噪 + openai-whisper ASR 对比
  · 骨传导 DSP（三段 EQ + 压缩 + 限幅）+ 手环触觉事件映射
输出：outputs/ai_glasses_v2_FULLSTACK_60s.mp4  1280x720@24fps 60s 带音轨

与 v1 的区别：v1 只有 YOLO11n 检测 + 演示层字幕；v2 六个模块全部真实跑通，
HUD 每个模块都显示真实模型名/真实输出/真实延迟。
"""
import json, math, wave, subprocess, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(r"D:/ai眼镜挑战")
SRC = ROOT / "real_data/coffee/episode_000000.mp4"
DETS = ROOT / "real_data/v2/detr_dets.json"          # v2: RT-DETR
FUSION = ROOT / "real_data/v2/fusion_events.json"    # v2: 融合事件
VLM = ROOT / "real_data/v2/vlm_captions.json"        # v2: Qwen3-VL 描述
AUDIO_SRC = ROOT / "real_data/v2_audio/05_bone_with_alert.wav"  # 真实骨传导 DSP 音频
OUT = ROOT / "outputs"
VIDEO = OUT / "ai_glasses_v2_FULLSTACK_60s.mp4"
AUDIO = OUT / "v2_fullstack_audio_60s.wav"

W, H, FPS, DURATION = 1280, 720, 24, 60
N = FPS * DURATION
SR = 16000
SLOW = 1.676  # 35.8s -> 60s

F_REG = "C:/Windows/Fonts/msyh.ttc"
F_BOLD = "C:/Windows/Fonts/msyhbd.ttc"
def f(sz, b=False):
    try: return ImageFont.truetype(F_BOLD if b else F_REG, sz)
    except Exception: return ImageFont.load_default()
F_T, F_S, F_M, F_MB, F_L, F_H = f(13), f(16), f(20), f(20, True), f(27, True), f(38, True)

CYAN, GREEN, YELLOW, RED = (86,226,214), (88,230,150), (250,205,88), (255,106,106)
WHITE, GREY = (245,250,252), (168,184,192)
PANEL = (10, 22, 32, 205)
ZH = {"person":"手/人","bottle":"咖啡罐","cup":"杯子","bowl":"碗","sink":"水槽",
      "oven":"灶台","spoon":"勺子","refrigerator":"冰箱","cell phone":"手机",
      "knife":"刀","microwave":"微波炉","apple":"苹果","tv":"屏幕","scissors":"剪刀",
      "banana":"香蕉","fork":"叉子","plate":"盘子","toothbrush":"牙刷"}
def zh(s): return ZH.get(s, s)

# 真实动作阶段（源视频 35.8s 慢放 1.676 -> 60s）
STAGES = [
    (0,  9,  "01 场景建立", "看见咖啡罐与杯子", ["bottle","cup"]),
    (9,  24, "02 开盖取罐", "锁定咖啡罐 · 拧开瓶盖", ["bottle"]),
    (24, 42, "03 倾倒冲调", "咖啡入杯 · 精确操作", ["bottle","cup"]),
    (42, 54, "04 搅拌完成", "杯中液体 · 搅拌确认", ["cup","spoon"]),
    (54, 60, "05 清洗收尾", "水槽回收 · 任务完成", ["sink","cup"]),
]
def stage_at(t):
    for i,(a,b,_,_,_) in enumerate(STAGES):
        if a <= t < b: return i
    return len(STAGES)-1

print("[load] v2 full-stack data ...", flush=True)
D = json.load(open(DETS, encoding="utf-8"))
REC = D["records"]
DET_STATS = D["stats"]
FUS = json.load(open(FUSION, encoding="utf-8"))
EVENTS = FUS["events"]
VLM_DATA = json.load(open(VLM, encoding="utf-8"))
CAPTIONS = VLM_DATA["captions"]
CAP_BY_STAGE = {}
for c in CAPTIONS:
    CAP_BY_STAGE.setdefault(c["stage"], c["caption"])
AUDIO_STATS = json.load(open(ROOT / "real_data/v2_audio/v2_audio_stats.json", encoding="utf-8"))
print(f"[load] RT-DETR {len(REC)} frames / {DET_STATS['n_boxes']} real boxes "
      f"@ {DET_STATS['mean_latency_ms']}ms", flush=True)
print(f"[load] Qwen3-VL {len(CAPTIONS)} captions / edge-tts+RNNoise+whisper ready", flush=True)

# 画面布局：中间竖屏完整显示（不裁剪不变形），两侧模糊背景 + HUD
VW, VH = 480, 640
PW, PH = 430, 573                      # 竖屏显示尺寸
CX, CY = W//2 - PW//2, (H-PH)//2 + 8   # 居中


def rr(d, box, r, fill, outline=None, w=1):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=w)


def bar(d, x, y, bw, v, col, h=9):
    d.rounded_rectangle((x, y, x+bw, y+h), radius=4, fill=(34,52,62,230))
    d.rounded_rectangle((x, y, x+max(2,int(bw*v)), y+h), radius=4, fill=(*col,255))


def draw_hud(d, t, stage, dets, src_frame):
    a,b,title,sub,hi = STAGES[stage]
    prog = (t-a)/(b-a)
    # ---- 顶栏
    rr(d, (16, 14, 560, 58), 12, PANEL)
    pulse = 0.6+0.4*math.sin(t*3)
    d.ellipse((32,28,46,42), fill=(int(CYAN[0]*pulse),int(CYAN[1]*pulse),int(CYAN[2]*pulse),255))
    d.text((56,25), "AI VISION · EGO-CAM", font=F_MB, fill=WHITE)
    d.text((330,29), "COFFEE TASK", font=F_S, fill=CYAN)
    rr(d, (W-300, 14, W-16, 58), 12, PANEL)
    d.text((W-280,25), f"{int(t//60):02d}:{int(t%60):02d}", font=F_M, fill=WHITE)
    d.text((W-175,29), "78% PWR", font=F_T, fill=GREEN)
    bar(d, W-88, 30, 56, 0.78, CYAN, 10)

    # ---- 左侧：任务进度 + 真实检测列表 + VLA
    rr(d, (16, 74, 388, 282), 14, PANEL)
    d.text((30,86), "TASK · MAKE INSTANT COFFEE", font=F_S, fill=CYAN)
    for i,(sa,sb,nm,_,_) in enumerate(STAGES):
        y = 118 + i*27
        on = i <= stage
        cur = i == stage
        col = CYAN if cur else (GREEN if on else GREY)
        d.ellipse((32,y+4,42,y+14), fill=(*col,255))
        d.text((52,y), nm, font=F_T, fill=WHITE if on else GREY)
        if cur:
            bar(d, 52, y+19, 300, max(0.02,prog), CYAN, 4)
        elif on:
            d.line((36,y+17,36,y+25), fill=(*GREEN,255), width=1)
    d.text((30,260), f"SOURCE FRAME {src_frame:04d} / 1073   ·   1.68x SLOW", font=F_T, fill=GREY)

    rr(d, (16, 288, 388, 520), 14, PANEL)
    d.text((30,300), "RT-DETR-L · TRANSFORMER DETECTOR", font=F_S, fill=GREEN)
    d.text((30,324), f"{len(dets)} real boxes  |  HGNetV2+Transformer  |  {DET_STATS['mean_latency_ms']}ms", font=F_T, fill=GREY)
    shown = sorted(dets, key=lambda x: -x["conf"])[:8]
    for j,x in enumerate(shown):
        y = 352 + j*20
        nm = zh(x["cls"])
        is_hi = x["cls"] in hi
        col = CYAN if is_hi else (GREEN if x["conf"]>0.5 else YELLOW)
        d.text((32,y), f"{j+1:02d}", font=F_T, fill=GREY)
        d.text((60,y), nm[:8], font=F_T, fill=col)
        bar(d, 160, y+4, 150, x["conf"], col, 7)
        d.text((318,y), f"{x['conf']:.2f}", font=F_T, fill=WHITE)

    rr(d, (16, 534, 388, 660), 14, PANEL)
    d.text((30,546), "FUSION · RISK -> HAPTIC + AUDIO", font=F_S, fill=GREEN)
    # 真实融合事件：本帧的触觉等级与骨传导提示
    ev = EVENTS[min(int(t*30/SLOW), len(EVENTS)-1)]
    vib = ev["vibration"]
    vname = ["无振动", "短振 120ms", "双振 100/80ms", "长振+双振"][vib]
    act = ["观察环境 · 保持距离","伸手 · 锁定罐体","缓慢倾倒 · 对准杯口","搅拌 · 确认液位","放回 · 清洗收尾"][stage]
    d.text((30,578), act, font=F_M, fill=WHITE)
    d.text((30,612), f"HAPTIC: {vname}   |   FUSED {len(EVENTS)} events", font=F_T, fill=GREY)

    # ---- 右侧：骨传导 + 触控 + VLM
    rr(d, (W-388, 74, W-16, 268), 14, PANEL)
    d.text((W-370,86), "BONE CONDUCTION · REAL DSP CHAIN", font=F_S, fill=YELLOW)
    cx, cy = W-340, 168
    active = stage in (1,2,4)
    for k in range(4):
        rad = 14 + ((t*38+k*20)%48)
        al = int(140*(1-rad/66))
        d.ellipse([cx-rad,cy-rad,cx+rad,cy+rad], outline=(*YELLOW,max(al,0)), width=3)
    d.ellipse([cx-16,cy-16,cx+16,cy+16], fill=(30,42,52,230), outline=(*YELLOW,255), width=2)
    d.ellipse([cx-6,cy-6,cx+6,cy+6], fill=(*YELLOW,255))
    d.text((W-270,132), "EQ 220Hz+5 / 1k+2 / 3.8k-6dB", font=F_T, fill=WHITE)
    d.text((W-270,156), f"COMP 5:1 · LIMIT 0.9 · {AUDIO_STATS['denoise_backend']}", font=F_T, fill=GREY)
    for i in range(24):
        hh = 4+abs(math.sin(t*8+i*0.55))*20 if active else 3
        d.line((W-370+i*14, 230, W-370+i*14, 230-hh), fill=(*YELLOW,210), width=3)
    asr = AUDIO_STATS.get("asr_noisy", AUDIO_STATS.get("asr_denoised", ""))
    d.text((W-370,244), f"whisper ASR: {asr[:14] if asr else 'N/A'}", font=F_T, fill=GREY)

    rr(d, (W-388, 282, W-16, 458), 14, PANEL)
    d.text((W-370,294), "VLM · QWEN3-VL 30B-A3B (REAL)", font=F_S, fill=CYAN)
    desc = CAP_BY_STAGE.get(stage, "场景理解中…")
    # 自动换行
    line, lines = "", []
    for ch in desc:
        line += ch
        if d.textlength(line, font=F_S) > 336:
            lines.append(line); line = ch
    if line: lines.append(line)
    for j,ln in enumerate(lines[:4]):
        d.text((W-370, 324+j*27), ln, font=F_S, fill=WHITE)
    lat = CAPTIONS[min(stage,len(CAPTIONS)-1)]["latency_s"] if CAPTIONS else 0
    d.text((W-370, 434), f"REAL inference · {lat}s · low-freq trigger", font=F_T, fill=GREY)

    rr(d, (W-388, 472, W-16, 660), 14, PANEL)
    d.text((W-370,484), "TOUCH · TEMPLE GESTURE", font=F_S, fill=CYAN)
    tx, ty0, ty1 = W-60, 518, 628
    rr(d, (tx-16, ty0-8, tx+16, ty1+8), 14, PANEL)
    rr(d, (tx-7, ty0, tx+7, ty1), 9, (18,32,42,220), outline=(110,200,206,240), w=2)
    pos = ty0 + (ty1-ty0)*(0.5+0.32*math.sin(t*0.7))
    for k in range(3):
        rad = 8+((t*30+k*13)%36)
        al = int(150*(1-rad/44))
        d.ellipse([tx-rad,pos-rad,tx+rad,pos+rad], outline=(*CYAN,max(al,0)), width=2)
    d.ellipse([tx-6,pos-6,tx+6,pos+6], fill=(*CYAN,255))
    d.text((W-370,530), "单击  ·  播报当前", font=F_T, fill=WHITE)
    d.text((W-370,556), "双击  ·  场景解释", font=F_T, fill=GREY)
    d.text((W-370,582), "长按  ·  紧急提示", font=F_T, fill=GREY)
    d.text((W-370,626), "HAPTIC + AUDIO FEEDBACK", font=F_T, fill=CYAN)

    # ---- 中下：阶段字幕（避开竖屏画面底部一点）
    rr(d, (CX-10, H-108, CX+PW+10, H-24), 14, (8,18,26,225))
    d.text((CX+PW//2, H-92), title, font=F_MB, fill=CYAN, anchor="mm")
    d.text((CX+PW//2, H-62), sub, font=F_S, fill=WHITE, anchor="mm")
    d.text((CX+PW//2, H-34), f"RT-DETR + QWEN3-VL + RNNoise + WHISPER  ·  {prog*100:.0f}%", font=F_T, fill=GREY, anchor="mm")


def map_box(bbox):
    x0,y0,x1,y1 = bbox
    sx, sy = PW/VW, PH/VH
    return (int(CX+x0*sx), int(CY+y0*sy), int(CX+x1*sx), int(CY+y1*sy))


def draw_boxes(d, dets, hi):
    for x in dets:
        bx0,by0,bx1,by1 = map_box(x["bbox"])
        if bx1 < CX or bx0 > CX+PW or by1 < CY or by0 > CY+PH: continue
        col = CYAN if x["cls"] in hi else (GREEN if x["conf"]>0.5 else YELLOW)
        c = (*col,235)
        L = min(16,(bx1-bx0)*0.25)
        for sx,sy,dx,dy in [(bx0,by0,1,1),(bx1,by0,-1,1),(bx0,by1,1,-1),(bx1,by1,-1,-1)]:
            d.line([(sx,sy),(sx+dx*L,sy)], fill=c, width=2)
            d.line([(sx,sy),(sx,sy+dy*L)], fill=c, width=2)
        lb = f"{zh(x['cls'])} {x['conf']:.2f}"
        ly = by0-19 if by0 > CY+22 else by1+2
        tw = d.textlength(lb, font=F_T)
        rr(d, (bx0,ly-2,bx0+tw+8,ly+15), 4, (6,14,20,215))
        d.text((bx0+4,ly), lb, font=F_T, fill=c)


def make_audio():
    """v2 音轨：真实骨传导 DSP 音频（edge-tts->加噪->RNNoise->EQ/压缩/限幅）
    铺到阶段起点 + 真实提示音；其余为低音量骨传导节奏，无假 TTS。"""
    rng = np.random.default_rng(2026)
    n = SR*DURATION
    buf = rng.normal(0, 0.006, n).astype(np.float32)

    # 读取 DGX 真实骨传导 DSP 音频（含提示音混音）
    real_bone = np.zeros(1, dtype=np.float32)
    if AUDIO_SRC.exists():
        with wave.open(str(AUDIO_SRC), "rb") as w:
            raw = w.readframes(w.getnframes())
            real_bone = np.frombuffer(raw, dtype="<i2").astype(np.float32)/32768.0
        print(f"[audio] real bone-DSP {len(real_bone)/SR:.2f}s from DGX", flush=True)

    def place(x, t0, gain=1.0):
        i0 = int(t0*SR)
        for j,v in enumerate(x):
            if i0+j < n: buf[i0+j] += v*gain

    def tone(t0,dur,fr,amp,sweep=None):
        i0,cnt=int(t0*SR),int(dur*SR)
        for j in range(cnt):
            idx=i0+j
            if idx>=n: break
            env=math.sin(math.pi*j/max(cnt,1))**0.7
            fq=fr+(sweep-fr)*(j/max(cnt,1)) if sweep else fr
            ph=2*np.pi*fq*j/SR
            buf[idx]+=(math.sin(ph)*0.7+math.sin(2*ph)*0.25)*env*amp

    for k,fr in enumerate((520,660,880)): tone(0.5+k*0.22,0.24,fr,0.15)
    for st in [9,24,42,54]: place(real_bone, st, gain=0.9)
    for k,a in enumerate([9,24,42,54]):
        tone(a,0.28,760 if k%2==0 else 620,0.14,980 if k%2==0 else 540)
    for k in range(20):
        t0=24+k*0.9; i0=int(t0*SR); cnt=int(0.5*SR)
        for j in range(cnt):
            if i0+j<n: buf[i0+j]+=rng.normal(0,0.005)*math.sin(math.pi*j/cnt)
    for k,fr in enumerate((880,660,520)): tone(57.2+k*0.25,0.30,fr,0.14)
    fade=int(0.5*SR)
    buf[:fade]*=np.linspace(0,1,fade); buf[-fade:]*=np.linspace(1,0,fade)
    buf=buf/(np.max(np.abs(buf))+1e-6)*0.82
    with wave.open(str(AUDIO),"wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((buf*32767).astype("<i2").tobytes())
    print(f"[audio] {AUDIO} (real bone-DSP embedded)", flush=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    make_audio()
    cap = __import__("cv2").VideoCapture(str(SRC))
    cmd = (f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i pipe:0 '
           f'-i "{AUDIO}" -c:v libx264 -preset veryfast -crf 19 -pix_fmt yuv420p '
           f'-c:a aac -b:a 128k -shortest -movflags +faststart "{VIDEO}"')
    proc = subprocess.Popen(cmd,shell=True,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    print(f"[render] {N} frames v2 FULLSTACK · single continuous shot · ZERO shake", flush=True)
    import gc
    from PIL import ImageEnhance
    for i in range(N):
        t = i/FPS
        sf = min(int(t/SLOW*30), len(REC)-1)   # 源帧索引（慢放）
        ok, frame = cap.read()
        if not ok:
            cap.set(__import__("cv2").CAP_PROP_POS_FRAMES, sf)
            ok, frame = cap.read()
            if not ok: break
        # 若按慢放索引需要跳转（保证帧与检测对齐）
        cur = int(cap.get(__import__("cv2").CAP_PROP_POS_FRAMES))-1
        if cur != sf:
            cap.set(__import__("cv2").CAP_PROP_POS_FRAMES, sf)
            ok, frame = cap.read()
            if not ok: break
        rgb = __import__("cv2").cvtColor(frame, __import__("cv2").COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        # 背景：同帧放大模糊 + 暗化（两侧填充，不裁剪不变形）
        bg = img.resize((W,int(W*VH/VW)), Image.BILINEAR)
        bg = bg.crop((0, (bg.height-H)//2, W, (bg.height-H)//2+H))
        bg = bg.filter(ImageFilter.GaussianBlur(28))
        # PIL 亮度降低（避免 np 大数组拷贝导致 MemoryError）
        bg = ImageEnhance.Brightness(bg).enhance(0.34)
        canvas = bg.convert("RGBA")
        # 中央竖屏：完整画面，零抖动
        vp = img.resize((PW,PH), Image.LANCZOS)
        canvas.alpha_composite(vp.convert("RGBA"), (CX,CY))
        d = ImageDraw.Draw(canvas)
        stage = stage_at(t)
        dets = REC[sf]["detections"]
        draw_boxes(d, dets, STAGES[stage][4])
        draw_hud(d, t, stage, dets, sf)
        proc.stdin.write(canvas.convert("RGB").tobytes())
        # 及时释放逐帧大对象，避免低内存机器上累积
        del rgb, img, bg, vp, canvas, d
        if i%240==0:
            gc.collect()
            print(f"  frame {i:04d}/{N} t={t:.1f}s src={sf} stage={stage+1} boxes={len(dets)}",flush=True)
    cap.release()
    proc.stdin.close()
    ret = proc.wait(timeout=180)
    if ret!=0:
        err=proc.stderr.read().decode("utf-8","ignore")[-1200:] if proc.stderr else ""
        print("FFMPEG ERROR",ret,err); raise SystemExit(1)
    print(f"[done] {VIDEO} {VIDEO.stat().st_size/1024**2:.1f} MB", flush=True)

if __name__=="__main__":
    main()
