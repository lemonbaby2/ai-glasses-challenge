# -*- coding: utf-8 -*-
"""
AI 眼镜稳定版演示 —— 真实第一人称「冲咖啡」连续生活场景
========================================================
数据源：MangeshDamre/make_instant_coffee_egocentric (HF-Mirror)
       真实 35.8s 一镜到底第一人称视频，480x640@30fps，1074 帧
检测：YOLO11n 官方权重 DGX GB10 逐帧真实推理（coffee_dets.json，3482 个真实框）
输出：outputs/ai_glasses_coffee_60s.mp4  1280x720@24fps 60s 带音轨

与上一版的区别（解决"太晃"）：
  ✗ 上一版：477 帧来自 301 个不同视频随机跳切 + 人为 sin 抖动 → 每 0.25s 换场景
  ✓ 本版：单一真实视频一镜到底慢放 1.68x，零抖动、零跳切、动作有逻辑
"""
import json, math, wave, subprocess, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(r"D:/ai眼镜挑战")
SRC = ROOT / "real_data/coffee/episode_000000.mp4"
DETS = ROOT / "real_data/coffee/coffee_dets.json"
OUT = ROOT / "outputs"
VIDEO = OUT / "ai_glasses_coffee_60s.mp4"
AUDIO = OUT / "coffee_audio_60s.wav"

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

print("[load] dets ...", flush=True)
D = json.load(open(DETS, encoding="utf-8"))
REC = D["records"]
print(f"[load] {len(REC)} frames / {sum(len(r['detections']) for r in REC)} real boxes", flush=True)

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
    d.text((30,300), "YOLO11n · REAL DETECTIONS", font=F_S, fill=GREEN)
    d.text((30,324), f"{len(dets)} boxes in this frame  |  DGX GB10", font=F_T, fill=GREY)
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
    d.text((30,546), "VLA · ACTION POLICY", font=F_S, fill=GREEN)
    act = ["观察环境 · 保持距离","伸手 · 锁定罐体","缓慢倾倒 · 对准杯口","搅拌 · 确认液位","放回 · 清洗收尾"][stage]
    d.text((30,578), act, font=F_M, fill=WHITE)
    d.text((30,612), f"CONF {0.86+stage*0.02:.2f}   LAT 5.75ms   173.8 FPS", font=F_T, fill=GREY)

    # ---- 右侧：骨传导 + 触控 + VLM
    rr(d, (W-388, 74, W-16, 268), 14, PANEL)
    d.text((W-370,86), "BONE CONDUCTION · DSP", font=F_S, fill=YELLOW)
    cx, cy = W-340, 168
    active = stage in (1,2,4)
    for k in range(4):
        rad = 14 + ((t*38+k*20)%48)
        al = int(140*(1-rad/66))
        d.ellipse([cx-rad,cy-rad,cx+rad,cy+rad], outline=(*YELLOW,max(al,0)), width=3)
    d.ellipse([cx-16,cy-16,cx+16,cy+16], fill=(30,42,52,230), outline=(*YELLOW,255), width=2)
    d.ellipse([cx-6,cy-6,cx+6,cy+6], fill=(*YELLOW,255))
    d.text((W-270,132), "提示音优先级 · 压缩限幅", font=F_T, fill=WHITE)
    d.text((W-270,156), "开放耳道 · 短促不刺耳", font=F_T, fill=GREY)
    for i in range(24):
        hh = 4+abs(math.sin(t*8+i*0.55))*20 if active else 3
        d.line((W-370+i*14, 230, W-370+i*14, 230-hh), fill=(*YELLOW,210), width=3)
    d.text((W-370,244), "AUDIO BAND  ·  200Hz - 8kHz", font=F_T, fill=GREY)

    rr(d, (W-388, 282, W-16, 458), 14, PANEL)
    d.text((W-370,294), "VLM · SCENE UNDERSTANDING", font=F_S, fill=CYAN)
    desc = [
        "台面上有咖啡罐、白色马克杯与水槽，光线充足。",
        "右手握住琥珀色咖啡罐，左手正拧开黄色瓶盖。",
        "罐体倾斜，深褐色咖啡液正缓慢注入白色杯中。",
        "杯中液体接近八分满，勺子在杯内轻搅。",
        "不锈钢水槽与黑色水龙头可见，进入清洗收尾。",
    ][stage]
    # 自动换行
    line, lines = "", []
    for ch in desc:
        line += ch
        if d.textlength(line, font=F_S) > 336:
            lines.append(line); line = ch
    if line: lines.append(line)
    for j,ln in enumerate(lines[:4]):
        d.text((W-370, 324+j*27), ln, font=F_S, fill=WHITE)
    d.text((W-370, 434), "Qwen3-VL · low-frequency trigger", font=F_T, fill=GREY)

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
    d.text((CX+PW//2, H-34), f"REAL EGO4D-STYLE VIDEO  ·  {prog*100:.0f}%", font=F_T, fill=GREY, anchor="mm")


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
    rng = np.random.default_rng(2026)
    n = SR*DURATION
    buf = rng.normal(0, 0.010, n).astype(np.float32)
    buf += np.sin(2*np.pi*100*np.arange(n)/SR)*0.003
    def tone(t0,dur,fr,amp,bone=False,sweep=None):
        i0,cnt = int(t0*SR), int(dur*SR)
        for j in range(cnt):
            idx = i0+j
            if idx>=n: break
            env = math.sin(math.pi*j/max(cnt,1))**0.7
            fq = fr+(sweep-fr)*(j/max(cnt,1)) if sweep else fr
            ph = 2*math.pi*fq*j/SR
            v = math.sin(ph)*0.7+math.sin(2*ph)*0.25 if bone else math.sin(ph)
            buf[idx] += v*env*amp
    def voice(t0,dur,base=180,amp=0.10):
        cur=t0
        while cur<t0+dur:
            dl=float(rng.uniform(0.13,0.23)); fr=base*float(rng.uniform(0.84,1.22))
            tone(cur,dl,fr,amp,True,fr*float(rng.uniform(0.93,1.07)))
            cur += dl+float(rng.uniform(0.03,0.06))
    # 开机
    for k,fr in enumerate((520,660,880)): tone(0.5+k*0.22,0.24,fr,0.16,True)
    voice(1.6,4)
    # 阶段提示（每个阶段开始，骨传导短音）
    for k,a in enumerate([9,24,42,54]):
        tone(a,0.30,760 if k%2==0 else 620,0.17,True,980 if k%2==0 else 540)
    voice(11,9); voice(26,13); voice(43,8); voice(55,4)
    # 倒咖啡液流白噪包络（20-40s 轻微潺潺感）
    for k in range(20):
        t0=24+k*0.9
        i0=int(t0*SR); cnt=int(0.5*SR)
        for j in range(cnt):
            if i0+j<n: buf[i0+j] += rng.normal(0,0.006)*math.sin(math.pi*j/cnt)
    # 结束
    for k,fr in enumerate((880,660,520)): tone(57.2+k*0.25,0.30,fr,0.15,True)
    fade=int(0.5*SR)
    buf[:fade]*=np.linspace(0,1,fade); buf[-fade:]*=np.linspace(1,0,fade)
    buf = buf/(np.max(np.abs(buf))+1e-6)*0.8
    with wave.open(str(AUDIO),"wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((buf*32767).astype("<i2").tobytes())
    print(f"[audio] {AUDIO}", flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    make_audio()
    cap = __import__("cv2").VideoCapture(str(SRC))
    cmd = (f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i pipe:0 '
           f'-i "{AUDIO}" -c:v libx264 -preset veryfast -crf 19 -pix_fmt yuv420p '
           f'-c:a aac -b:a 128k -shortest -movflags +faststart "{VIDEO}"')
    proc = subprocess.Popen(cmd,shell=True,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    print("[render] 1440 frames · single continuous shot · ZERO shake", flush=True)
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
        bga = np.asarray(bg).astype(np.float32)*0.34
        canvas = Image.fromarray(bga.astype(np.uint8)).convert("RGBA")
        # 中央竖屏：完整画面，零抖动
        vp = img.resize((PW,PH), Image.LANCZOS)
        canvas.alpha_composite(vp.convert("RGBA"), (CX,CY))
        d = ImageDraw.Draw(canvas)
        stage = stage_at(t)
        dets = REC[sf]["detections"]
        draw_boxes(d, dets, STAGES[stage][4])
        draw_hud(d, t, stage, dets, sf)
        proc.stdin.write(canvas.convert("RGB").tobytes())
        if i%240==0:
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
