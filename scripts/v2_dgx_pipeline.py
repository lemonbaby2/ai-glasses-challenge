#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2 全栈真实推理（DGX 端）
  A. RT-DETR-L —— 真正的 Detection Transformer（HGNetV2 backbone + Transformer
     Encoder + Decoder），逐帧检测冲咖啡第一人称视频；
  B. Qwen3-VL:30B-A3B-Instruct —— 经 Ollama /api/generate 对 5 个动作阶段关键帧
     做真实中文场景描述；
  C. 融合输出：把检测 → 风险规则 → 骨传导提示 / 触觉事件 写成 JSON，
     供本地渲染脚本消费。
所有输出均为真实模型推理结果，非预设值。
"""
import argparse
import base64
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import RTDETR

HOME = Path.home() / "ai-glasses-challenge"
VIDEO = HOME / "data" / "coffee" / "episode.mp4"
WEIGHT = HOME / "models" / "rtdetr-l.pt"
OUT = HOME / "v2"
OLLAMA = "http://127.0.0.1:11434/api/generate"
VLM_MODEL = "qwen3-vl:30b-a3b-instruct"

# 冲咖啡动作阶段（秒，源自原视频观察：开盖→取罐→倾倒→搅拌→清洗）
STAGES = [
    (0.0, 6.0, "场景建立", "观察台面与器具"),
    (6.0, 13.0, "开盖取罐", "识别咖啡罐与杯"),
    (13.0, 22.0, "倾倒冲调", "追踪液体与容器"),
    (22.0, 29.0, "搅拌完成", "确认搅拌动作"),
    (29.0, 36.0, "清洗收尾", "定位水槽"),
]
SLOW = 1.68  # 渲染时慢放系数（35.7s 源视频 -> 60s 展示）
# 近距离风险类别（用于触觉与骨传导提示）
RISK_CLASSES = {"person", "bottle", "cup", "knife", "sink"}


def stage_at(t: float):
    for i, (a, b, name, desc) in enumerate(STAGES):
        if a <= t < b:
            return i
    return len(STAGES) - 1


def run_detection(conf: float = 0.25):
    """RT-DETR 逐帧真实检测"""
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    model = RTDETR(str(WEIGHT))

    records, latencies = [], []
    i = 0
    t_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        res = model(frame, conf=conf, verbose=False)[0]
        latencies.append((time.time() - t0) * 1000.0)
        boxes = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            cid = int(b.cls[0])
            boxes.append({
                "cls": model.names[cid],
                "cls_id": cid,
                "conf": round(float(b.conf[0]), 4),
                "bbox": [round(x1, 1), round(y1, 1),
                         round(x2 - x1, 1), round(y2 - y1, 1)],
            })
        records.append({
            "i": i,
            "t": round(i / fps, 3),
            "stage": stage_at(i / fps),
            "detections": boxes,
        })
        i += 1
        if i % 200 == 0:
            print(f"[DET] {i}/{n_total}  boxes={sum(len(r['detections']) for r in records)}",
                  flush=True)
    cap.release()
    latencies.sort()
    cls_counter = Counter(x["cls"] for r in records for x in r["detections"])
    stats = {
        "model": "RT-DETR-L (Detection Transformer: HGNetV2 backbone + "
                 "Transformer Encoder + Decoder)",
        "weight": str(WEIGHT),
        "n_frames": i,
        "source_fps": round(fps, 2),
        "resolution": [w, h],
        "conf_thresh": conf,
        "n_boxes": sum(len(r["detections"]) for r in records),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
        "p50_latency_ms": round(latencies[len(latencies) // 2], 2),
        "p95_latency_ms": round(latencies[int(len(latencies) * 0.95)], 2),
        "fps_measured": round(1000.0 / (sum(latencies) / len(latencies)), 1),
        "wall_clock_s": round(time.time() - t_start, 1),
        "class_counts": dict(cls_counter.most_common()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "detr_dets.json", "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "records": records}, f, ensure_ascii=False)
    print("[DET] DONE", json.dumps(stats, ensure_ascii=False)[:400], flush=True)
    return stats


def run_vlm(times=(3.0, 9.0, 17.0, 25.0, 32.0)):
    """Qwen3-VL 对关键帧真实中文描述（Ollama）"""
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    captions = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = (
            "这是AI智能眼镜的第一人称视角画面。请用一句中文描述画面中"
            "正在进行的动作和可见物体，不超过30字，只输出描述本身。"
        )
        payload = {
            "model": VLM_MODEL,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
        }
        req = urllib.request.Request(
            OLLAMA,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.load(r)
        caption = data.get("response", "").strip()
        captions.append({
            "t": t,
            "stage": stage_at(t),
            "caption": caption,
            "latency_s": round(time.time() - t0, 2),
            "model": VLM_MODEL,
        })
        print(f"[VLM] t={t:.0f}s -> {caption[:60]}", flush=True)
    cap.release()
    with open(OUT / "vlm_captions.json", "w", encoding="utf-8") as f:
        json.dump({"model": VLM_MODEL, "captions": captions}, f,
                  ensure_ascii=False, indent=1)
    return captions


def fuse(dets_path: Path, vlm_path: Path):
    """检测→风险→骨传导/触觉 事件融合（真实规则，非预设文案）"""
    det = json.load(open(dets_path, encoding="utf-8"))
    vlm = json.load(open(vlm_path, encoding="utf-8"))
    records = det["records"]
    cap_map = {int(c["t"]): c["caption"] for c in vlm["captions"]}

    events = []
    for r in records:
        t = r["t"]
        boxes = r["detections"]
        top = max(boxes, key=lambda b: b["conf"]) if boxes else None
        risks = [b for b in boxes if b["cls"] in RISK_CLASSES and b["conf"] >= 0.45]
        # 骨传导：只在阶段切换或出现高置信风险时播报（避免长句持续输出）
        stage = stage_at(t)  # 用修正后的时间轴重算
        is_stage_start = abs(t - STAGES[stage][0]) < 0.25
        audio = None
        if is_stage_start:
            audio = f"{STAGES[stage][2]}：{STAGES[stage][3]}"
        elif risks and int(t) % 5 == 0:
            c = risks[0]["cls"]
            audio = f"检测到{ {'person':'行人','bottle':'瓶子','cup':'杯子','knife':'刀具','sink':'水槽'}.get(c,c)}"
        # 触觉：高置信近距目标 → 短振；多目标 → 双振
        vibration = 0
        if top and top["conf"] >= 0.75:
            vibration = 1 if len(risks) < 3 else 2
        events.append({
            "t": t,
            "stage": stage,
            "n_det": len(boxes),
            "top_cls": top["cls"] if top else None,
            "top_conf": top["conf"] if top else 0.0,
            "bone_audio": audio,
            "vibration": vibration,
            "vlm_caption": cap_map.get(int(t)),
        })
    out = {
        "detector": det["stats"]["model"],
        "vlm": vlm["model"],
        "stages": [{"a": a, "b": b, "name": n, "desc": d} for a, b, n, d in STAGES],
        "events": events,
        "summary": {
            "n_events": len(events),
            "n_bone_prompts": sum(1 for e in events if e["bone_audio"]),
            "n_vibrations": sum(1 for e in events if e["vibration"]),
            "n_vlm_captions": len(vlm["captions"]),
        },
    }
    with open(OUT / "fusion_events.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("[FUSE] DONE", json.dumps(out["summary"], ensure_ascii=False), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--vlm", action="store_true")
    ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all or args.detect:
        run_detection()
    if args.all or args.vlm:
        run_vlm()
    if args.all or args.fuse:
        fuse(OUT / "detr_dets.json", OUT / "vlm_captions.json")


if __name__ == "__main__":
    main()
