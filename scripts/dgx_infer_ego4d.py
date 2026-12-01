#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DGX 端：真实 Ego4D 第一人称数据集 + YOLO11n 真实推理
在 spark-a8d2 上运行（isaacsim-venv，ultralytics 8.4.224）

流程：
1. 读 data/ego4d/shard00.parquet（weikaih/ego4d-random-views-20k，真实 Ego4D 第一人称帧）
2. YOLO11n（~/sop-platform/model-store/yolo11n.pt，COCO 80 类官方权重）逐帧推理
3. 导出：
   - outputs/real_dets.json   每帧真实检测框（cls/conf/bbox）
   - outputs/real_frames/     抽出的真实眼镜视角帧（PNG）
   - outputs/infer_stats.json 真实速度/检出统计

用法（DGX）：
  source ~/isaacsim-venv/bin/activate
  python ~/ai-glasses-challenge/scripts/dgx_infer_ego4d.py --n 480 --conf 0.25
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path.home() / "ai-glasses-challenge"
DATA = ROOT / "data/ego4d/shard00.parquet"
OUT = ROOT / "outputs"
FRAMES = OUT / "real_frames"
WEIGHT = Path.home() / "sop-platform/model-store/yolo11n.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=480, help="推理帧数")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--save_every", type=int, default=1, help="每 N 帧保存一张图")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(str(WEIGHT))
    print(f"[model] {WEIGHT}  names={len(model.names)}")

    print(f"[data] read parquet {DATA}")
    df = pd.read_parquet(DATA)
    print(f"[data] rows={len(df)} cols={list(df.columns)}")
    n = min(args.n, len(df))
    df = df.head(n)

    dets = []
    timings = []
    det_count = 0
    cls_counter = {}

    for i in range(n):
        row = df.iloc[i]
        img = row["image"]
        # HF parquet image 列是 {'bytes': ..., 'path': ...} dict
        if isinstance(img, dict):
            import io
            img = Image.open(io.BytesIO(img["bytes"]))
        elif not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        # 1024x1024 -> 640 保持比例放大后再缩，YOLO imgsz=640
        t0 = time.perf_counter()
        results = model.predict(img, imgsz=640, conf=args.conf, iou=args.iou,
                                verbose=False, device="cuda")
        dt = (time.perf_counter() - t0) * 1000
        timings.append(dt)

        r = results[0]
        boxes = []
        if r.boxes is not None and len(r.boxes) > 0:
            for b in r.boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                cls_id = int(b.cls[0].cpu().item())
                conf = float(b.conf[0].cpu().item())
                name = model.names[cls_id]
                boxes.append({"cls": name, "conf": round(conf, 4),
                              "bbox": [round(v, 1) for v in xyxy]})  # 原图像素坐标
                cls_counter[name] = cls_counter.get(name, 0) + 1
        det_count += len(boxes)

        dets.append({
            "idx": i,
            "frame_id": str(row.get("frame_id", "")),
            "video_uid": str(row.get("video_uid", "")),
            "frame_idx": int(row.get("frame_idx", i)),
            "image_w": img.width,
            "image_h": img.height,
            "detections": boxes,
        })

        if i % args.save_every == 0:
            img.save(FRAMES / f"frame_{i:05d}.png", compress_level=1)

        if i % 60 == 0:
            print(f"[infer] {i}/{n}  {dt:.1f}ms  dets={len(boxes)}")

    stats = {
        "dataset": "weikaih/ego4d-random-views-20k (真实 Ego4D 第一人称帧)",
        "source": "https://hf-mirror.com/datasets/weikaih/ego4d-random-views-20k",
        "model": str(WEIGHT),
        "model_task": "detect",
        "classes": len(model.names),
        "frames": n,
        "conf": args.conf,
        "iou": args.iou,
        "total_detections": det_count,
        "mean_det_per_frame": round(det_count / max(n, 1), 2),
        "mean_latency_ms": round(float(np.mean(timings)), 2),
        "p50_latency_ms": round(float(np.percentile(timings, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(timings, 95)), 2),
        "fps": round(1000.0 / max(float(np.mean(timings)), 1e-6), 1),
        "top_classes": dict(sorted(cls_counter.items(), key=lambda x: -x[1])[:20]),
        "frames_dir": str(FRAMES),
    }

    with open(OUT / "real_dets.json", "w", encoding="utf-8") as f:
        json.dump(dets, f, ensure_ascii=False, indent=1)
    with open(OUT / "infer_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[done] stats:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
