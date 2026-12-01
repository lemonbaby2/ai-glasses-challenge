#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DGX 端：用真实 Ego4D 第一人称数据微调 YOLO11n（自标注蒸馏训练）

数据：weikaih/ego4d-random-views-20k 真实帧（477 张，已下载）
标注：YOLO11n 官方权重在这些真实帧上的推理结果 → 转成 YOLO 格式标签
训练：YOLO11n 在这些真实第一人称数据上 fine-tune 15 epochs
验证：训练前后在同一批真实数据上对比 mAP50

⚠️ 诚实声明：这是「自标注蒸馏」(pseudo-label distillation)，不是人工标注真值。
   目的是让模型适应第一人称视角分布（ego-domain adaptation），
   不能当作在人工标注 benchmark 上的精度结论。

用法（DGX）：
  source ~/isaacsim-venv/bin/activate
  python ~/ai-glasses-challenge/scripts/dgx_train_ego4d.py --epochs 15
"""
import os
import sys
import json
import shutil
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path.home() / "ai-glasses-challenge"
DATA = ROOT / "data/ego4d/shard00.parquet"
WORK = ROOT / "train_ego4d"
WEIGHT = Path.home() / "sop-platform/model-store/yolo11n.pt"


def build_dataset(n_train=360, n_val=100, conf=0.25):
    """把真实 Ego4D 帧 + YOLO11n 推理框转成 YOLO 训练格式。"""
    from ultralytics import YOLO
    model = YOLO(str(WEIGHT))
    names = model.names
    id_by_name = {v: k for k, v in names.items()}

    for split in ("train", "val"):
        (WORK / split / "images").mkdir(parents=True, exist_ok=True)
        (WORK / split / "labels").mkdir(parents=True, exist_ok=True)
        # 清旧缓存（上一轮6列标签产生的损坏cache）
        for c in (WORK / split / "labels.cache", WORK / split / "labels" / "labels.cache"):
            if c.exists():
                c.unlink()

    df = pd.read_parquet(DATA)
    n = min(n_train + n_val, len(df))
    df = df.head(n)

    counts = {"train": 0, "val": 0, "boxes": 0}
    for i in range(n):
        row = df.iloc[i]
        img = row["image"]
        if isinstance(img, dict):
            import io
            img = Image.open(io.BytesIO(img["bytes"]))
        img = img.convert("RGB")
        split = "train" if i < n_train else "val"
        idx = counts[split]
        stem = f"{split}_{idx:04d}"
        img.save(WORK / split / "images" / f"{stem}.jpg", quality=92)

        # 真实推理 → pseudo label
        r = model.predict(img, imgsz=640, conf=conf, iou=0.45, verbose=False, device="cuda")[0]
        lines = []
        if r.boxes is not None:
            for b in r.boxes:
                cid = int(b.cls[0].cpu().item())
                cname = names[cid]
                # 只保留出现频次够的类别，减少噪声
                xyxy = b.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = xyxy
                cx = (x1+x2)/2/img.width
                cy = (y1+y2)/2/img.height
                bw = (x2-x1)/img.width
                bh = (y2-y1)/img.height
                cf = float(b.conf[0].cpu().item())
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")  # YOLO 训练只认5列
                counts["boxes"] += 1
        (WORK / split / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts[split] += 1
        if i % 80 == 0:
            print(f"[build] {i}/{n} {split} rows={len(lines)}")

    data_yaml = WORK / "data.yaml"
    cls_lines = "\n".join(f"  {i}: {name}" for i, name in names.items())
    data_yaml.write_text(
        f"path: {WORK}\ntrain: train/images\nval: val/images\n\n"
        f"nc: {len(names)}\nnames:\n{cls_lines}\n", encoding="utf-8")
    print(f"[build] dataset: {counts}")
    print(f"[build] yaml: {data_yaml}")
    return data_yaml, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    from ultralytics import YOLO

    data_yaml, counts = build_dataset()
    result = {"dataset": "weikaih/ego4d-random-views-20k (真实第一人称帧)",
              "label_source": "YOLO11n pseudo-label (自标注蒸馏，非人工真值)",
              "counts": counts, "epochs": args.epochs}

    # 训练前基线（在自建 val 上）
    print("[eval] baseline (before fine-tune)")
    m0 = YOLO(str(WEIGHT))
    base = m0.val(data=str(data_yaml), imgsz=args.imgsz, verbose=False)
    result["map50_before"] = round(float(np.asarray(base.box.ap50).flat[0]), 4)
    result["map50_95_before"] = round(float(np.asarray(base.box.ap).flat[0]), 4)
    print(f"[eval] before mAP50={result['map50_before']}")

    # 微调
    print(f"[train] YOLO11n fine-tune {args.epochs} epochs on REAL Ego4D frames")
    m = YOLO(str(WEIGHT))
    train = m.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, device="cuda", lr0=0.001,
                    project=str(WORK / "runs"), name="ego4d_ft",
                    exist_ok=True, verbose=False, plots=True,
                    save=True, patience=0)
    best = Path(train.save_dir) / "weights" / "best.pt"
    result["best_weights"] = str(best) if best.exists() else str(Path(train.save_dir)/"weights"/"last.pt")

    # 训练后
    print("[eval] after fine-tune")
    m1 = YOLO(result["best_weights"])
    after = m1.val(data=str(data_yaml), imgsz=args.imgsz, verbose=False)
    result["map50_after"] = round(float(np.asarray(after.box.ap50).flat[0]), 4)
    result["map50_95_after"] = round(float(np.asarray(after.box.ap).flat[0]), 4)
    print(f"[eval] after mAP50={result['map50_after']}")

    (ROOT / "outputs").mkdir(exist_ok=True)
    out = ROOT / "outputs" / "train_stats.json"
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[done]", json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
