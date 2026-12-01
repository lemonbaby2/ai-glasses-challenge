# -*- coding: utf-8 -*-
"""下载真实第一人称数据集（HF-Mirror，国内可达）."""
import argparse, os, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

COFFEE_BASE = "https://hf-mirror.com/datasets/MangeshDamre/make_instant_coffee_egocentric/resolve/main"
EGO_BASE = "https://hf-mirror.com/datasets/weikaih/ego4d-random-views-20k/resolve/main"


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[skip] {dest} ({dest.stat().st_size/1024**2:.1f} MB)")
        return
    print(f"[get] {url}\n   -> {dest}")
    cmd = ["curl", "-sL", "--retry", "3", "-o", str(dest), url]
    if os.name != "nt":
        cmd.insert(1, "--noproxy")
        cmd.insert(2, "*")
    subprocess.run(cmd, check=True)
    print(f"[done] {dest.stat().st_size/1024**2:.1f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--what", choices=["coffee", "ego4d", "all"], default="coffee")
    a = p.parse_args()

    if a.what in ("coffee", "all"):
        d = DATA / "coffee"
        download(f"{COFFEE_BASE}/videos/chunk-000/observation.images.cam_ego/episode_000000.mp4",
                 d / "episode.mp4")
        for f in ("meta/tasks.jsonl", "meta/episodes.jsonl", "meta/info.json",
                  "data/chunk-000/episode_000000.parquet"):
            download(f"{COFFEE_BASE}/{f}", d / f)

    if a.what in ("ego4d", "all"):
        d = DATA / "ego4d"
        download(f"{EGO_BASE}/data/train-00000-of-00042.parquet", d / "train-00000.parquet")
        print("[note] 1/42 shard = ~477 frames; full dataset needs 42 shards")


if __name__ == "__main__":
    main()
