# -*- coding: utf-8 -*-
"""DGX:YOLO11n 对第一人称冲咖啡连续视频逐帧真实推理,导出检测 JSON."""
import cv2, json, time, os, argparse
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument('--video', default=os.path.expanduser('~/ai-glasses-challenge/data/coffee/episode.mp4'))
p.add_argument('--out', default=os.path.expanduser('~/ai-glasses-challenge/outputs/coffee_dets.json'))
p.add_argument('--conf', type=float, default=0.22)
p.add_argument('--weight', default=os.path.expanduser('~/sop-platform/model-store/yolo11n.pt'))
a = p.parse_args()

model = YOLO(a.weight)
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f'VIDEO fps={fps:.2f} frames={n} size={w}x{h}', flush=True)

records = []
t0 = time.time()
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = model(frame, conf=a.conf, verbose=False)[0]
    dets = []
    if r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for (x0, y0, x1, y1), cf, ci in zip(xyxy, conf, cls):
            dets.append({'bbox': [float(x0), float(y0), float(x1), float(y1)],
                         'conf': float(cf), 'cls': model.names[int(ci)]})
    records.append({'i': i, 't': round(i / fps, 4), 'detections': dets})
    i += 1
    if i % 200 == 0:
        print(f'  infer {i}/{n}  {i/(time.time()-t0):.1f} fps', flush=True)
cap.release()
dt = time.time() - t0
out = {'video': a.video, 'fps': fps, 'n_frames': n, 'w': w, 'h': h,
       'conf_thresh': a.conf, 'weight': a.weight,
       'mean_latency_ms': round(dt / max(i, 1) * 1000, 3),
       'fps_measured': round(i / dt, 2), 'records': records}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False)
nb = sum(len(r['detections']) for r in records)
print(f'DONE frames={i} boxes={nb} mean_fps={i/dt:.1f} latency={dt/i*1000:.2f}ms', flush=True)
