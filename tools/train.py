#!/usr/bin/env python3
"""Train a high-accuracy Jet/Drone/Bird YOLO model.

Accuracy design (see ACCURACY.md — 100% is not physically possible,
this is how you get as close as real systems get):
  * bigger model (yolov8m/l/x) + larger image size for tiny drones
  * strong augmentation (mosaic, mixup, copy-paste, HSV, flip)
  * cosine LR, label smoothing, early stopping on mAP50-95
  * export best.pt + ONNX, then point config.json "model" at it and
    set class_map {"0": "Jet", "1": "Drone", "2": "Bird"}

    python tools/train.py --data datasets/synthetic/data.yaml --epochs 100
    python tools/train.py --data datasets/merged/data.yaml --model yolov8l.pt --imgsz 1280
"""
from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="YOLO data.yaml")
    ap.add_argument("--model", default="yolov8m.pt",
                    help="yolov8n/s/m/l/x.pt — bigger = more accurate, slower")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024,
                    help="1280 helps tiny distant drones")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="0 = first GPU, cpu, or blank=auto")
    ap.add_argument("--name", default="jet-drone")
    args = ap.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Install first: pip install -r requirements.txt")
        return 1
    model = YOLO(args.model)
    results = model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device or None, name=args.name,
        optimizer="AdamW", lr0=0.001, cos_lr=True, label_smoothing=0.05,
        mosaic=1.0, mixup=0.15, copy_paste=0.3, hsv_h=0.02, hsv_s=0.7,
        hsv_v=0.4, fliplr=0.5, degrees=10, scale=0.6, patience=25,
        save_period=10, plots=True, val=True)
    print(f"\nBest weights: {results.save_dir}/weights/best.pt")
    metrics = model.val(data=args.data, imgsz=args.imgsz)
    print(f"mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}  "
          f"precision={metrics.box.mp:.4f}  recall={metrics.box.mr:.4f}")
    model.export(format="onnx", imgsz=args.imgsz, simplify=True)
    print('Next: set config.json "model" to best.pt and '
          '"class_map": {"0": "Jet", "1": "Drone", "2": "Bird"}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
