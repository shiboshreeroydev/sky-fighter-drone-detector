# Accuracy design — fighter jet & drone tracking

## Honest truth first
**100% accuracy does not exist** in real-world detection/tracking — not
for this software, not for military systems. A drone 800 m away is a
few pixels; fog, glare, birds and compression artifacts all cause
misses and false alarms. Anyone promising 100% is selling a toy.
What real engineering does: measure accuracy (mAP, MOTA, ID switches),
then push it as high as physics and data allow. This file is that design.

## The accuracy stack in this project
1. **Real SORT tracker** (`sky_detector/sort_tracker.py`) — Bewley et al.
   2016: 7-dim Kalman state [u,v,s,r,u̇,v̇,ṡ], IoU + Hungarian
   association, per-class tuning (jets fast/short memory, drones
   erratic/long memory), label gating (a drone can never steal a jet
   track), two-stage ByteTrack-style low-confidence recovery.
2. **Many real datasets** (`datasets/registry.json`) — Air Military
   Vehicle (74 aircraft types), Military Aircraft Detection (102
   types), DUT Anti-UAV (10k images), Drone-vs-Bird, Anti-UAV RGB+
   thermal, Det-Fly, VisDrone, UAVDT, AI-TOD. Merge them into one
   Jet/Drone/Bird set with `tools/download_datasets.py --merge`.
3. **Synthetic augmentation** (`tools/generate_dataset.py`) — unlimited
   labelled jets/drones/birds at every scale/weather/angle to fill the
   gaps real data misses (tiny distant drones, night, fog).
4. **Bird class** — the #1 drone false alarm is birds. Training Bird as
   its own class is how real anti-UAV systems cut false alarms.
5. **Tiled inference** (`YoloDetector.detect_tiled`) — SAHI-style
   slicing so tiny distant drones become large in their tile.
6. **Training recipe** (`tools/train.py`) — yolov8m/l/x, imgsz
   1024-1280, mosaic/mixup/copy-paste, cosine LR, label smoothing.
7. **Measured, not claimed** (`tools/evaluate.py`) — MOTA / ID switches
   / recall benchmark with detector noise + occlusions. Run it before
   and after every tuning change.

## Realistic targets
| Setup | Expected |
|---|---|
| Stock yolov8n, webcam (class 0/2 proxy) | demo only, jets≈"person" proxy |
| yolov8m trained on merged real+synthetic, imgsz 1024 | mAP50 ~0.85-0.93 on held-out data |
| yolov8x + tiled inference + thermal camera | best achievable; still not 100% |
| SORT tracking on good detections | MOTA >0.90 in benchmark (tools/evaluate.py) |

## To reach maximum accuracy on YOUR camera
1. Record 2-4 hours from your actual camera (your sky, your angles).
2. Label jets/drones/birds (Roboflow / CVAT), export YOLO format.
3. Merge with the registry datasets + 10k synthetic images.
4. Train yolov8l/x at imgsz 1280, evaluate, iterate on failure cases.
5. Calibrate `pixels_per_meter`, draw your real restricted zones.
