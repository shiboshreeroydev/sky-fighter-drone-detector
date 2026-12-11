# Advanced Sky Fighter Jet and Drone Detector — v4.0 Accuracy Edition

Real-time object detection and tracking system for identifying fighter
jets and drones from a webcam feed. It combines **YOLOv8** object
detection, the **SORT** tracking algorithm, and a **Tkinter GUI** with a
live video feed, a radar-style canvas, simulated targeting/firing, and
full event logging — an interactive sky surveillance simulation.

Built by **Shiboshree Roy**.

## Features

### v4.0 Accuracy Edition
- **🎯 Real SORT tracker** (`sky_detector/sort_tracker.py`) — Bewley et al.
  2016: 7-dim Kalman state, IoU + Hungarian association, per-class tuning
  for fast jets vs erratic drones, label gating, two-stage recovery.
  Benchmark: **MOTA 0.89, recall 0.90** under detector noise/occlusion
  (`python tools/evaluate.py`)
- **🗂 Many real datasets** (`datasets/registry.json`) — Air Military
  Vehicle (74 aircraft types), Military Aircraft Detection (102 types),
  DUT Anti-UAV (10k), Drone-vs-Bird, Anti-UAV thermal, Det-Fly,
  VisDrone, UAVDT, AI-TOD + merge tool (`tools/download_datasets.py`)
- **🧪 Synthetic dataset generator** (`tools/generate_dataset.py`) —
  unlimited labelled Jet/Drone/Bird images, all weathers/scales;
  300-image sample included, generate 10,000+ for training
- **🏋 Training pipeline** (`tools/train.py`) — yolov8m/l/x, imgsz
  1024-1280, mosaic/mixup/copy-paste, ONNX export
- **🔍 Tiled inference** for tiny distant drones (SAHI-style)
- **📐 ACCURACY.md** — honest accuracy design: why 100% is impossible
  and how real systems get as close as physics allows

### v3.0 Real-World Edition
- **📷 IP camera RTSP** source (`rtsp://user:pass@192.168.1.10:554/stream`)
  with auto-reconnect, plus webcam index support — not just a laptop webcam
- **🚫 Restricted zones** — draw polygon zones in `config.json`; entering one
  fires an ALERT (zone drawn red on the feed)
- **🔢 Counting line** — in/out counts per class (Jet/Drone) as targets cross
- **🏎 Calibrated speed** in km/h (`pixels_per_meter` in config) + heading
- **🗄 SQLite audit database** (`logs/sky_detector.db`) — every event and
  per-second track snapshots, queryable SQL history
- **🔔 Webhook alerts** — POST JSON to Slack/Discord/Telegram/your server on
  ALERT/DESTROYED (`webhook_url` in config), optional sound beep
- **📸 Evidence snapshots** — annotated JPG + JSON metadata auto-saved to
  `evidence/` on every alert
- **📡 Live MJPEG stream** at `/stream.mjpg` + `/counts` endpoint +
  optional **API token auth** (`api_token` in config)
- **FPS meter** and headless server mode (`python main.py --api 8765`)
  for running on a Raspberry Pi / mini-PC with no monitor

### v2.0 Power Pack
- **3 weapons** — 🔫 Gun (instant, 1 dmg), 🚀 **homing missile** (steering,
  proximity fuse, smoke trail, 2 dmg; jets deploy **flares** to decoy it),
  ⚡ **EMP pulse** (destroys all drones, 8 s recharge)
- **Target HP** — Jet 3 HP, Drone 1 HP, HP bars on every track
- **Auto-Lock** (highest threat) and **Auto-Fire** modes
- **Danger-zone + HIGH-threat alerts** with red alert banner
- **🌙 Night/IR mode** filter for any source
- **Weather simulation** in Demo Sky — day / night / fog / rain, affecting
  detection confidence and dropouts like a real sensor
- **⏺ GIF recording** of the annotated feed, **📊 session report**
  (HTML + JSON with kills, accuracy, heatmap, full event table)
- **🌐 Live API** — `GET /status /tracks /events /report`
  (`python main.py --api 8765`, or the API button in the GUI)
- **Two-stage tracker association** (ByteTrack-style): confident detections
  claim tracks first, low-confidence ones recover tracks instead of
  duplicating them; YOLO runs on GPU automatically when available


- **Real-time video feed** — webcam, video file, or built-in Demo Sky simulation
- **Object detection via YOLOv8** (`ultralytics` library), confidence slider
- **Object tracking using SORT** — Kalman filter + IoU association, stable
  track IDs, velocity estimation, motion trails, predicted-position marker
- **Classification** — Jets (YOLO class `0`), Drones (YOLO class `2` proxy),
  configurable in `config.json`
- **Threat grading** — LOW / MEDIUM / HIGH per track
- **Simulated targeting and firing** — click a target or press `L` to lock,
  `Space` to fire: tracer, explosion effect, score (Jet 300 / Drone 150),
  ammo, reload (`R`), accuracy stats
- **Radar visualization** — sweeping radar canvas with live blips for every
  tracked object, locked target highlighted
- **Tkinter GUI** — status bar, FPS, target list (click to lock), event log,
  screenshot capture, CSV log export, quit (`Q`)
- **Robust error handling and logging** — Python `logging` to console and
  `logs/sky_detector.log`; missing webcam/model falls back gracefully
- **Demo mode** — synthetic sky with jets and drones (jitter + dropouts) so
  the full pipeline runs with **no webcam and no model download**
- **Motion fallback** — if `ultralytics` is not installed, webcam mode uses
  OpenCV background subtraction so tracking/radar/firing still work

## Quick start

### Windows
1. Double-click **`install.bat`** once (installs numpy, Pillow, OpenCV, ultralytics).
2. Double-click **`run.bat`**.

Demo mode only needs numpy + Pillow; `run.bat` works even before install
if those two are present.

### Linux / macOS
```bash
pip install -r requirements.txt
python3 main.py                 # GUI, Demo Sky
python3 main.py --source webcam # GUI, webcam + YOLOv8
```

### Command line
```bash
python main.py --source demo|webcam|video
python main.py --model best.pt        # your own trained YOLO weights
python main.py --conf 0.5             # confidence threshold
python main.py --headless-demo 300    # no GUI: run pipeline, print stats
python main.py --api 8765             # demo engine + live API, no GUI
```

First webcam run downloads `yolov8n.pt` automatically (needs internet once).

## Controls

| Action | Control |
|---|---|
| Lock nearest target | `L` or LOCK button, or click a target / list row |
| Fire | `Space` or FIRE button |
| Reload | `R` |
| Quit | `Q` |

## Project structure

```
sky-fighter-drone-detector/
├── main.py                  # entry point + CLI
├── config.json              # model + class mapping (0=Jet, 2=Drone)
├── requirements.txt
├── run.bat / install.bat    # Windows launchers
├── run.sh                   # Linux/macOS launcher
├── sky_detector/
│   ├── models.py            # Detection / Track / Event dataclasses
│   ├── tracker.py           # SORT: Kalman filter + IoU association
│   ├── detector.py          # YOLOv8, motion fallback, Demo Sky simulation
│   ├── engine.py            # weapons/alerts/analytics/report/CSV export
│   ├── api.py               # live API + MJPEG stream (stdlib)
│   ├── storage.py           # SQLite audit database
│   ├── alerts.py            # webhook + sound alerts
│   └── gui.py               # Tkinter GUI, radar, capture thread
├── tests/test_detector.py   # 34 headless tests
├── logs/                    # sky_detector.log + exported event CSVs
└── screenshots/             # captured frames
```

## Custom jet/drone model

The default mapping uses stock YOLO classes as proxies (0 = Jet,
2 = Drone). To use a model trained on real jets/drones, put your weights
in the project folder, set `"model"` and the class ids in `config.json`,
and run — no code changes needed.

## Tests

```bash
python -m unittest discover -s tests -v   # 34 tests, no GUI/webcam needed
python main.py --headless-demo 300
```

## Use cases

- Educational tool for computer vision and multi-object tracking
- Prototype for military simulation games or airspace surveillance
- Custom object-tracking interface for hobby drone detection

> Simulated firing is a visual/log effect only — this is an educational
> computer-vision project.
