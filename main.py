#!/usr/bin/env python3
"""Advanced Sky Fighter Jet and Drone Detector — entry point.

Examples:
    python main.py                      # GUI, Demo Sky source
    python main.py --source webcam      # GUI, webcam + YOLOv8
    python main.py --source video       # GUI, pick a video file
    python main.py --model best.pt      # custom-trained YOLO weights
    python main.py --headless-demo 300  # no GUI: run 300 demo frames, print stats
"""
from __future__ import annotations

import argparse
import logging
import sys

from sky_detector.gui import run, setup_logging


def headless_demo(frames: int) -> int:
    """Run the full pipeline without a GUI (CI / smoke test)."""
    from sky_detector.detector import DemoSky
    from sky_detector.engine import SurveillanceEngine

    setup_logging()
    sky = DemoSky()
    engine = SurveillanceEngine()
    for i in range(frames):
        _frame, detections = sky.next_frame()
        engine.process(detections)
        if i % 60 == 59 and engine.tracks:
            engine.lock_highest_threat()
            engine.fire()
    stats = engine.stats()
    print(f"Headless demo: {frames} frames")
    print(f"  Active tracks : {stats['tracks']} "
          f"(jets {stats['jets']}, drones {stats['drones']})")
    print(f"  Score         : {stats['score']}")
    print(f"  Shots / hits  : {stats['shots']} / {stats['hits']} "
          f"(accuracy {stats['accuracy']:.0%})")
    print(f"  Events logged : {len(engine.events)}")
    for event in engine.events[-5:]:
        print("   ", event.line())
    return 0


def run_api(port: int) -> int:
    """Demo engine + live API server (Ctrl+C to stop)."""
    import time

    from sky_detector.api import ApiServer
    from sky_detector.detector import DemoSky
    from sky_detector.engine import SurveillanceEngine

    setup_logging()
    sky = DemoSky()
    engine = SurveillanceEngine()
    server = ApiServer(engine, port=port)
    print(f"Live API: {server.start()}")
    print("Endpoints: /status /tracks /events /report  (Ctrl+C to stop)")
    try:
        while True:
            _frame, detections = sky.next_frame()
            engine.process(detections)
            if engine.tracks and len(engine.missiles) == 0:
                engine.lock_highest_threat()
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        server.stop()
        print("API stopped.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Advanced Sky Fighter Jet and Drone Detector "
                    "(YOLOv8 + SORT + Tkinter + radar)")
    parser.add_argument("--source", choices=["demo", "webcam", "video"],
                        default="demo", help="initial video source (default: demo)")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLO weights file (default: yolov8n.pt, auto-downloads)")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="detection confidence threshold (default: 0.35)")
    parser.add_argument("--headless-demo", type=int, metavar="FRAMES",
                        help="run the demo pipeline without GUI for N frames")
    parser.add_argument("--api", type=int, metavar="PORT",
                        help="run demo engine + live status API on PORT (no GUI)")
    args = parser.parse_args(argv)

    if args.headless_demo:
        return headless_demo(args.headless_demo)
    if args.api:
        return run_api(args.api)
    try:
        run(initial_source=args.source, model_path=args.model, confidence=args.conf)
    except Exception:
        logging.getLogger("sky_detector").exception("Fatal error")
        print("Fatal error — see logs/sky_detector.log", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
