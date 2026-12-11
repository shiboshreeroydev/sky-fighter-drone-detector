"""Tkinter GUI: live feed + radar + target list + event log + firing."""
from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np

from .api import ApiServer
from .detector import DemoSky, MotionDetector, YoloDetector
from .alerts import AlertManager
from .engine import SurveillanceEngine
from .storage import EventDatabase

log = logging.getLogger("sky_detector.gui")

ROOT = Path(__file__).resolve().parent.parent
FRAME_W, FRAME_H = 960, 540
DISPLAY_W, DISPLAY_H = 800, 450

COLORS = {"Jet": "#ff4757", "Drone": "#ffa502"}


def setup_logging() -> None:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "sky_detector.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def load_config() -> dict:
    path = ROOT / "config.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("config.json unreadable (%s), using defaults", exc)
    return {}


class CaptureWorker(threading.Thread):
    """Reads frames + runs detection off the GUI thread."""

    def __init__(self, source: str, video_path: str | None, model_path: str,
                 confidence: float, class_map: dict[int, str],
                 out_queue: "queue.Queue", status_queue: "queue.Queue",
                 weather: str = "day"):
        super().__init__(daemon=True, name="capture-worker")
        self.source = source
        self.video_path = video_path
        self.model_path = model_path
        self.confidence = confidence
        self.class_map = class_map
        self.out_queue = out_queue
        self.status_queue = status_queue
        self.weather = weather
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def _status(self, text: str) -> None:
        self.status_queue.put(text)

    def run(self) -> None:
        try:
            if self.source == "demo":
                self._run_demo()
            else:
                self._run_camera()
        except Exception as exc:  # never let the worker kill the GUI silently
            log.exception("Capture worker failed")
            self._status(f"⚠ Capture error: {exc}")

    def _push(self, frame, detections) -> None:
        # Never drop detections: the tracker/missiles need every step.
        # The GUI processes all queued detections and renders the latest.
        try:
            self.out_queue.put_nowait((frame, detections))
        except queue.Full:
            pass

    def _run_demo(self) -> None:
        sky = DemoSky(FRAME_W, FRAME_H, weather=self.weather)
        self._status(f"▶ Demo sky simulation running — weather: {self.weather}")
        while not self.stop_event.is_set():
            started = time.time()
            sky.weather = self.weather
            frame, detections = sky.next_frame()
            detections = [d for d in detections if d.confidence >= self.confidence]
            self._push(frame, detections)
            time.sleep(max(0.0, 1 / 30 - (time.time() - started)))

    def _run_camera(self) -> None:
        try:
            import cv2
        except ImportError:
            self._status("⚠ OpenCV not installed — run install.bat / pip install -r "
                         "requirements.txt, or use Demo mode.")
            return
        if self.source == "webcam":
            source = 0
        elif self.source.startswith("rtsp://") or self.source.startswith("http"):
            source = self.source  # IP camera stream
        elif self.source.isdigit():
            source = int(self.source)  # webcam index
        else:
            source = self.video_path
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self._status(f"⚠ Could not open {'webcam' if self.source == 'webcam' else source}. "
                         "Check the camera / file path, or use Demo mode.")
            return
        yolo = YoloDetector(self.model_path, self.confidence, self.class_map)
        motion = MotionDetector()
        if yolo.available:
            self._status(f"▶ {'Webcam' if self.source == 'webcam' else 'Video'} + YOLOv8 "
                         f"({self.model_path}) detection running")
            detector = yolo
        elif motion.available:
            self._status("▶ Camera running with motion-detection fallback "
                         "(install ultralytics for YOLOv8)")
            detector = motion
        else:
            self._status("⚠ No detector available — install requirements.txt")
            cap.release()
            return
        try:
            while not self.stop_event.is_set():
                ok, frame_bgr = cap.read()
                if not ok:
                    if self.source == "video":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the file
                        continue
                    if isinstance(source, str) and source.startswith("rtsp"):
                        self._status("⚠ RTSP stream lost — reconnecting in 3s…")
                        cap.release()
                        time.sleep(3)
                        cap = cv2.VideoCapture(source)
                        continue
                    self._status("⚠ Camera frame lost — stopping.")
                    break
                frame_bgr = cv2.resize(frame_bgr, (FRAME_W, FRAME_H))
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                if isinstance(detector, YoloDetector):
                    detector.confidence = self.confidence
                detections = detector.detect(frame_rgb)
                if isinstance(detector, YoloDetector) and not detector.available:
                    self._status(f"⚠ YOLO failed ({detector.error}); "
                                 "switching to motion fallback")
                    detector = motion
                self._push(frame_rgb, detections)
        finally:
            cap.release()


class SkyDetectorApp:
    def __init__(self, root, initial_source: str = "demo",
                 model_path: str = "yolov8n.pt", confidence: float = 0.35):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.root = root
        self.config = load_config()
        class_map = {int(k): v for k, v in
                     self.config.get("class_map", {"0": "Jet", "2": "Drone"}).items()}
        self.class_map = class_map
        self.model_path = self.config.get("model", model_path)
        database = None
        if self.config.get("database"):
            database = EventDatabase(ROOT / self.config["database"])
        self.engine = SurveillanceEngine(
            frame_width=FRAME_W, frame_height=FRAME_H,
            pixels_per_meter=float(self.config.get("pixels_per_meter", 2.0)),
            zones=self.config.get("zones", []),
            counting_line=self.config.get("counting_line"),
            database=database,
            alert_manager=AlertManager(
                webhook_url=self.config.get("webhook_url", ""),
                sound=bool(self.config.get("alert_sound", True))))
        self.frame_queue: queue.Queue = queue.Queue(maxsize=90)
        self.status_queue: queue.Queue = queue.Queue()
        self.worker: CaptureWorker | None = None
        self.video_path: str | None = None
        self._photo = None
        self._last_annotated = None
        self._events_shown = 0
        self._fps_times: list[float] = []
        self._sweep = 0.0
        self.api_server = None
        self.recording = False
        self._record_frames = []
        self._last_auto_fire = 0.0
        self._last_evidence_at = 0.0

        root.title("Advanced Sky Fighter Jet and Drone Detector")
        root.configure(bg="#0b1220")
        root.minsize(1180, 720)

        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # ---------------------------------------------------------- header
        header = tk.Frame(root, bg="#0b1220")
        header.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(header, text="🛩  ADVANCED SKY FIGHTER JET & DRONE DETECTOR",
                 bg="#0b1220", fg="#7dd3fc", font=("Segoe UI", 16, "bold")).pack(side="left")
        self.stats_var = tk.StringVar(value="Score 0 • Ammo 24 • Accuracy —")
        tk.Label(header, textvariable=self.stats_var, bg="#0b1220", fg="#facc15",
                 font=("Segoe UI", 11, "bold")).pack(side="right")

        self.alert_var = tk.StringVar(value="")
        tk.Label(root, textvariable=self.alert_var, bg="#7f1d1d", fg="#fecaca",
                 font=("Segoe UI", 11, "bold")).pack(fill="x", padx=12)
        body = tk.Frame(root, bg="#0b1220")
        body.pack(fill="both", expand=True, padx=12, pady=6)

        # ------------------------------------------------------ video panel
        left = tk.Frame(body, bg="#0b1220")
        left.pack(side="left", fill="both", expand=True)
        self.video_label = tk.Label(left, bg="#000000", cursor="crosshair")
        self.video_label.pack()
        self.video_label.bind("<Button-1>", self._on_video_click)
        self.status_var = tk.StringVar(
            value="Choose a source and press ▶ START. Demo works instantly.")
        tk.Label(left, textvariable=self.status_var, bg="#0b1220", fg="#a5f3fc",
                 font=("Segoe UI", 10), wraplength=790, justify="left").pack(
                     fill="x", pady=(6, 2))

        controls = tk.Frame(left, bg="#0b1220")
        controls.pack(fill="x", pady=4)
        tk.Label(controls, text="Source:", bg="#0b1220", fg="#e2e8f0").pack(side="left")
        self.source_var = tk.StringVar(value=initial_source)
        for value, text in [("demo", "Demo Sky"), ("webcam", "Webcam"), ("video", "Video File"), ("rtsp", "IP Camera RTSP")]:
            tk.Radiobutton(controls, text=text, value=value, variable=self.source_var,
                           bg="#0b1220", fg="#e2e8f0", selectcolor="#1e293b",
                           activebackground="#0b1220", activeforeground="#fff").pack(side="left")
        tk.Button(controls, text="📂 Video…", command=self._choose_video).pack(side="left", padx=4)
        self.rtsp_var = tk.StringVar(value="rtsp://192.168.1.10:554/stream")
        tk.Entry(controls, textvariable=self.rtsp_var, width=30).pack(side="left", padx=2)
        self.start_btn = tk.Button(controls, text="▶ START", bg="#16a34a", fg="#fff",
                                   font=("Segoe UI", 11, "bold"), command=self.start)
        self.start_btn.pack(side="left", padx=6)
        tk.Button(controls, text="⏹ Stop", command=self.stop).pack(side="left")
        tk.Label(controls, text="Confidence:", bg="#0b1220", fg="#e2e8f0").pack(
            side="left", padx=(14, 2))
        self.conf_var = tk.DoubleVar(value=confidence)
        tk.Scale(controls, from_=0.1, to=0.9, resolution=0.05, orient="horizontal",
                 variable=self.conf_var, length=110, bg="#0b1220", fg="#e2e8f0",
                 highlightthickness=0).pack(side="left")

        actions = tk.Frame(left, bg="#0b1220")
        actions.pack(fill="x", pady=4)
        tk.Button(actions, text="🎯 LOCK TARGET (L)", bg="#2563eb", fg="#fff",
                  font=("Segoe UI", 11, "bold"), command=self.lock).pack(side="left", padx=2)
        tk.Button(actions, text="🔥 FIRE (Space)", bg="#dc2626", fg="#fff",
                  font=("Segoe UI", 12, "bold"), command=self.fire).pack(side="left", padx=2)
        tk.Button(actions, text="🔄 Reload (R)", command=self.reload).pack(side="left", padx=2)
        tk.Button(actions, text="📸 Screenshot", command=self.screenshot).pack(side="left", padx=2)
        tk.Button(actions, text="⬇ Export Log CSV", command=self.export_log).pack(side="left", padx=2)
        tk.Button(actions, text="Quit (Q)", command=self.quit).pack(side="right", padx=2)

        power = tk.Frame(left, bg="#0b1220")
        power.pack(fill="x", pady=4)
        tk.Label(power, text="Weapon:", bg="#0b1220", fg="#e2e8f0").pack(side="left")
        self.weapon_var = tk.StringVar(value="missile")
        for value, text in [("gun", "🔫 Gun"), ("missile", "🚀 Missile"), ("emp", "⚡ EMP")]:
            tk.Radiobutton(power, text=text, value=value, variable=self.weapon_var,
                           command=self._weapon_changed, bg="#0b1220", fg="#e2e8f0",
                           selectcolor="#1e293b", activebackground="#0b1220",
                           activeforeground="#fff").pack(side="left")
        self.auto_lock_var = tk.BooleanVar(value=False)
        self.auto_fire_var = tk.BooleanVar(value=False)
        self.ir_var = tk.BooleanVar(value=False)
        for var, text in [(self.auto_lock_var, "Auto-Lock"),
                          (self.auto_fire_var, "Auto-Fire"),
                          (self.ir_var, "🌙 Night/IR")]:
            tk.Checkbutton(power, text=text, variable=var, bg="#0b1220",
                           fg="#e2e8f0", selectcolor="#1e293b",
                           activebackground="#0b1220",
                           activeforeground="#fff").pack(side="left", padx=3)
        tk.Label(power, text="Weather:", bg="#0b1220", fg="#e2e8f0").pack(
            side="left", padx=(10, 2))
        self.weather_var = tk.StringVar(value="day")
        weather_menu = tk.OptionMenu(power, self.weather_var, "day", "night",
                                     "fog", "rain", command=self._weather_changed)
        weather_menu.pack(side="left")
        tk.Button(power, text="⏺ Record GIF", command=self.toggle_record).pack(
            side="left", padx=4)
        tk.Button(power, text="📊 Report", command=self.make_report).pack(side="left", padx=2)
        tk.Button(power, text="🌐 API", command=self.toggle_api).pack(side="left", padx=2)

        # ------------------------------------------------------ right panel
        right = tk.Frame(body, bg="#0b1220", width=340)
        right.pack(side="right", fill="y", padx=(10, 0))
        tk.Label(right, text="📡 RADAR", bg="#0b1220", fg="#4ade80",
                 font=("Segoe UI", 12, "bold")).pack()
        self.radar = tk.Canvas(right, width=320, height=320, bg="#04140a",
                               highlightthickness=1, highlightbackground="#14532d")
        self.radar.pack()
        tk.Label(right, text="🎯 TRACKED TARGETS (click to lock)", bg="#0b1220",
                 fg="#facc15", font=("Segoe UI", 11, "bold")).pack(pady=(10, 2))
        self.target_list = tk.Listbox(right, height=7, bg="#111827", fg="#e2e8f0",
                                      selectbackground="#2563eb", font=("Consolas", 10))
        self.target_list.pack(fill="x")
        self.target_list.bind("<<ListboxSelect>>", self._on_list_select)
        self._list_track_ids: list[int] = []
        tk.Label(right, text="📜 EVENT LOG", bg="#0b1220", fg="#7dd3fc",
                 font=("Segoe UI", 11, "bold")).pack(pady=(10, 2))
        self.log_text = tk.Text(right, height=11, width=42, bg="#0f172a", fg="#cbd5e1",
                                font=("Consolas", 9), state="disabled", wrap="word")
        self.log_text.pack(fill="both", expand=True)

        root.bind("<space>", lambda e: self.fire())
        root.bind("<Key-l>", lambda e: self.lock())
        root.bind("<Key-L>", lambda e: self.lock())
        root.bind("<Key-r>", lambda e: self.reload())
        root.bind("<Key-R>", lambda e: self.reload())
        root.bind("<Key-q>", lambda e: self.quit())
        root.bind("<Key-Q>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self._draw_placeholder()
        self._draw_radar()
        self.root.after(33, self._poll)

    # ------------------------------------------------------------- actions
    def _choose_video(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if path:
            self.video_path = path
            self.source_var.set("video")
            self.status_var.set(f"Video selected: {Path(path).name} — press ▶ START")

    def start(self):
        self.stop()
        source = self.source_var.get()
        if source == "rtsp":
            source = self.rtsp_var.get().strip()
        if source == "video" and not self.video_path:
            self._choose_video()
            if not self.video_path:
                self.status_var.set("⚠ Choose a video file first, or use Demo Sky.")
                return
        self.engine.reset()
        self._events_shown = 0
        self._clear_log()
        self.worker = CaptureWorker(
            source, self.video_path, self.model_path, float(self.conf_var.get()),
            self.class_map, self.frame_queue, self.status_queue,
            weather=self.weather_var.get())
        self.worker.start()
        self.start_btn.configure(text="▶ RUNNING", state="disabled")
        log.info("Started source=%s model=%s", source, self.model_path)

    def stop(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        self.start_btn.configure(text="▶ START", state="normal")

    def lock(self):
        track = self.engine.lock_nearest_to_center()
        if track is None:
            self.status_var.set("No target in airspace to lock.")
        self._sync_log()

    def fire(self):
        self.engine.fire()
        self._sync_log()
        self._sync_stats()

    def reload(self):
        self.engine.reload()
        self._sync_log()
        self._sync_stats()

    def screenshot(self):
        if self._last_annotated is None:
            self.status_var.set("Nothing to capture yet — start a source first.")
            return
        out_dir = ROOT / "screenshots"
        out_dir.mkdir(exist_ok=True)
        path = out_dir / time.strftime("sky_%Y%m%d_%H%M%S.png")
        self._last_annotated.save(path)
        self.status_var.set(f"📸 Screenshot saved: {path}")
        log.info("Screenshot saved to %s", path)

    def export_log(self):
        path = ROOT / "logs" / time.strftime("events_%Y%m%d_%H%M%S.csv")
        self.engine.export_events_csv(path)
        self.status_var.set(f"⬇ Event log exported: {path}")
        self._sync_log()

    def _weapon_changed(self):
        self.engine.set_weapon(self.weapon_var.get())
        self._sync_log()

    def _weather_changed(self, _value=None):
        if self.worker is not None:
            self.worker.weather = self.weather_var.get()
        self.status_var.set(f"Weather: {self.weather_var.get()} (Demo Sky)")

    def toggle_record(self):
        if not self.recording:
            self.recording = True
            self._record_frames = []
            self.status_var.set("⏺ Recording... press Record GIF again to save")
            return
        self.recording = False
        if not self._record_frames:
            self.status_var.set("No frames recorded — start a source first.")
            return
        out_dir = ROOT / "screenshots"
        out_dir.mkdir(exist_ok=True)
        path = out_dir / time.strftime("sky_recording_%Y%m%d_%H%M%S.gif")
        frames = self._record_frames
        frames[0].save(path, save_all=True, append_images=frames[1:],
                       duration=90, loop=0)
        self._record_frames = []
        self.status_var.set(f"🎞 Recording saved: {path} ({len(frames)} frames)")
        log.info("GIF recording saved to %s", path)

    def make_report(self):
        _json_path, html_path = self.engine.export_report(ROOT / "logs")
        self.status_var.set(f"📊 Session report saved: {html_path}")
        self._sync_log()

    def toggle_api(self):
        if self.api_server is not None and self.api_server.running:
            self.api_server.stop()
            self.status_var.set("🌐 API stopped")
            return
        self.api_server = ApiServer(self.engine, token=self.config.get("api_token", ""))
        try:
            url = self.api_server.start()
            self.status_var.set(f"🌐 Live API: {url}  (/tracks /events /report)")
        except OSError as exc:
            self.status_var.set(f"⚠ API could not start: {exc}")

    def quit(self):
        self.stop()
        if self.api_server is not None:
            self.api_server.stop()
        log.info("Application closed by user.")
        self.root.destroy()

    # -------------------------------------------------------------- events
    def _on_video_click(self, event):
        if not self.engine.tracks:
            return
        x = event.x / DISPLAY_W * FRAME_W
        y = event.y / DISPLAY_H * FRAME_H
        nearest = min(self.engine.tracks,
                      key=lambda t: (t.center[0] - x) ** 2 + (t.center[1] - y) ** 2)
        self.engine.lock(nearest.track_id)
        self._sync_log()

    def _on_list_select(self, _event):
        selection = self.target_list.curselection()
        if selection and selection[0] < len(self._list_track_ids):
            self.engine.lock(self._list_track_ids[selection[0]])
            self._sync_log()

    # ---------------------------------------------------------------- loop
    def _poll(self):
        while True:
            try:
                self.status_var.set(self.status_queue.get_nowait())
            except queue.Empty:
                break
        batch = []
        while True:
            try:
                batch.append(self.frame_queue.get_nowait())
            except queue.Empty:
                break
        if batch:
            frame = batch[-1][0]
            if self.worker is not None:
                self.worker.confidence = float(self.conf_var.get())
            for _f, detections in batch:
                self.engine.process(detections)
            if self.auto_lock_var.get():
                self.engine.lock_highest_threat()
            if (self.auto_fire_var.get() and self.engine.locked_track is not None
                    and time.time() - self._last_auto_fire > 1.1):
                self._last_auto_fire = time.time()
                self.engine.fire()
            if (self.engine.last_alert
                    and time.time() - self.engine.last_alert_at < 4):
                self.alert_var.set("⚠ " + self.engine.last_alert)
            else:
                self.alert_var.set("")
            self._render(frame)
            if self.recording and self._last_annotated is not None:
                if len(self._record_frames) < 300:
                    self._record_frames.append(
                        self._last_annotated.resize((480, 270)))
            self._draw_radar()
            self._sync_targets()
            self._sync_log()
            self._sync_stats()
            now = time.time()
            self._fps_times = [t for t in self._fps_times if now - t < 1.0] + [now]
        self.root.after(33, self._poll)

    def _render(self, frame_rgb: np.ndarray):
        from PIL import Image, ImageDraw, ImageTk

        img = Image.fromarray(frame_rgb)
        if self.ir_var.get():
            gray = img.convert("L")
            img = Image.merge("RGB", (gray.point(lambda v: min(255, int(v * 0.55))),
                                      gray.point(lambda v: min(255, int(v * 1.15))),
                                      gray.point(lambda v: min(255, int(v * 0.55)))))
        draw = ImageDraw.Draw(img, "RGBA")
        # Trails first, then boxes.
        for track in self.engine.tracks:
            color = COLORS.get(track.label, "#ffffff")
            if len(track.trail) > 1:
                draw.line(track.trail, fill=color, width=2)
        for track in self.engine.tracks:
            color = COLORS.get(track.label, "#ffffff")
            locked = track.track_id == self.engine.locked_id
            width = 4 if locked else 2
            draw.rectangle([track.x1, track.y1, track.x2, track.y2],
                           outline=color, width=width)
            label = (f"{'🎯 ' if locked else ''}{track.label} #{track.track_id} "
                     f"{track.confidence:.0%} [{track.threat}]")
            tx, ty = track.x1, max(0, track.y1 - 20)
            draw.rectangle([tx, ty, tx + 8 + len(label) * 7, ty + 18], fill=color)
            draw.text((tx + 4, ty + 3), label, fill="#000000")
            cx, cy = track.center
            draw.line([cx - 10, cy, cx + 10, cy], fill=color, width=2)
            draw.line([cx, cy - 10, cx, cy + 10], fill=color, width=2)
            # HP bar
            hp_frac = max(0.0, track.hp / track.max_hp)
            draw.rectangle([track.x1, track.y2 + 4, track.x2, track.y2 + 10],
                           fill="#334155")
            draw.rectangle([track.x1, track.y2 + 4,
                            track.x1 + (track.x2 - track.x1) * hp_frac,
                            track.y2 + 10], fill="#4ade80")
            # Predicted position marker.
            vx, vy = track.velocity
            draw.ellipse([cx + vx * 8 - 4, cy + vy * 8 - 4,
                          cx + vx * 8 + 4, cy + vy * 8 + 4], outline="#ffffff", width=2)
        # Tracers + explosions.
        now = time.time()
        for tracer in self.engine.tracers:
            alpha = int(255 * max(0.0, 1 - (now - tracer["born"]) / 0.35))
            draw.line([tracer["x1"], tracer["y1"], tracer["x2"], tracer["y2"]],
                      fill=(255, 220, 80, alpha), width=3)
        for boom in self.engine.explosions:
            age = now - boom["born"]
            radius = 18 + age * 90
            alpha = int(230 * max(0.0, 1 - age / 0.9))
            x, y = boom["x"], boom["y"]
            draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                         fill=(255, 120, 40, alpha // 2),
                         outline=(255, 200, 60, alpha), width=4)
            draw.text((x - 14, y - radius - 18), "HIT!", fill="#ffffff")
        # Missiles with smoke trails, flares, EMP rings.
        for missile in self.engine.missiles:
            if len(missile["trail"]) > 1:
                draw.line(missile["trail"], fill=(255, 255, 255, 160), width=3)
            mx, my = missile["x"], missile["y"]
            ang = math.atan2(missile["vy"], missile["vx"])
            tip = (mx + math.cos(ang) * 16, my + math.sin(ang) * 16)
            left = (mx + math.cos(ang + 2.5) * 10, my + math.sin(ang + 2.5) * 10)
            right = (mx + math.cos(ang - 2.5) * 10, my + math.sin(ang - 2.5) * 10)
            draw.polygon([tip, left, right], fill=(255, 90, 60, 255))
            draw.ellipse([mx - 5, my - 5, mx + 5, my + 5], fill=(255, 200, 80, 255))
        for flare in self.engine.flares:
            fx, fy = flare["x"], flare["y"]
            draw.ellipse([fx - 7, fy - 7, fx + 7, fy + 7], fill=(255, 240, 160, 230))
            draw.ellipse([fx - 14, fy - 14, fx + 14, fy + 14],
                         outline=(255, 180, 60, 160), width=2)
        for ring in self.engine.emp_rings:
            age = now - ring["born"]
            radius = 40 + age * 520
            alpha = int(220 * max(0.0, 1 - age))
            draw.ellipse([ring["x"] - radius, ring["y"] - radius,
                          ring["x"] + radius, ring["y"] + radius],
                         outline=(96, 200, 255, alpha), width=5)
        self._last_annotated = img.copy()
        try:
            import io as _io
            _buf = _io.BytesIO()
            img.save(_buf, format="JPEG", quality=80)
            self.engine.latest_jpeg = _buf.getvalue()
        except Exception:
            pass
        if (self.config.get("evidence_snapshots", True)
                and self.engine.last_alert
                and time.time() - self.engine.last_alert_at < 1
                and time.time() - self._last_evidence_at > 5):
            self._last_evidence_at = time.time()
            try:
                import json as _json
                ev_dir = ROOT / "evidence"
                ev_dir.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                img.save(ev_dir / f"alert_{stamp}.jpg", quality=90)
                (ev_dir / f"alert_{stamp}.json").write_text(_json.dumps({
                    "alert": self.engine.last_alert,
                    "time": stamp, "stats": self.engine.stats(),
                    "tracks": [{"id": tr.track_id, "label": tr.label,
                                "x": tr.center[0], "y": tr.center[1],
                                "speed_kmh": round(self.engine.speed_kmh(tr), 1)}
                               for tr in self.engine.tracks]},
                    indent=2, default=str), encoding="utf-8")
                log.info("Evidence snapshot saved: alert_%s", stamp)
            except Exception:
                log.exception("evidence snapshot failed")
        display = img.resize((DISPLAY_W, DISPLAY_H))
        self._photo = ImageTk.PhotoImage(display)
        self.video_label.configure(image=self._photo)

    def _draw_placeholder(self):
        from PIL import Image, ImageDraw, ImageTk

        img = Image.new("RGB", (DISPLAY_W, DISPLAY_H), (8, 20, 40))
        draw = ImageDraw.Draw(img)
        draw.text((DISPLAY_W // 2 - 190, DISPLAY_H // 2 - 30),
                  "🛩  SKY SURVEILLANCE STANDBY", fill="#7dd3fc")
        draw.text((DISPLAY_W // 2 - 190, DISPLAY_H // 2 + 2),
                  "Press ▶ START — Demo Sky works instantly,\n"
                  "Webcam uses YOLOv8 when installed.", fill="#cbd5e1")
        self._photo = ImageTk.PhotoImage(img)
        self.video_label.configure(image=self._photo)

    def _draw_radar(self):
        c = self.radar
        c.delete("all")
        size, center, radius = 320, 160, 148
        for frac in (0.33, 0.66, 1.0):
            r = radius * frac
            c.create_oval(center - r, center - r, center + r, center + r,
                          outline="#166534")
        c.create_line(center - radius, center, center + radius, center, fill="#14532d")
        c.create_line(center, center - radius, center, center + radius, fill="#14532d")
        self._sweep = (self._sweep + 0.07) % math.tau
        sx = center + radius * math.cos(self._sweep)
        sy = center + radius * math.sin(self._sweep)
        c.create_line(center, center, sx, sy, fill="#4ade80", width=2)
        c.create_text(center, 14, text="N", fill="#4ade80", font=("Segoe UI", 10, "bold"))
        for track in self.engine.tracks:
            x = center + (track.center[0] / FRAME_W - 0.5) * 2 * radius * 0.95
            y = center + (track.center[1] / FRAME_H - 0.5) * 2 * radius * 0.95
            color = COLORS.get(track.label, "#ffffff")
            locked = track.track_id == self.engine.locked_id
            r = 8 if locked else 6
            c.create_oval(x - r, y - r, x + r, y + r, fill=color,
                          outline="#ffffff" if locked else color, width=2)
            c.create_text(x + 12, y - 8, text=f"#{track.track_id}",
                          fill="#e2e8f0", font=("Consolas", 9), anchor="w")
        c.create_oval(center - 4, center - 4, center + 4, center + 4, fill="#4ade80")

    def _sync_targets(self):
        self.target_list.delete(0, "end")
        self._list_track_ids = []
        for track in sorted(self.engine.tracks, key=lambda t: t.track_id):
            marker = "🎯 " if track.track_id == self.engine.locked_id else "   "
            self.target_list.insert(
                "end",
                f"{marker}{track.label:<5} #{track.track_id:<3} "
                f"{track.confidence:>4.0%} HP{track.hp}/{track.max_hp} {track.threat:<6} "
                f"{self.engine.speed_kmh(track):5.0f}km/h")
            self._list_track_ids.append(track.track_id)

    def _sync_log(self):
        events = self.engine.events
        if self._events_shown > len(events):
            self._events_shown = 0
        new = events[self._events_shown:]
        if not new:
            return
        self._events_shown = len(events)
        self.log_text.configure(state="normal")
        for event in new:
            self.log_text.insert("end", event.line() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _sync_stats(self):
        s = self.engine.stats()
        accuracy = f"{s['accuracy']:.0%}" if s["shots"] else "—"
        self.stats_var.set(
            f"🛩 Jets {s['jets']} • 🛸 Drones {s['drones']} • "
            f"Score {s['score']} • Ammo {s['ammo']} • 🚀 {s['missiles_left']} • "
            f"Accuracy {accuracy} • {len(self._fps_times)} FPS")


def run(initial_source: str = "demo", model_path: str = "yolov8n.pt",
        confidence: float = 0.35) -> None:
    import tkinter as tk

    setup_logging()
    log.info("Starting Advanced Sky Fighter Jet and Drone Detector")
    root = tk.Tk()
    SkyDetectorApp(root, initial_source, model_path, confidence)
    root.mainloop()
