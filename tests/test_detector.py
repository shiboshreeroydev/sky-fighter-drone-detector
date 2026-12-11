"""Headless tests: SORT tracker, engine firing, demo sky, class mapping."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sky_detector.detector import DEFAULT_CLASS_MAP, DemoSky  # noqa: E402
from sky_detector.engine import SurveillanceEngine  # noqa: E402
from sky_detector.models import Detection  # noqa: E402
from sky_detector.tracker import SortTracker, iou  # noqa: E402


def det(x, y, label="Jet", conf=0.9, w=80, h=40):
    return Detection(x, y, x + w, y + h, label, conf,
                     class_id=0 if label == "Jet" else 2)


class TestIou(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_disjoint_boxes(self):
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_partial_overlap(self):
        self.assertGreater(iou((0, 0, 10, 10), (5, 0, 15, 10)), 0.3)


class TestSortTracker(unittest.TestCase):
    def test_stable_id_for_moving_object(self):
        tracker = SortTracker()
        ids = set()
        for i in range(30):
            tracks = tracker.update([det(100 + i * 6, 200)])
            self.assertEqual(len(tracks), 1)
            ids.add(tracks[0].track_id)
        self.assertEqual(len(ids), 1, "moving jet must keep one track ID")

    def test_two_objects_get_two_ids(self):
        tracker = SortTracker()
        tracks = []
        for i in range(10):
            tracks = tracker.update([
                det(100 + i * 5, 120, "Jet"),
                det(700 - i * 3, 320, "Drone", w=50, h=30),
            ])
        self.assertEqual(len(tracks), 2)
        labels = {t.label for t in tracks}
        self.assertEqual(labels, {"Jet", "Drone"})

    def test_track_survives_dropout_then_expires(self):
        tracker = SortTracker(max_age=5)
        for i in range(5):
            tracker.update([det(100 + i * 5, 200)])
        tracks = tracker.update([])  # one missed frame
        self.assertEqual(len(tracks), 1, "track should survive a dropout")
        for _ in range(10):
            tracks = tracker.update([])
        self.assertEqual(len(tracks), 0, "stale track must expire")

    def test_velocity_is_estimated(self):
        tracker = SortTracker()
        track = None
        for i in range(20):
            track = tracker.update([det(100 + i * 7, 200)])[0]
        self.assertGreater(track.velocity[0], 4.0)
        self.assertGreater(track.speed, 4.0)


class TestEngine(unittest.TestCase):
    def _engine_with_target(self):
        engine = SurveillanceEngine()
        for i in range(6):
            engine.process([det(400 + i * 4, 220, "Jet")])
        return engine

    def test_detection_event_logged(self):
        engine = self._engine_with_target()
        kinds = [e.kind for e in engine.events]
        self.assertIn("DETECTED", kinds)

    def test_lock_and_fire_hit(self):
        engine = self._engine_with_target()
        engine.set_weapon("gun")
        engine.tracks[0].hp = 1  # one gun hit finishes it in this test
        locked = engine.lock_nearest_to_center()
        self.assertIsNotNone(locked)
        ammo_before = engine.ammo
        event = engine.fire()
        self.assertEqual(event.kind, "DESTROYED")
        self.assertEqual(engine.score, 300)
        self.assertEqual(engine.ammo, ammo_before - 1)
        self.assertEqual(engine.hits, 1)
        self.assertEqual(engine.accuracy, 1.0)
        self.assertEqual(len(engine.tracks), 0, "destroyed target leaves tracks")

    def test_fire_with_no_target_is_miss(self):
        engine = SurveillanceEngine()
        engine.set_weapon("gun")
        event = engine.fire()
        self.assertEqual(event.kind, "FIRE")
        self.assertEqual(engine.hits, 0)
        self.assertEqual(engine.shots, 1)

    def test_reload_restores_ammo(self):
        engine = self._engine_with_target()
        engine.set_weapon("gun")
        engine.fire()
        engine.reload()
        self.assertEqual(engine.ammo, engine.max_ammo)

    def test_drone_scores_less_than_jet(self):
        engine = SurveillanceEngine()
        for i in range(6):
            engine.process([det(400 + i * 2, 220, "Drone", w=50, h=30)])
        engine.set_weapon("gun")
        engine.lock_nearest_to_center()
        engine.fire()
        self.assertEqual(engine.score, 150)


class TestDemoSky(unittest.TestCase):
    def test_demo_produces_frames_and_both_classes(self):
        sky = DemoSky()
        labels = set()
        for _ in range(90):
            frame, detections = sky.next_frame()
            self.assertEqual(frame.shape, (540, 960, 3))
            labels.update(d.label for d in detections)
        self.assertEqual(labels, {"Jet", "Drone"})

    def test_full_pipeline_headless(self):
        sky = DemoSky()
        engine = SurveillanceEngine()
        seen_ids = set()
        for _ in range(240):
            _frame, detections = sky.next_frame()
            for track in engine.process(detections):
                seen_ids.add(track.track_id)
        self.assertGreaterEqual(len(seen_ids), 4)
        self.assertTrue(any(e.kind == "DETECTED" for e in engine.events))


class TestClassMapping(unittest.TestCase):
    def test_project_class_mapping(self):
        self.assertEqual(DEFAULT_CLASS_MAP[0], "Jet")
        self.assertEqual(DEFAULT_CLASS_MAP[2], "Drone")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestPowerPackV2(unittest.TestCase):
    def _engine(self, label="Jet", n=6):
        engine = SurveillanceEngine()
        for i in range(n):
            engine.process([det(400 + i * 4, 220, label,
                                w=80 if label == "Jet" else 50,
                                h=40 if label == "Jet" else 30)])
        return engine

    def test_jet_has_3hp_drone_1hp(self):
        self.assertEqual(self._engine("Jet").tracks[0].hp, 3)
        self.assertEqual(self._engine("Drone").tracks[0].hp, 1)

    def test_gun_needs_3_hits_for_jet(self):
        engine = self._engine("Jet")
        engine.set_weapon("gun")
        engine.lock_nearest_to_center()
        import time as _t
        for _ in range(3):
            engine._cooldown_until = 0
            engine.fire()
        self.assertEqual(engine.kills["Jet"], 1)
        self.assertEqual(engine.score, 300)

    def test_homing_missile_hits_moving_target(self):
        engine = SurveillanceEngine()
        engine.set_weapon("missile")
        x = 200.0
        for i in range(8):
            x += 5
            engine.process([det(x, 220, "Drone", w=50, h=30)])
        engine.lock_nearest_to_center()
        event = engine.fire()
        self.assertEqual(event.kind, "MISSILE")
        self.assertEqual(len(engine.missiles), 1)
        for _ in range(120):
            x += 5
            engine.process([det(x, 220, "Drone", w=50, h=30)])
            if engine.kills["Drone"]:
                break
        self.assertEqual(engine.kills["Drone"], 1)

    def test_emp_destroys_all_drones_not_jets(self):
        engine = SurveillanceEngine()
        for i in range(6):
            engine.process([det(200 + i * 3, 150, "Jet"),
                            det(600, 300, "Drone", w=50, h=30),
                            det(750, 350, "Drone", w=50, h=30)])
        engine.set_weapon("emp")
        engine.fire()
        labels = [t.label for t in engine.tracks]
        self.assertEqual(labels, ["Jet"])
        self.assertEqual(engine.kills["Drone"], 2)

    def test_auto_lock_highest_threat_and_alerts(self):
        engine = SurveillanceEngine()
        for i in range(6):
            engine.process([det(460, 250, "Jet"),          # centre = danger zone
                            det(80, 80, "Drone", w=50, h=30)])
        locked = engine.lock_highest_threat()
        self.assertEqual(locked.label, "Jet")
        self.assertTrue(any(e.kind == "ALERT" for e in engine.events))

    def test_report_and_heatmap(self):
        engine = self._engine("Jet")
        report = engine.report()
        self.assertEqual(len(report["heatmap"]), 7)
        self.assertGreater(sum(sum(r) for r in report["heatmap"]), 0)
        self.assertIn("kills", report)

    def test_weather_demo_modes(self):
        for weather in ("day", "night", "fog", "rain"):
            sky = DemoSky(weather=weather)
            frame, _dets = sky.next_frame()
            self.assertEqual(frame.shape, (540, 960, 3))

    def test_api_snapshot(self):
        from sky_detector.api import snapshot
        engine = self._engine("Drone")
        snap = snapshot(engine)
        self.assertEqual(snap["tracks"][0]["label"], "Drone")
        self.assertIn("stats", snap)


class TestRealWorldV3(unittest.TestCase):
    def test_zone_entry_alert(self):
        engine = SurveillanceEngine(zones=[{
            "name": "Restricted",
            "polygon": [[600, 50], [900, 50], [900, 300], [600, 300]]}])
        for i in range(5):
            engine.process([det(500 + i * 30, 150, "Drone", w=50, h=30)])
        self.assertTrue(any("restricted zone" in e.message
                            for e in engine.events if e.kind == "ALERT"))

    def test_counting_line_crossings(self):
        engine = SurveillanceEngine(counting_line={"x": 480})
        x = 300.0
        for i in range(30):
            x += 10
            engine.process([det(x, 200, "Jet")])
        self.assertEqual(engine.crossing_counts["in"].get("Jet"), 1)

    def test_speed_kmh_calibration(self):
        engine = SurveillanceEngine(pixels_per_meter=2.0)
        for i in range(6):
            engine.process([det(200 + i * 10, 200, "Jet")])
        kmh = engine.speed_kmh(engine.tracks[0])
        self.assertGreater(kmh, 300)  # ~10px/f /2 *30*3.6 = 540 km/h
        self.assertLess(kmh, 800)

    def test_sqlite_database(self):
        import tempfile
        from pathlib import Path
        from sky_detector.storage import EventDatabase
        with tempfile.TemporaryDirectory() as tmp:
            db = EventDatabase(Path(tmp) / "test.db")
            engine = SurveillanceEngine(database=db)
            for i in range(35):
                engine.process([det(300 + i * 3, 200, "Drone", w=50, h=30)])
            summary = db.summary()
            self.assertGreater(summary["track_snapshots"], 0)
            self.assertGreater(sum(summary["events_by_kind"].values()), 0)
            db.close()

    def test_webhook_alert(self):
        import json as _json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from sky_detector.alerts import AlertManager
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.append(_json.loads(body))
                self.send_response(200)
                self.end_headers()

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        alerts = AlertManager(
            webhook_url=f"http://127.0.0.1:{server.server_address[1]}/hook",
            sound=False)
        self.assertTrue(alerts.notify("ALERT", "Drone in zone", 7))
        self.assertFalse(alerts.notify("LOCKED", "ignore me", 7))
        import time as _t
        for _ in range(50):
            if received:
                break
            _t.sleep(0.1)
        server.shutdown()
        self.assertEqual(received[0]["kind"], "ALERT")
        self.assertEqual(received[0]["track_id"], 7)

    def test_api_token_and_counts(self):
        import urllib.error
        import urllib.request
        from sky_detector.api import ApiServer
        engine = SurveillanceEngine(counting_line={"x": 480})
        server = ApiServer(engine, port=0, token="secret123")
        url = server.start()
        base = url.rsplit("/status", 1)[0]
        try:
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(base + "/counts", timeout=3)
            self.assertEqual(ctx.exception.code, 401)
            req = urllib.request.Request(base + "/counts",
                                         headers={"X-API-Token": "secret123"})
            data = __import__("json").loads(
                urllib.request.urlopen(req, timeout=3).read())
            self.assertIn("crossing_counts", data)
        finally:
            server.stop()


class TestSortAndDatasetV4(unittest.TestCase):
    def test_real_sort_stable_id_and_velocity(self):
        from sky_detector.sort_tracker import SortTracker as RealSort
        tracker = RealSort()
        ids = set()
        for i in range(20):
            tracks = tracker.update([det(100 + i * 9, 200, "Jet")])
            ids.update(t.track_id for t in tracks)
        self.assertEqual(len(ids), 1)  # one stable ID, no switches
        self.assertAlmostEqual(tracks[0].velocity[0], 9, delta=2)

    def test_sort_label_gate(self):
        from sky_detector.sort_tracker import SortTracker as RealSort
        tracker = RealSort()
        for i in range(5):
            tracker.update([det(300, 200, "Drone", w=44, h=28)])
        tracks = tracker.update([det(300, 200, "Jet")])
        self.assertTrue(all(t.label == "Jet" for t in tracks))

    def test_sort_benchmark_mota(self):
        import sys
        sys.path.insert(0, "tools")
        from evaluate import benchmark
        result = benchmark(seed=7)
        self.assertGreater(result["MOTA"], 0.85)
        self.assertLess(result["id_switches"], 30)

    def test_dataset_generator_labels(self):
        import sys
        sys.path.insert(0, "tools")
        import random
        from generate_dataset import generate_one
        img, labels = generate_one(random.Random(1), 640)
        self.assertEqual(img.size, (640, 640))
        for cls, x, y, w, h in labels:
            self.assertIn(cls, (0, 1, 2))
            self.assertTrue(0 <= x <= 1 and 0 <= y <= 1)
            self.assertTrue(0 < w <= 1 and 0 < h <= 1)

    def test_dataset_registry_and_class_mapping(self):
        import json
        from pathlib import Path
        registry = json.loads(Path("datasets/registry.json").read_text())
        self.assertGreaterEqual(len(registry["datasets"]), 10)
        import sys
        sys.path.insert(0, "tools")
        from download_datasets import map_class
        self.assertEqual(map_class("F-16"), 0)
        self.assertEqual(map_class("drone"), 1)
        self.assertEqual(map_class("bird"), 2)
        self.assertIsNone(map_class("car"))

    def test_shipped_dataset_yaml_is_portable(self):
        # data.yaml must not embed this machine's absolute path, or
        # training breaks on Windows / any other PC. With no `path:`,
        # Ultralytics uses the yaml's own folder as dataset root.
        from pathlib import Path
        text = Path("datasets/synthetic/data.yaml").read_text()
        self.assertNotIn("/home/", text)
        self.assertNotIn(":\\\\", text)
        self.assertIn("train: images/train", text)
