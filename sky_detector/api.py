"""Live status API (stdlib only): GET /status, /tracks, /events, /report,
/counts, /stream.mjpg (live MJPEG video). Optional token auth.

Run from the GUI (API button) or standalone:
    python main.py --api 8765        # demo engine + API, no GUI
Then open http://127.0.0.1:8765/status in a browser.
"""
from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("sky_detector.api")


def snapshot(engine) -> dict:
    """JSON-safe snapshot of the engine for API responses."""
    return {
        "stats": engine.stats(),
        "tracks": [
            {
                "id": t.track_id, "label": t.label,
                "x": round(t.center[0], 1), "y": round(t.center[1], 1),
                "confidence": round(t.confidence, 3),
                "hp": t.hp, "max_hp": t.max_hp, "threat": t.threat,
                "speed": round(t.speed, 2),
                "heading_deg": round(t.heading_deg, 1),
                "locked": t.track_id == engine.locked_id,
                "speed_kmh": round(engine.speed_kmh(t), 1),
            }
            for t in engine.tracks
        ],
        "events": [
            {"kind": e.kind, "message": e.message, "track_id": e.track_id}
            for e in engine.events[-50:]
        ],
    }


def make_handler(engine, token: str = ""):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):  # keep console clean
            pass

        def _send_json(self, payload, status=200):
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not token:
                return True
            if self.headers.get("X-API-Token") == token:
                return True
            return f"token={token}" in (self.path.split("?", 1)[1]
                                         if "?" in self.path else "")

        def do_GET(self):  # noqa: N802 (http.server API)
            if not self._authorized():
                self._send_json({"error": "unauthorized — send X-API-Token "
                                          "header or ?token=..."}, 401)
                return
            path = self.path.split("?", 1)[0]
            if path == "/stream.mjpg":
                self._stream_mjpeg()
                return
            snap = snapshot(engine)
            if path in ("/", "/status"):
                self._send_json({"service": "Sky Fighter Jet and Drone Detector",
                                 "version": "3.0.0", **snap["stats"]})
            elif path == "/tracks":
                self._send_json({"tracks": snap["tracks"]})
            elif path == "/events":
                self._send_json({"events": snap["events"]})
            elif path == "/report":
                self._send_json(engine.report())
            elif path == "/counts":
                payload = {"crossing_counts": engine.crossing_counts,
                           "kills": engine.kills}
                if engine.database is not None:
                    payload["database"] = engine.database.summary()
                self._send_json(payload)
            else:
                self._send_json({"error": "not found",
                                 "endpoints": ["/status", "/tracks", "/events",
                                               "/report", "/counts",
                                               "/stream.mjpg"]}, 404)

        def _stream_mjpeg(self):
            import time as _time
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpeg = engine.latest_jpeg
                    if jpeg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: " +
                                         str(len(jpeg)).encode() + b"\r\n\r\n")
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                    _time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


class ApiServer:
    def __init__(self, engine, host: str = "127.0.0.1", port: int = 8765,
                 token: str = ""):
        self.engine = engine
        self.token = token
        self.host = host
        self.port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/status"

    @property
    def running(self) -> bool:
        return self._server is not None

    def start(self) -> str:
        if self._server is not None:
            return self.url
        self._server = ThreadingHTTPServer((self.host, self.port),
                                           make_handler(self.engine, self.token))
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True, name="api-server")
        self._thread.start()
        log.info("API listening on %s", self.url)
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server = None
            log.info("API stopped")
