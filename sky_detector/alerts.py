"""Real-world alerting: webhook POSTs (Slack/Discord/Telegram/custom)
and an audible beep on critical events. Stdlib only, failure-safe:
a dead webhook never crashes detection.
"""
from __future__ import annotations

import json
import logging
import threading
import urllib.request

log = logging.getLogger("sky_detector.alerts")

CRITICAL_KINDS = {"ALERT", "DESTROYED"}


class AlertManager:
    def __init__(self, webhook_url: str = "", sound: bool = True,
                 kinds: set[str] | None = None):
        self.webhook_url = webhook_url.strip()
        self.sound = sound
        self.kinds = kinds or CRITICAL_KINDS
        self.sent = 0
        self.failed = 0

    def notify(self, kind: str, message: str, track_id=None) -> bool:
        if kind not in self.kinds:
            return False
        if self.sound:
            self._beep()
        if self.webhook_url:
            payload = {"service": "Sky Fighter Jet and Drone Detector",
                       "kind": kind, "message": message,
                       "track_id": track_id,
                       "text": f"[{kind}] {message}"}  # Slack/Discord style
            threading.Thread(target=self._post, args=(payload,),
                             daemon=True, name="webhook-alert").start()
        return True

    def _post(self, payload: dict) -> None:
        try:
            req = urllib.request.Request(
                self.webhook_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
            self.sent += 1
            log.info("Webhook alert sent (%s)", payload["kind"])
        except Exception as exc:  # never crash the detector
            self.failed += 1
            log.warning("Webhook alert failed: %s", exc)

    @staticmethod
    def _beep() -> None:
        try:
            import winsound  # Windows
            winsound.Beep(880, 180)
        except Exception:
            try:
                print("\a", end="", flush=True)  # terminal bell fallback
            except Exception:
                pass
