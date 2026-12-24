"""Holds the lanes a background consumer needs, with or without a browser."""

import threading

from tapo.capture import Capture, Registry
from tapo.console import log
from tapo.constants import MONITOR_LANE


class Monitor(threading.Thread):
    """Holds the lanes a background consumer needs, with or without a browser.

    Only an HTTP handler ever asks the registry for a stream, so anything running
    in the background - a detector, an evidence buffer - would stop the moment the
    last page went away. Holding the lane itself fixes that: the registry's client
    count is already what suppresses the idle teardown, and the capture keeps
    decoding at its configured frame rate whether or not a tile is on screen.

    The loop also re-acquires after a rescan. That drops the old capture, and a
    holder left with a retired one would sit there watching nothing, which is the
    quietest possible failure.
    """

    TICK_SECONDS = 2.0

    def __init__(self, config: dict, registry: Registry):
        super().__init__(name="monitor", daemon=True)
        self.registry = registry
        self.cameras = list(config.get("cameras", []))
        self.lane = MONITOR_LANE
        self.stopped = threading.Event()
        self._lock = threading.Lock()
        self._held: dict[str, Capture] = {}

    def run(self) -> None:
        log(f"monitoring on: holding the {self.lane} lane for {len(self.cameras)} camera(s)")
        while not self.stopped.is_set():
            for camera in self.cameras:
                try:
                    self._ensure(str(camera["id"]))
                except Exception as exc:      # a holder must never die on one camera
                    log(f"monitor {camera.get('id')}: {exc!r}")
            if self.stopped.wait(self.TICK_SECONDS):
                break

    def _ensure(self, camera_id: str) -> None:
        with self._lock:
            held = self._held.get(camera_id)
        if held is not None and not held.stopped.is_set() and self.registry.is_current(held):
            return
        if held is not None:
            log(f"monitor {camera_id}: re-acquiring the {self.lane} lane")
            self.registry.release(held)       # retired by a rescan, or its reader died
        capture = self.registry.acquire(camera_id, self.lane)
        with self._lock:
            if capture is None:
                self._held.pop(camera_id, None)
                return
            self._held[camera_id] = capture
        log(f"monitor {camera_id}: holding {capture.label}")

    def stop(self) -> None:
        self.stopped.set()
        with self._lock:
            held = list(self._held.values())
            self._held.clear()
        for capture in held:
            self.registry.release(capture)
        log("monitoring off")

    def status(self) -> dict:
        """Per-camera view of what monitoring is holding, for /status."""
        with self._lock:
            held = dict(self._held)
        cameras = {}
        for camera_id, capture in held.items():
            snapshot = capture.snapshot()
            cameras[camera_id] = {"lane": capture.lane, "state": snapshot["state"],
                                  "frame_age": snapshot["frame_age"], "fps": snapshot["fps"]}
        return {"enabled": True, "lane": self.lane, "cameras": cameras}
