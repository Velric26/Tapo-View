"""What the checks share: reporting, redirected paths, and stand-ins for cameras."""

from __future__ import annotations

import importlib
import pkgutil
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import tapo
from tapo.collector import Collector
from tapo.store import Store

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import numpy as np
    from numpy.typing import NDArray

    from tapo.capture import FrameSnapshot

ROOT = Path(__file__).resolve().parent.parent
PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    (PASSED if condition else FAILED).append(name + (f" - {detail}" if detail and not condition else ""))
    print(f"  {'ok  ' if condition else 'FAIL'}  {name}" + (f"   {detail}" if detail and not condition else ""))
    return condition


# Imported up front: a module first imported while a check runs would keep that check's paths.
MODULES = [importlib.import_module(found.name) for found in pkgutil.walk_packages(tapo.__path__, "tapo.")]


def patch_globals(**values):
    """Set a name in every module that imported it; returns a restore callable."""
    if "EVENTS_DIR" in values:
        values.setdefault("RECORDINGS_DIR", Path(values["EVENTS_DIR"]).parent / "recordings")
    if "EVENTS_DB" in values:
        values.setdefault("RECORDINGS_DB", Path(values["EVENTS_DB"]).with_name(
            Path(values["EVENTS_DB"]).stem + "-recordings.db"))
    saved = []
    for name, value in values.items():
        owners = [module for module in MODULES if hasattr(module, name)]
        assert owners, f"no module has {name}"
        for module in owners:
            saved.append((module, name, getattr(module, name)))
            setattr(module, name, value)

    def restore():
        for module, name, original in saved:
            setattr(module, name, original)
    return restore


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def get(url: str, timeout: float = 8.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def store_is_closed(store) -> bool:
    """A sqlite connection that has been closed refuses to answer."""
    try:
        store.db.execute("SELECT 1")
        return False
    except Exception:
        return True


def stored(collector: Collector) -> Store:
    """The store of a collector that was given one to keep evidence in."""
    assert collector.store is not None
    return collector.store


def add_frame(store: Store, event_id: str, lane: str, when: float, path: Path, size: int) -> None:
    """Index a JPEG a test made, the way the collector's own transaction does."""
    with store.lock, store.db:
        store.db.execute("INSERT INTO frames (event, lane, at, path, bytes)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (event_id, lane, when, str(path), size))
        store.db.execute(
            "UPDATE events SET frames=(SELECT COUNT(*) FROM frames WHERE event=? AND lane='lo'),"
            " hd_frames=(SELECT COUNT(*) FROM frames WHERE event=? AND lane='hi'),"
            " bytes=(SELECT COALESCE(SUM(bytes),0) FROM frames WHERE event=?) WHERE id=?",
            (event_id, event_id, event_id, event_id))


class FakeCapture:
    """A camera that hands out prepared frames, so the trigger can be driven by hand."""

    def __init__(self, frames: Iterable[FrameSnapshot]) -> None:
        self.frames = list(frames)
        self.last: FrameSnapshot | None = None
        self.stopped = threading.Event()
        self.label = "fake/lo"

    def latest(self) -> FrameSnapshot | None:
        if self.frames:
            self.last = self.frames.pop(0)
        return self.last

    def full_frame(self) -> FrameSnapshot | None:
        """The native-resolution frame, which is what the closer look asks for."""
        return self.frames[0] if self.frames else self.last


class FakeRegistry:
    """Gives each camera its own prepared frames."""

    def __init__(self, by_camera: Mapping[str, Iterable[FrameSnapshot]]) -> None:
        self.by_camera = {camera_id: FakeCapture(frames) for camera_id, frames in by_camera.items()}

    def acquire(self, camera_id: str, lane: str) -> FakeCapture | None:
        return self.by_camera.get(camera_id)

    def release(self, capture: FakeCapture) -> None:
        pass

    def is_current(self, capture: FakeCapture) -> bool:
        return True


def raw_anchors(size: tuple[int, int], anchors: list[tuple]) -> NDArray[np.float32]:
    """What a YOLOX export returns for a square input: one row per anchor, nothing decoded yet.

    Each anchor is (index, box size in pixels, score) and optionally the class, a person if absent.
    """
    import numpy as np
    raw = np.zeros((1, sum((size[0] // stride) ** 2 for stride in (8, 16, 32)), 85), dtype=np.float32)
    for index, (width, height), score, *kind in anchors:
        raw[0, index, 0:4] = (0.0, 0.0, np.log(width / 8.0), np.log(height / 8.0))
        raw[0, index, 4] = 1.0
        raw[0, index, 5 + (kind[0] if kind else 0)] = score
    return raw
