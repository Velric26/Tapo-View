"""What a page may change, checked before anything is saved.

Every function takes what the page sent and either returns the change to store or
raises ValueError with a sentence the page can show.
"""

import math

from tapo.alerts import KINDS, SCORES
from tapo.config import DISPLAY_CHOICES, RECORDING_MODES, recording_mode

NOTIFICATIONS = {"scores", "beep", "volume", *KINDS}     # changeable only while recognition runs


def _switch(name: str, value) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _number(name: str, value, upper: float = math.inf) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= upper):
        limit = "of 0 or more" if upper == math.inf else f"between 0 and {upper:g}"
        raise ValueError(f"{name} must be a number {limit}")
    return value


def check_camera(payload: dict) -> None:
    if not payload or set(payload) - NOTIFICATIONS - {"min_motion", "recording"}:
        raise ValueError("send only min_motion, scores, motion, person, pet, beep, volume or recording")
    if "recording" in payload and payload["recording"] not in list(RECORDING_MODES):
        raise ValueError("recording must be always, motion or off")
    for name in ("beep", *KINDS):
        if name in payload:
            _switch(name, payload[name])
    for name, upper in (("min_motion", 100), ("volume", 1)):
        if name in payload:
            _number(name, payload[name], upper)
    if "scores" in payload:
        scores = payload["scores"]
        if not isinstance(scores, dict) or not scores or set(scores) - set(SCORES):
            raise ValueError("scores must contain person, dog or cat")
        for kind, value in scores.items():
            _number(f"scores.{kind}", value, 1)


def changed_camera(camera: dict, payload: dict) -> dict:
    """A copy of the camera's saved settings with a checked payload applied."""
    changed = {**camera, "recording": recording_mode(camera)}
    changed.update({name: payload[name] for name in ("beep", "min_motion", "recording") if name in payload})
    alerts = {name: payload[name] for name in (*KINDS, "volume") if name in payload}
    saved = dict(camera.get("alerts") or {})
    if "scores" in payload:
        alerts["scores"] = {**(saved.get("scores") or {}), **payload["scores"]}
    if alerts:
        changed["alerts"] = {**saved, **alerts}
    return changed


def recording_changes(payload: dict) -> dict:
    """The recording master switch and the shared disk allowance."""
    changes = {}
    if "enabled" in payload:
        changes["recording"] = _switch("enabled", payload["enabled"])
    for name in ("max_gb", "reserve_gb"):
        if name in payload:
            value = _number(name, payload[name])
            if not math.isfinite(value * 1e9):
                raise ValueError(f"{name} is too large")
            if name == "max_gb" and value * 1e9 < 1:
                raise ValueError("max_gb must allow at least one byte")
            changes["recording_" + name] = value
    if not changes:
        raise ValueError("send enabled, max_gb or reserve_gb")
    return changes


def display_changes(payload: dict) -> dict:
    """How the app looks. Unknown names and values are refused, not stored."""
    if not payload or any(value not in list(DISPLAY_CHOICES.get(name, ())) for name, value in payload.items()):
        raise ValueError("each display option must be one of its listed values")
    return {"ui_" + name: value for name, value in payload.items()}


def layout_changes(cameras: list[dict], payload: dict) -> dict:
    """The cameras in a new order. Grid shows the first ones large."""
    by_id = {str(camera["id"]): camera for camera in cameras}
    order = payload.get("order")
    if not isinstance(order, list) or sorted(map(str, order)) != sorted(by_id):
        raise ValueError("order must name every configured camera exactly once")
    return {"cameras": [by_id[str(camera_id)] for camera_id in order]}
