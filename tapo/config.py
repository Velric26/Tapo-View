"""Where the tool keeps its state, and the settings file it reads and writes."""

import json
import math
import time
from pathlib import Path

from tapo import APP_DIR, dpapi
from tapo.alerts import KINDS, SCORES, Alerts
from tapo.console import fatal, log, set_log

CONFIG_DIR = APP_DIR                      # where every bit of run-time state lives

LIBRARY_DIR = CONFIG_DIR / "library"      # collected frames and alert snapshots, never in the repo

EVENTS_DIR = LIBRARY_DIR / "events"       # one directory per reviewed-able event

EVENTS_DB = CONFIG_DIR / "events.db"      # the index the review screen pages through

RECORDINGS_DIR = CONFIG_DIR / "recordings"  # original-quality rolling video, separate from review evidence
RECORDINGS_DB = CONFIG_DIR / "recordings.db"

CONFIG_PATH = CONFIG_DIR / "cameras.json"

# Beside the package. Give a new drawing a new name: Explorer keeps showing what it
# remembers under an old one, on the desktop and on the taskbar.
ICON_PATH = Path(__file__).resolve().parent.parent / "tapoview-lens.ico"

# Every setting and its default. README.md says what each one is for; the comments here
# only say what the code has to know as well.
DEFAULT_CONFIG = {
    # -- viewer
    "bind": "127.0.0.1",        # the server has no password: never open it to the network
    "port": 8765,
    "transport": "tcp",
    "fps": 12,
    "hi_width": 1920,           # of the large tile; the enlarged view is always native
    "lo_width": 640,
    "jpeg_quality": 72,
    "native_window": True,
    "window_width": 1600,
    "window_height": 900,
    "monitoring": False,
    "overlay_boxes": True,
    "tile_log_lines": 3,
    "tile_log_fade_seconds": 60,
    "ui_view": "focus",         # each ui_ key takes one of the values in DISPLAY_CHOICES
    "ui_grid_layout": "same",
    "ui_side_panel": "activity",
    "ui_grid_fit": "whole",
    "ui_ptz": "pad",
    "ui_theme": "dark",
    # -- recording: independent of alerts and Review
    "recording": False,
    "recording_max_gb": 100,
    "recording_reserve_gb": 5,
    "recording_pre_seconds": 5,
    "recording_post_seconds": 10,
    "recording_segment_seconds": 60,
    # -- recognition: on a timer, because looking only when something moves would miss
    #    whoever stands still. An open event raises the rate and adds close looks.
    "detect": False,
    "detect_model": "yolox_nano.onnx",
    "detect_event_model": "",   # empty: the same model throughout
    "detect_provider": "auto",
    "detect_gpu_device": 0,
    "detect_fps": 1.0,
    "detect_event_fps": 3.0,
    "detect_zoom_fps": 1.0,     # each close look costs four inferences
    # -- alerts
    "alert_scores": {"person": 0.60, "pet": 0.40},
    "alert_volume": 0.6,
    "alert_listen": True,
    "alert_listen_seconds": 15.0,
    "alert_listen_volume": 1.0,
    # The cameras' own events beep by themselves and obey only the bell, not the other
    # alert settings, so they stay off.
    "camera_events": False,
    "beep_on_motion": False,
    # -- Review: pictures of events, to be labelled
    "review_enabled": False,
    "collect": False,
    "collect_fps": 3,
    "collect_pre_seconds": 5,
    "collect_post_seconds": 10,
    "collect_min_motion": 1.5,  # % of the picture; swaying plants measured about 0.8
    "collect_hd": "on_event",   # on_event | always | off
    "collect_hd_fps": 1,
    "collect_hd_width": 1920,
    "audit": True,              # samples taken by the clock, to show what motion misses
    "audit_min_minutes": 240,
    "audit_max_minutes": 480,
    "audit_seconds": 3.0,
    "store_max_gb": 20,
    "store_max_age_days": 14,
    "store_reserve_gb": 5,
    "day_hours": [7, 19],
    # -- cameras, in the order they are shown: Grid makes the first one or two large
    "cameras": [],
}

# Settings of older versions, replaced by others when the file is read. Saving drops them.
RETIRED = ("alert_score", "beep_on_person", "layout")

RECORDING_MODES = ("always", "motion", "off")


DISPLAY_CHOICES = {
    "view": ("focus", "grid"),
    # how many pictures are large, and on which side
    "grid_layout": ("same", "one", "one_right", "two", "two_right"),
    "side_panel": ("activity", "empty"),
    "grid_fit": ("whole", "crop"),
    "ptz": ("pad", "arrows"),
    "theme": ("dark", "light"),
}


def tile_log_settings(config: dict) -> dict:
    """How the tiles' event logs behave: how many lines, how long each fades.

    One place, because three things have to agree: the page that draws the lines,
    the CSS duration it sets, and the alert feed's window. A line that disappears
    before its fade finishes looks like a bug, so the feed is always a little
    wider than the fade.
    """
    def clamped(key: str, fallback: int, low: int, high: int) -> int:
        """A setting nobody should be able to break from the settings file."""
        try:
            return max(low, min(high, int(config.get(key, fallback))))
        except (TypeError, ValueError):
            return fallback

    return {"lines": clamped("tile_log_lines", 3, 1, 10),
            "seconds": clamped("tile_log_fade_seconds", 60, 3, 120)}


def display_settings(config: dict) -> dict:
    """The `ui_` options, with a value nobody recognises read as the default."""
    return {name: value if (value := config.get("ui_" + name)) in choices else choices[0]
            for name, choices in DISPLAY_CHOICES.items()}


def recording_mode(camera: dict) -> str:
    """Canonical native-video policy; preserve legacy camera opt-outs on migration."""
    value = camera.get("recording")
    if value is False:
        return "off"
    if value is None or value is True or value == "":
        return "motion"
    if isinstance(value, str) and value in RECORDING_MODES:
        return value
    raise ValueError(f"camera {camera.get('id', '')}: recording must be always, motion or off")


def image_recognition_needed(config: dict, camera: dict) -> bool:
    """Demand for image analysis, independent of the global Recognition master."""
    return bool(camera.get("beep", True)) or (
        bool(config.get("recording", False)) and recording_mode(camera) != "off")


def records(camera: dict) -> bool:
    """Whether this camera contributes JPEG review evidence and predictions.

    `collect:false` leaves its live view and alerts running and suppresses review
    images/predictions. Native motion video has its own independent `recording`
    setting; disabling notifications never disables either storage policy.
    """
    value = camera.get("collect")
    if value is None or value == "":
        return True
    return bool(value)


def _slots(span) -> int:
    """How much room an older version gave a camera: `[width, height]`, or 1 if unreadable."""
    try:
        width, height = span
        return max(1, int(width)) * max(1, int(height))
    except (TypeError, ValueError, OverflowError):
        return 1


def normalize_config(config: dict) -> dict:
    """Fill in what each camera needs, and turn the settings of older versions into today's."""
    if "beep_on_person" in config:
        # That key meant "beep when a person is seen", which the event kind now
        # decides by itself; it never meant "beep on motion", so the value does
        # not carry over.
        config.pop("beep_on_person")
        config.setdefault("beep_on_motion", False)
    if "alert_score" in config:
        # One confidence for every class, replaced by one per class. The value is
        # carried over rather than dropped: it was a deliberate choice when set.
        legacy = config.pop("alert_score")
        scores = config.get("alert_scores")
        if not isinstance(scores, dict):
            scores = config["alert_scores"] = {}
        for kind in ("person", "dog", "cat"):
            scores.setdefault(kind, legacy)
    cameras = config.get("cameras", [])
    default_beep = True     # a camera rings for people and pets unless it opts out
    for camera in cameras:
        camera["beep"] = bool(camera.get("beep", default_beep))  # per camera: ring for people/pets
        camera["recording"] = recording_mode(camera)
        # Local alert toggles, per camera: what this camera is allowed to ring for.
        # Written out rather than left implicit, because these are the three
        # switches the tile and the enlarged view flip.
        given = camera.get("alerts") if isinstance(camera.get("alerts"), dict) else {}
        alerts = Alerts.defaults()
        for key in KINDS:
            if key in given:
                alerts[key] = bool(given[key])
        alerts.pop("score", None)
        # Every numeric setting has to be carried, not just the ones that existed
        # when this was written: dropping one silently resets it to the default on
        # the next load, which is how a volume slider came back to 0.6.
        for key in ("volume",):
            if given.get(key) in (None, ""):
                continue
            try:
                alerts[key] = round(min(1.0, max(0.0, float(given[key]))), 3)
            except (TypeError, ValueError):
                log(f"camera {camera.get('id')}: alerts.{key} {given[key]!r} is not a number, "
                    f"using the global default")
        # ... including the per-class confidences, and including the single one this
        # used to be, which becomes the value for both classes.
        stored = given.get("scores")
        if not isinstance(stored, dict):
            stored = {}
        scores = {}
        # `pet` is kept alongside, so a camera that never named the two animals
        # separately still inherits it; the policy does the mapping.
        for kind in SCORES:
            value = stored.get(kind, given.get("score"))
            if value in (None, ""):
                continue
            try:
                scores[kind] = round(min(1.0, max(0.0, float(value))), 3)
            except (TypeError, ValueError):
                log(f"camera {camera.get('id')}: alerts {kind} score {value!r} is not a number")
        # `pet` is the alias the classes were split from: kept when the camera names
        # it, so a hand-written value survives, but the legacy single threshold does
        # not invent a second copy of itself here.
        if stored.get("pet") not in (None, ""):
            try:
                scores["pet"] = round(min(1.0, max(0.0, float(stored["pet"]))), 3)
            except (TypeError, ValueError):
                log(f"camera {camera.get('id')}: alerts score {stored['pet']!r} is not a number")
        alerts["scores"] = scores
        if not scores:
            alerts.pop("scores")        # inherit the global rather than pinning the default
        camera["alerts"] = alerts
        # A camera answers to its name; the model is the fallback for one that has
        # never been asked what it is, the current address the last resort.
        camera["name"] = str(camera.get("name") or camera.get("model") or camera.get("host", camera["id"]))
    # Grid once gave every camera its own size. Whoever had the most room comes first now.
    spans = config.pop("layout", None)
    if isinstance(spans, list) and len(spans) == len(cameras):
        slots = [_slots(span) for span in spans]
        large = sum(size > min(slots) for size in slots)
        if large:
            order = sorted(range(len(cameras)), key=lambda index: -slots[index])
            config["cameras"] = [cameras[index] for index in order]
            config["ui_grid_layout"] = "one" if large == 1 else "two"
    return config


def resolved_min_motion(config: dict, camera: dict) -> float:
    """The effective changed-frame percentage, including the inherited floor."""
    fallback = DEFAULT_CONFIG["collect_min_motion"]
    for value in (config.get("collect_min_motion", fallback), camera.get("min_motion")):
        if value in (None, ""):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            fallback = max(0.0, min(100.0, number))
    return fallback


def use_config(path: str | Path) -> None:
    """Point the tool at another settings file - the CLI's `--config`.

    The log follows it, which is what lets an isolated run (the smoke check, a
    fixture) leave the real installation completely untouched.
    """
    global CONFIG_PATH
    CONFIG_PATH = Path(path).resolve()
    set_log(CONFIG_PATH.with_suffix(".log"))


def _seal_cameras(cameras: list) -> list:
    """The cameras as they go to disk: `password` replaced by an encrypted `password_dpapi`.

    Returns copies, because live consumers hold the originals. An encryption failure
    raises, which callers treat as a failed save: it must never fall back to plaintext.
    """
    sealed = []
    for camera in cameras:
        if dpapi.AVAILABLE and isinstance(camera, dict) and camera.get("password"):
            camera = {**camera, "password_dpapi": dpapi.protect(str(camera["password"]))}
            del camera["password"]
        sealed.append(camera)
    return sealed


def _open_cameras(cameras: list) -> None:
    """Decrypt in place. A password typed into the file by hand wins over the stored one."""
    for camera in cameras:
        if not isinstance(camera, dict) or not camera.get("password_dpapi"):
            continue
        if not camera.get("password"):
            try:
                if not dpapi.AVAILABLE:
                    raise OSError("it was encrypted on Windows")
                camera["password"] = dpapi.unprotect(str(camera["password_dpapi"]))
            except OSError as exc:
                # Kept, so a save made from here does not destroy what the right account can read.
                log(f"config: cannot decrypt the password of {camera.get('id')}: {exc} - "
                    "it opens only for the Windows account that saved it; run setup to enter it again")
                continue
        del camera["password_dpapi"]


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def encrypt_saved_passwords(path: Path | None = None) -> int:
    """Encrypt plaintext passwords already in a settings file, changing nothing else in it."""
    path = path or CONFIG_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    cameras = data.get("cameras") or []
    plain = sum(1 for camera in cameras if isinstance(camera, dict) and camera.get("password"))
    if plain and dpapi.AVAILABLE:
        data["cameras"] = _seal_cameras(cameras)
        _write_json(path, data)
        log(f"config: encrypted {plain} saved password(s) in {path.name}")
        return plain
    return 0


def back_up_config() -> Path | None:
    """Copy the settings file aside before a step that rewrites it; None if there is none yet."""
    if not CONFIG_PATH.exists():
        return None
    encrypt_saved_passwords()       # a password typed in by hand must not reach the copy
    copy = CONFIG_PATH.with_name(f"{CONFIG_PATH.stem}.backup-{time.strftime('%Y%m%d-%H%M%S')}.json")
    copy.write_bytes(CONFIG_PATH.read_bytes())
    return copy


def load_config(create: bool = False) -> dict:
    if not CONFIG_PATH.exists():
        if not create:
            fatal(f"no config at {CONFIG_PATH} - run setup first")
        return json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fatal(f"cannot read {CONFIG_PATH}: {exc}")
    # The file is meant to be edited by hand, so a slip in it gets an answer.
    if not isinstance(data, dict):
        fatal(f"cannot use {CONFIG_PATH}: the settings must be one object in braces")
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    config.update(data)
    cameras = config["cameras"] = config.get("cameras") or []
    if not isinstance(cameras, list):
        fatal(f"cannot use {CONFIG_PATH}: 'cameras' must be a list")
    for number, camera in enumerate(cameras, 1):
        if not isinstance(camera, dict) or not camera.get("id") or not camera.get("host"):
            fatal(f"cannot use {CONFIG_PATH}: camera number {number} needs an 'id' and a 'host'")
    _open_cameras(cameras)
    try:
        return normalize_config(config)
    except (TypeError, ValueError) as exc:
        fatal(f"cannot use {CONFIG_PATH}: {exc}")


def save_config(config: dict) -> None:
    """Write the config, keeping any top-level key the file has and this copy does not.

    The running viewer holds its config in memory and saves it on any tile change -
    a bell, a toggle, two cameras swapped, a rescan. That copy was built from the defaults of
    the build that started it, so a key added by hand afterwards, or one a newer build
    knows and this one does not, is simply absent from it: the save would drop the
    setting without a word. Keeping the file's extra keys is what makes editing it safe
    while the viewer runs.
    """
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    merged = dict(config)
    try:
        on_disk = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        on_disk = {}
    kept = ([key for key in on_disk if key not in merged and key not in RETIRED]
            if isinstance(on_disk, dict) else [])
    for key in kept:
        merged[key] = on_disk[key]
    if kept:
        log("config: kept " + str(len(kept)) + " key(s) this build does not know - "
            + ", ".join(sorted(kept)))
    merged["cameras"] = _seal_cameras(merged.get("cameras") or [])
    _write_json(CONFIG_PATH, merged)
    log(f"config written: {CONFIG_PATH}")
