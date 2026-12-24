"""The pages this server serves, kept as files rather than embedded strings."""

import json
import re
from functools import lru_cache
from pathlib import Path

from tapo import BUILD_ID
from tapo.alerts import Alerts
from tapo.config import (
    ICON_PATH,
    display_settings,
    recording_mode,
    resolved_min_motion,
    tile_log_settings,
)
from tapo.constants import BLANK_IMG
from tapo.ptz import ptz_supported

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=16)
def page(name: str) -> str:
    """One page from this folder, read once and kept. `page("live.html")`."""
    return (HERE / name).read_text(encoding="utf-8")


def navigation(config: dict, current: str) -> str:
    """The tabs every page shares. Review is offered only when explicitly enabled."""
    tabs = [("/", "Live", ""), ("/recordings", "Recordings", "")]
    if config.get("review_enabled", False):
        tabs.append(("/review", "Review", ' id="review"'))
    return '<nav class="tabs" aria-label="Main navigation">' + "".join(
        f'<a href="{path}"{extra}{" aria-current=" + chr(34) + "page" + chr(34) if path == current else ""}>{label}</a>'
        for path, label, extra in tabs) + "</nav>"


def shell(config: dict, current: str) -> dict[str, str]:
    """What each page's template shares: theme, icons, tabs and common script."""
    return {
        "__THEME__": display_settings(config)["theme"],
        "__THEME_CSS__": page("theme.css"),
        "__ICONS__": page("icons.svg"),
        "__SHARED_JS__": page("shared.js"),
        "__NAV__": navigation(config, current),
    }


def fill(template: str, values: dict[str, str]) -> str:
    """Substitute every token once: text a value brings in is never searched again."""
    return re.sub("|".join(sorted(map(re.escape, values), key=len, reverse=True)),
                  lambda match: values[match.group()], template)


def live_page(config: dict, alerts: Alerts | None = None,
                recognition: dict | None = None) -> str:
    """The Live page, already holding the state it first draws."""
    watching = bool(config.get("camera_events", True))
    cameras = [{"id": camera["id"], "host": camera.get("host", camera["id"]),
                "name": camera.get("name") or camera.get("host", camera["id"]),
                "model": camera.get("model", ""),
                "ptz": ptz_supported(camera), "beep": bool(camera.get("beep", True)),
                "min_motion": resolved_min_motion(config, camera),
                "recording": recording_mode(camera),
                "recording_enabled": bool(config.get("recording", False)),
                "effective_recording": recording_mode(camera) if config.get("recording", False) else "off",
                "recording_active": bool(config.get("recording", False)
                                         and recording_mode(camera) != "off"),
                "image_recognition_active": False,
                "operation_revision": -1,
                # The resolved settings, not the raw overrides: a camera that
                # inherits the global confidence has none of its own stored, and the
                # tooltip has to be able to name the number it will ring at.
                "alerts": (alerts.settings(camera) if alerts is not None
                           else dict(camera.get("alerts") or {})),
                "events": watching}
               for camera in config.get("cameras", [])]
    tile_log = tile_log_settings(config)
    # stamp the icon with its file time: replacing the file then makes the
    # browser (and so the app window's taskbar icon) fetch it again instead of
    # reusing its cached copy
    stamp = int(ICON_PATH.stat().st_mtime) if ICON_PATH.is_file() else 0
    # A camera chooses its model string during setup, and it lands in a <script>
    # block: json.dumps leaves "<" alone, so "</script>" would close the block and
    # run in the viewer's own origin, where the review API and every frame live.
    def in_script(value) -> str:
        return json.dumps(value).replace("<", "\\u003c")

    replacements = {
        "__CAMS__": in_script(cameras),
        **shell(config, "/"),
        "__DISPLAY__": in_script(display_settings(config)),
        "__TILELOG__": in_script(tile_log),
        "__RECOGNITION__": in_script(recognition if recognition is not None else {
            "enabled": bool(config.get("detect", False)), "revision": -1,
            "running": bool(config.get("detect", False)),
            "view_only": not any(config.get(key, False) for key in ("detect", "recording", "collect"))}),
        "__OVERLAY__": "true" if config.get("overlay_boxes", True) else "false",
        "__BUILD__": BUILD_ID,
        "__ICON__": f"/favicon.ico?v={stamp}",
        "__BLANK__": BLANK_IMG,
    }
    return fill(page("live.html"), replacements)


def review_page(config: dict) -> str:
    """The review page: the contact sheet of what the collector stored."""
    return fill(page("review.html"), shell(config, "/review"))


def recordings_page(config: dict) -> str:
    """The motion-video timeline, independent of the JPEG review library."""
    return fill(page("recordings.html"), shell(config, "/recordings"))
