"""The web server and what the pages ask of it."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from tapo import config as app_config
from tapo.alerts import Alerts
from tapo.collector import Collector
from tapo.store import Store
from tapo.web.server import ViewerServer
from tests.common import ROOT, FakeRegistry, check, free_port, get, patch_globals

if TYPE_CHECKING:


    pass

def check_server(scratch: Path) -> None:
    print("\nServer")
    config_path = scratch / "server-cameras.json"
    # /status builds its review counts through a Store, so without these two the
    # harness opens the live events database and creates the real events folder -
    # the one thing this file promises never to touch.
    restore = patch_globals(CONFIG_PATH=config_path, LOG_PATH=scratch / "server.log",
                            EVENTS_DB=scratch / "server-events.db",
                            EVENTS_DIR=scratch / "server-events")
    try:
        config = app_config.load_config(create=True)
        config["cameras"] = []
        config["camera_events"] = False
        config["bind"] = "127.0.0.1"
        port = free_port()
        server = ViewerServer(config, ("127.0.0.1", port))
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # The launcher meeting a viewer that is already running. It used to reopen
            # the browser on the old process and say so only on a console that the app
            # does not have, which is how a restart can look like it worked and
            # change nothing. The config is this check's own; no browser is opened.
            from types import SimpleNamespace

            from tapo.config import load_config, save_config
            from tapo.launch import cmd_run
            running = load_config(create=True)
            running["cameras"] = [{"id": "camA", "host": "127.0.0.1",
                                   "user": "u", "password": "p"}]
            running["port"] = port
            save_config(running)
            code = cmd_run(SimpleNamespace(window=False, open=False))
            said = (scratch / "server.log").read_text(encoding="utf-8", errors="replace")
            check("a start against a running viewer says so, instead of reopening it",
                  code == 0 and "already running" in said.lower(), f"exit {code}")

            status, payload = get(base + "/status")
            data = json.loads(payload)
            check("/status answers JSON", status == 200 and "cameras" in data, f"status={status}")
            for key in ("monitoring", "collecting", "build", "detections"):
                check(f"/status reports {key}", key in data)
            status, _ = get(base + "/stream/nope?q=lo")
            check("an unknown camera is 404", status == 404, f"status={status}")
            status, _ = get(base + "/stream/nope?q=sideways")
            check("an unknown lane is 400", status == 400, f"status={status}")
            status, _ = get(base + "/favicon.ico")
            check("the icon route answers", status in (200, 204), f"status={status}")
            status, _ = get(base + "/nope")
            check("an unknown path is 404", status == 404, f"status={status}")

            # The writes are unauthenticated by design, so the only thing between a page
            # the user happens to visit and this server is that a browser on this machine
            # names a loopback host and its own origin.
            def raw(path, headers=None, method="GET", data=None):
                request = urllib.request.Request(base + path, method=method, data=data,
                                                 headers=headers or {})
                try:
                    with urllib.request.urlopen(request, timeout=8) as response:
                        return response.status
                except urllib.error.HTTPError as error:
                    return error.code

            check("a request naming another host is refused",
                  raw("/status", {"Host": "evil.example"}) == 403)
            check("and one from another origin is refused",
                  raw("/status", {"Origin": "http://evil.example"}) == 403)
            check("while the page's own request is served",
                  raw("/status", {"Host": f"127.0.0.1:{port}", "Origin": base}) == 200)
            check("another loopback port is refused even without Fetch Metadata",
                  raw("/status", {"Origin": f"http://127.0.0.1:{port + 1}"}) == 403)
            check("another scheme on the same loopback endpoint is refused",
                  raw("/status", {"Origin": f"https://127.0.0.1:{port}"}) == 403)
            check("a malformed Origin is refused without crashing the handler",
                  raw("/status", {"Origin": "http://[broken"}) == 403)
            # A picture may come under the PC's other name; 404 means the request was let in.
            def from_page(path, page, method="GET"):
                headers = {"Host": f"localhost:{port}", "Sec-Fetch-Site": "cross-site", **({"Referer": page} if page else {})}
                return raw(path, headers, method, b"{}" if method == "POST" else None)

            check("our page may ask for a picture under this PC's other name",
                  from_page("/stream/nope?q=lo", base + "/") == 404)
            check("another page may not, whether it names itself, hides or uses another port",
                  [from_page("/stream/nope?q=lo", page) for page in
                   ("http://evil.example/", None, f"http://127.0.0.1:{port + 1}/", f"https://127.0.0.1:{port}/",
                    f"http://127.0.0.1:{port}@evil.example/", "http://[broken")] == [403] * 6)
            check("and nothing but a picture can be had that way",
                  [from_page("/status", base + "/"), from_page("/", base + "/"), from_page("/audio/nope", base + "/"),
                   from_page("/layout", base + "/", "POST"), from_page("/quit", base + "/", "POST")] == [403] * 5)
            check("a GET cannot stop the viewer", raw("/quit") == 404)
            check("a body larger than any real payload is refused",
                  raw("/layout", {"Content-Length": str(64 * 1024 * 1024)}, "POST", b"{}") == 400)
            check("and a negative length is refused rather than blocking a thread",
                  raw("/layout", {"Content-Length": "-1"}, "POST", b"") == 400)
            for payload in (b"[]", b"null", b"1", b'"text"'):
                check(f"a non-object JSON body {payload!r} is refused",
                      raw("/layout", method="POST", data=payload) == 400)
            store = server.viewer.recordings_api().store
            clip = store.begin("range-camera", "Range fixture", 100, "h264", 1920, 1080)
            media = bytes(range(100))
            with store.open_writer(clip["id"]) as writer:
                writer.write(media)
            store.finish(clip["id"], 105, 5)
            path = "/api/recordings/clip/" + clip["id"] + "/video"

            def media_request(suffix="", range_value=None, method="GET"):
                headers = {"Range": range_value} if range_value is not None else {}
                request = urllib.request.Request(base + path + suffix, headers=headers, method=method)
                try:
                    response = urllib.request.urlopen(request, timeout=8)
                except urllib.error.HTTPError as error:
                    response = error
                with response:
                    return response.status, response.read(), response.headers

            for requested, expected, content_range in (
                    ("bytes=10-19", media[10:20], "bytes 10-19/100"),
                    ("bytes=95-", media[95:], "bytes 95-99/100"),
                    ("bytes=-5", media[-5:], "bytes 95-99/100"),
                    ("bytes=0-999", media, "bytes 0-99/100")):
                code, body, headers = media_request(range_value=requested)
                check(f"video range {requested} returns exactly its bytes",
                      code == 206 and body == expected and headers.get("Content-Range") == content_range
                      and int(headers["Content-Length"]) == len(expected))
            for requested in ("bytes=100-", "bytes=-0", "bytes=10-2", "bytes=0-1,3-4",
                              "bytes=-", "bytes=" + "9" * 5000 + "-"):
                code, body, headers = media_request(range_value=requested)
                check(f"invalid video range {requested[:30]} is 416",
                      code == 416 and not body and headers.get("Content-Range") == "bytes */100")
            code, body, headers = media_request(method="HEAD")
            check("video HEAD reports length without sending media",
                  code == 200 and not body and headers.get("Content-Length") == "100"
                  and headers.get("Accept-Ranges") == "bytes")
            code, body, headers = media_request("?download=1&compatible=1")
            check("original download never substitutes a playback copy",
                  code == 200 and body == media and "attachment" in headers.get("Content-Disposition", ""))
            for payload in ({"enabled": "true"}, {"max_gb": True}, {"max_gb": 0},
                            {"max_gb": 1e-20}, {"max_gb": 1e308}, {"reserve_gb": -1}):
                check(f"invalid recording settings {payload} are refused",
                      raw("/api/recordings/settings", method="POST",
                          data=json.dumps(payload).encode()) == 400)
            check("a browser recording timezone is validated",
                  raw("/api/recordings/days?timezone=NoSuch%2FZone") == 400)
        finally:
            server.stop()
            server.server_close()
    finally:
        restore()


def check_page_addresses(scratch: Path) -> None:
    """Every address a page uses has to exist; nothing else would notice one that was renamed."""
    print("\nPage addresses")
    from unittest.mock import patch
    restore = patch_globals(CONFIG_PATH=scratch / "addresses.json", EVENTS_DB=scratch / "addresses-events.db",
                            EVENTS_DIR=scratch / "addresses-events")
    address = re.compile(r"""['"](/[a-z][^'"?]*)['"?]"""
                         r"""(?:\s*\+\s*encodeURIComponent\([^)]*\)(?:\s*\+\s*'([^'?]*))?)?""")
    used = {first + ("cam" + rest if first.endswith("/") else "")
            for page in (ROOT / "tapo" / "web").glob("*.html")
            for first, rest in address.findall(page.read_text(encoding="utf-8"))}
    config = {**app_config.DEFAULT_CONFIG, "review_enabled": True, "cameras": [{"id": "cam", "host": "192.0.2.1"}]}
    server = ViewerServer(config, ("127.0.0.1", 0))
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def missing(path) -> bool:
        for data in (None, b"{}"):
            try:
                with urllib.request.urlopen(urllib.request.Request(base + path, data=data), timeout=8):
                    return False
            except urllib.error.HTTPError as error:
                body = error.read()
                if error.code != 404 or not (b"unknown route" in body or b"Message: Not Found" in body):
                    return False
        return True

    try:
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        with (patch("tapo.viewer.rescan", return_value={"present": [], "moved": [], "missing": []}),
              patch("tapo.viewer.ptz_stop", return_value=True),
              patch("tapo.capture.Registry.acquire", return_value=None),
              patch("tapo.audio.AudioRegistry.acquire", return_value=None)):
            check("the addresses are found in the pages",
                  {"/status", "/layout", "/ptz/cam", "/api/cameras/cam/settings", "/api/event/cam/labels"} <= used)
            check("an address that does not exist is noticed", missing("/notify") and missing("/api/nothing"))
            gone = sorted(path for path in used if missing(path))
            check(f"all {len(used)} addresses the pages use exist", not gone, str(gone))
    finally:
        server.stop()
        server.server_close()
        restore()


def check_camera_settings(scratch: Path) -> None:
    """Settings affect live policy, reject partial failures, and leave evidence intact."""
    print("\nCamera settings and disabled Review")
    from copy import deepcopy
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np

    from tapo.web.server import ViewerServer

    restore = patch_globals(CONFIG_PATH=scratch / "camera-settings.json",
                            EVENTS_DB=scratch / "settings-events.db",
                            EVENTS_DIR=scratch / "settings-events",
                            LOG_PATH=scratch / "settings.log")
    server = collector = None
    acquire_patch = patch("tapo.capture.Registry.acquire", return_value=None)
    acquire_patch.start()
    try:
        seed = Store({"store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0})
        seed.close()
        database_before = app_config.EVENTS_DB.read_bytes()
        cameras = [{"id": "camA", "name": "Fixture A", "host": "192.0.2.1", "beep": True},
                   {"id": "camB", "name": "Fixture B", "host": "192.0.2.2",
                    "min_motion": 9, "alerts": {"scores": {"dog": 0.9}}}]
        config = {"cameras": cameras, "camera_events": False, "collect": False,
                  "detect": True, "detect_provider": "cpu",
                  "review_enabled": False, "alert_scores": {"person": 0.6, "dog": 0.4, "cat": 0.5},
                  "collect_min_motion": 1.5, "store_reserve_gb": 0}
        app_config.save_config(config)
        other_before = deepcopy(cameras[1])
        port = free_port()
        server = ViewerServer(config, ("127.0.0.1", port))
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        def post(path, payload):
            request = urllib.request.Request(base + path, method="POST",
                data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=8) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                return error.code, error.read()

        _, raw = get(base + "/api/cameras/camA/settings")
        inherited = json.loads(raw)
        check("camera settings resolve inherited motion and per-class confidence",
              inherited["min_motion"] == 1.5 and inherited["alerts"]["scores"]
              == {"person": 0.6, "dog": 0.4, "cat": 0.5})
        check("camera gear resolves a missing legacy recording choice to motion",
              inherited["recording"] == "motion" and inherited["recording_enabled"] is False
              and inherited["effective_recording"] == "off")
        for mode in ("always", "off", "motion"):
            status, result = post("/api/cameras/camA/settings", {"recording": mode})
            persisted = app_config.load_config()["cameras"][0]["recording"]
            assert isinstance(result, dict), f"settings response must be an object: {result!r}"
            check(f"camera gear persists {mode} without bypassing the global recording master",
                  status == 200 and result["recording"] == persisted == mode
                  and result["effective_recording"] == "off" and cameras[1] == other_before)

        found = [{"class": "person", "score": 0.7, "box": [0.1, 0.1, 0.1, 0.1]}]
        rings = []
        policy = Alerts(config, ring=lambda volume: rings.append(volume))
        policy.predictions(cameras[0], found, 100)
        policy.predictions(cameras[0], found, 101)
        before_rings = len(rings)
        status, _ = post("/api/cameras/camA/settings",
                         {"scores": {"person": 0.8}, "min_motion": 8, "volume": 0.25})
        changed = Alerts(config, ring=lambda volume: rings.append(volume))
        changed.predictions(cameras[0], found, 200)
        changed.predictions(cameras[0], found, 201)
        check("saved human threshold changes alert decisions without restarting consumers",
              status == 200 and before_rings == 1 and len(rings) == 1)
        saved = json.loads(app_config.CONFIG_PATH.read_text(encoding="utf-8"))
        check("camera settings preserve other cameras and untouched inherited thresholds",
              cameras[1] == other_before and saved["cameras"][1] == other_before
              and server.viewer.alerts.settings(cameras[0])["scores"]
              == {"person": 0.8, "dog": 0.4, "cat": 0.5})

        before_camera = deepcopy(cameras[0])
        before_file = app_config.CONFIG_PATH.read_bytes()
        bad = [{"min_motion": 2, "scores": {"cat": "high"}}, {"min_motion": True},
               {"min_motion": -1}, {"min_motion": 101}, {"volume": float("nan")},
               {"person": 1}, {"scores": {"dog": 1.1}}, {"scores": {}},
               {"scores": {"human": 0.5}}, {"min_motion": "5"},
               {"recording": True}, {"recording": False}, {"recording": "continuous"},
               {"recording": None}, {"recording": "off", "scores": {"dog": 1.1}},
               {}, {"volume": "loud"}, {"beep": 1}, {"name": "x"}]
        rejected = [post("/api/cameras/camA/settings", payload)[0] for payload in bad]
        check("invalid camera settings reject atomically without changing saved or live values",
              all(code == 400 for code in rejected) and cameras[0] == before_camera
              and app_config.CONFIG_PATH.read_bytes() == before_file, str(rejected))
        with patch("tapo.viewer.save_config", side_effect=OSError("fixture disk failure")):
            failed, _ = post("/api/cameras/camA/settings",
                             {"min_motion": 2, "beep": False, "recording": "always"})
        check("failed camera persistence leaves the running policy unchanged",
              failed == 500 and cameras[0] == before_camera
              and app_config.CONFIG_PATH.read_bytes() == before_file)
        check("camera settings reject unknown cameras",
              get(base + "/api/cameras/missing/settings")[0] == 404
              and post("/api/cameras/missing/settings", {"min_motion": 2})[0] == 404)

        baseline = np.zeros((360, 640, 3), dtype=np.uint8)
        moved = baseline.copy()
        moved[20:116, 20:116] = 255
        registry = FakeRegistry({"camA": [(baseline, 0, time.time(), 0),
                                          (moved, 1, time.time(), 0),
                                          (baseline, 2, time.time(), 0)]})
        motion = []
        recorder = SimpleNamespace(motion_active=lambda camera_id: False,
                                   motion=lambda camera, when: motion.append(camera["id"]),
                                   observe=lambda camera, kind, start, end: None)
        collector = Collector(dict(config, recording=True), registry, recording=recorder)
        collector._tick(cameras[0])
        collector._tick(cameras[0])
        ignored = len(motion) == 0
        post("/api/cameras/camA/settings", {"min_motion": 1.5})
        collector._tick(cameras[0])
        check("motion threshold updates reach an existing collector and native recorder",
              ignored and motion == ["camA"] and collector.store is None)

        review_status = [get(base + route)[0] for route in
                         ("/review", "/api/events", "/api/event/fixture", "/api/undo")]
        review_writes = [post(route, {})[0] for route in
                         ("/api/undo", "/api/events/labels", "/api/event/fixture/labels")]
        _, raw = get(base + "/status")
        check("disabled Review rejects both read and write routes without opening its store",
              all(code == 404 for code in review_status + review_writes)
              and json.loads(raw)["review"]["enabled"] is False and server.viewer.review is None)
        check("disabled Review preserves the saved evidence database",
              app_config.EVENTS_DB.read_bytes() == database_before)
    finally:
        if collector is not None:
            collector.stop()
        if server is not None:
            server.stop()
            server.server_close()
        restore()
        acquire_patch.stop()


def check_viewer_changes(scratch: Path) -> None:
    """Moving tiles, finding cameras again, and the end - through the server, as the page does it."""
    print("\nLayout, Find cameras and stopping")
    from unittest.mock import patch
    restore = patch_globals(CONFIG_PATH=scratch / "changes.json", EVENTS_DB=scratch / "changes-events.db",
                            EVENTS_DIR=scratch / "changes-events")
    server = None
    try:
        cameras = [{"id": name, "host": f"192.0.2.{index}", "serial": f"fixture-{name}"}
                   for index, name in enumerate("ab", 1)]
        config = {**app_config.DEFAULT_CONFIG, "cameras": cameras}
        app_config.save_config(config)
        server = ViewerServer(config, ("127.0.0.1", 0))
        viewer = server.viewer
        serving = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        serving.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def send(path, payload=None, origin=base):
            request = urllib.request.Request(base + path, headers={"Origin": origin},
                                             data=None if payload is None else json.dumps(payload).encode())
            try:
                with urllib.request.urlopen(request, timeout=8) as response:
                    body = response.read()
                    return response.status, json.loads(body) if body.startswith(b"{") else {}
            except urllib.error.HTTPError as error:
                return error.code, {}

        def saved():
            return app_config.load_config()

        status, answer = send("/layout", {"order": ["b", "a"]})
        check("a new order is saved and used at once",
              status == 200 and answer["order"] == ["b", "a"]
              and [camera["id"] for camera in saved()["cameras"]] == ["b", "a"]
              and config["cameras"][1] is cameras[0])
        with patch("tapo.viewer.save_config", side_effect=OSError("disk")):
            status, _ = send("/layout", {"order": ["a", "b"]})
        check("an order that cannot be saved is not used either",
              status == 500 and [camera["id"] for camera in config["cameras"]] == ["b", "a"])

        def scan(snapshot):
            """Camera a answers from a new address, while someone mutes it."""
            moving = next(camera for camera in snapshot["cameras"] if camera["id"] == "a")
            moving.update(host="192.0.2.9", model="Fixture")
            viewer.configure_camera("a", {"min_motion": 7})
            return {"found": [], "present": [{"id": "b"}, {"id": "a"}], "learned": [], "missing": [],
                    "moved": [{"id": "a", "from": "192.0.2.1", "to": "192.0.2.9"}]}

        dropped = []
        with (patch("tapo.viewer.rescan", scan),
              patch.object(viewer.registry, "drop", lambda camera_id: dropped.append(("picture", camera_id))),
              patch.object(viewer.audio, "drop", lambda camera_id: dropped.append(("sound", camera_id)))):
            status, answer = send("/rescan", {})
        found = next(camera for camera in saved()["cameras"] if camera["id"] == "a")
        check("Find cameras saves the new address and keeps a change made meanwhile",
              status == 200 and answer["ok"] and (found["host"], found["model"], found["min_motion"])
              == ("192.0.2.9", "Fixture", 7) and cameras[0]["host"] == "192.0.2.9", str(found.get("host")))
        revisions = {camera["id"]: camera["revision"] for camera in send("/status")[1]["cameras"]}
        check("and reconnects only the camera that moved",
              dropped == [("picture", "a"), ("sound", "a")] and revisions == {"a": 1, "b": 0}, str(dropped))

        check("another site cannot stop the viewer",
              send("/quit", {}, "http://evil.example")[0] == 403 and serving.is_alive())
        viewer.stop()
        check("while it stops, everything is refused",
              send("/status")[0] == send("/layout", {"order": ["a", "b"]})[0] == 503)
        viewer.stopping.clear()                 # answer once more, to be asked to quit
        status, _ = send("/quit", {})
        serving.join(5)
        check("the page can stop the viewer", status == 200 and not serving.is_alive())
        viewer.stopping.set()
        began = time.monotonic()
        server.stop()
        check("stopping twice does no harm", time.monotonic() - began < 2)
    finally:
        if server is not None:
            server.stop()
            server.server_close()
        restore()


def check_display(scratch: Path) -> None:
    """The look of the app, in the file and on the page."""
    print("\nDisplay options and pages")
    from tapo.config import DISPLAY_CHOICES, display_settings
    from tapo.web.pages import fill, live_page, recordings_page, review_page
    defaults = {name: choices[0] for name, choices in DISPLAY_CHOICES.items()}
    check("the defaults are the chosen look",
          defaults == {"view": "focus", "grid_layout": "same", "side_panel": "activity", "grid_fit": "whole",
                       "ptz": "pad", "theme": "dark"} and display_settings({}) == defaults
          and all(app_config.DEFAULT_CONFIG["ui_" + name] == value for name, value in defaults.items()))
    check("every listed value is read back from the file",
          all(display_settings({"ui_" + name: value})[name] == value
              for name, choices in DISPLAY_CHOICES.items() for value in choices))
    check("a value nobody recognises reads as the default",
          display_settings({"ui_theme": "pink", "ui_ptz": 7, "ui_view": None, "ui_grid_fit": ["crop"]}) == defaults)
    check("text brought in by one token is never searched for another",
          fill("__A__ __B__", {"__A__": "__B__", "__B__": "b"}) == "__B__ b")
    light = {"cameras": [{"id": "c", "host": "h", "name": "__THEME_CSS__</script>"}], "ui_theme": "light"}
    pages = {"live": live_page(light), "recordings": recordings_page(light), "review": review_page({**light, "review_enabled": True})}
    for name, text in pages.items():
        check(f"the {name} page carries the theme, icons and tabs, with no token left",
              '<html lang="en" data-theme="light">' in text and 'id="i-settings"' in text
              and text.count('aria-current="page"') == 1 and "function setIcon" in text
              and not set(re.findall(r"__[A-Z_]+__", text)) - {"__THEME_CSS__"})
    check("Review is a tab only when it is enabled",
          'href="/review"' not in pages["live"]
          and 'href="/review"' in recordings_page({"review_enabled": True}))
    check("a camera's name cannot close the page's script", "__THEME_CSS__</script>" not in pages["live"])

    restore = patch_globals(CONFIG_PATH=scratch / "display-cameras.json", LOG_PATH=scratch / "display.log",
                            EVENTS_DB=scratch / "display-events.db", EVENTS_DIR=scratch / "display-events")
    try:
        config = app_config.load_config(create=True)
        config.update(cameras=[{"id": "a", "host": "127.0.0.1", "user": "u", "password": "p"},
                               {"id": "b", "host": "127.0.0.1", "user": "u", "password": "p"}],
                      camera_events=False, bind="127.0.0.1", kept="unknown key")
        app_config.save_config(config)
        server = ViewerServer(config, ("127.0.0.1", free_port()))
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"

        def post(payload):
            request = urllib.request.Request(url + "/api/display", method="POST",
                                             data=json.dumps(payload).encode())
            try:
                with urllib.request.urlopen(request, timeout=8) as response:
                    return response.status, json.loads(response.read())
            except urllib.error.HTTPError as error:
                return error.code, json.loads(error.read())
        try:
            for name, choices in DISPLAY_CHOICES.items():
                status, saved = post({name: choices[1]})
                check(f"{name} can be changed on the page",
                      status == 200 and saved[name] == choices[1]
                      and app_config.load_config()["ui_" + name] == choices[1])
            check("a key this version does not know survives", app_config.load_config()["kept"] == "unknown key")
            before = display_settings(config)
            for bad in ({}, {"theme": "pink"}, {"theme": ["dark"]}, {"bind": "0.0.0.0"},
                        {"theme": "dark", "ptz": "none"}):
                check(f"{bad} is refused whole", post(bad)[0] == 400 and display_settings(config) == before)
            broken = patch_globals(save_config=lambda _config: (_ for _ in ()).throw(OSError("disk")))
            try:
                status, _ = post({"theme": "dark"})
            finally:
                broken()
            check("a failed save reports it and changes nothing",
                  status == 500 and display_settings(config) == before)

            store, now = server.viewer.recordings_api().store, time.time()
            clip = store.begin("a", "a", now - 500, "h264", 16, 16, annotated=True)
            with store.open_writer(clip["id"]) as writer:
                writer.write(b"indexed-media-fixture")
            store.finish(clip["id"], now - 300, 200)
            store.record_events("a", [{"kind": "person", "start": now - 480, "end": now - 470},
                                      {"kind": "person", "start": now - 440, "end": now - 430},
                                      {"kind": "pet", "start": now - 350, "end": now - 340}])
            server.viewer.detections._entries[:] = [
                {"id": "a", "time": now - 475, "kind": "person", "score": .9},
                {"id": "b", "time": now - 100, "kind": "dog", "score": .8},
                {"id": "b", "time": now - 80, "kind": "cat", "score": .8},
                {"id": "gone", "time": now - 50, "kind": "person", "score": .8}]
            status, body = get(url + "/api/activity")
            events = json.loads(body)["events"]
            check("recent activity is newest first, joins repeats, and prefers footage",
                  status == 200 and [(event["camera"], event["kind"], event["footage"]) for event in events]
                  == [("b", "dog", False), ("a", "pet", True), ("a", "person", True)]
                  and abs(events[2]["start"] - (now - 480)) < 0.01, events)
        finally:
            server.shutdown()
            server.stop()
            server.server_close()
    finally:
        restore()
