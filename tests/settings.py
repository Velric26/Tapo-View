"""The settings file, setup, and what a page may change."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from tapo import config as app_config
from tests.common import ROOT, check, patch_globals

if TYPE_CHECKING:


    pass

def check_cli_surface(scratch: Path) -> None:
    print("\nCLI")
    result = subprocess.run([sys.executable, str(ROOT / "tapoview.py"), "--help"],
                            capture_output=True, text=True, cwd=ROOT, timeout=60)
    check("--help exits 0", result.returncode == 0, result.stderr[-200:])
    for command in ("run", "stop", "setup", "probe", "events"):
        check(f"'{command}' is a documented command", command in result.stdout)
    # a config path inside the scratch area: the log follows it, so nothing lands in the repo
    probed = subprocess.run([sys.executable, str(ROOT / "tapoview.py"), "probe",
                             "--hosts", "127.0.0.1", "--config", str(scratch / "none.json")],
                            capture_output=True, text=True, cwd=ROOT, timeout=90)
    check("a probe of a closed port fails cleanly", probed.returncode != 0)


def check_config(scratch: Path) -> Path:
    print("\nConfig")
    config_path = scratch / "cameras.json"
    restore = patch_globals(CONFIG_PATH=config_path, LOG_PATH=scratch / "smoke.log")
    try:
        config = app_config.load_config(create=True)
        config["cameras"] = [{"id": "camA", "name": "Fixture", "host": "192.0.2.1"}]
        app_config.save_config(config)
        reloaded = app_config.load_config()
        check("config round-trips", reloaded["cameras"][0]["name"] == "Fixture")
        # Every per-camera alert setting has to survive a save and a load. One of
        # them did not, and a slider came back at its default after a restart.
        reloaded["cameras"][0]["alerts"] = {"motion": True, "person": False, "pet": True,
                                            "scores": {"person": 0.55, "pet": 0.3},
                                            "volume": 0.25}
        app_config.save_config(reloaded)
        again = app_config.load_config()
        check("every per-camera alert setting survives a round trip",
              again["cameras"][0]["alerts"] == {"motion": True, "person": False, "pet": True,
                                                "scores": {"person": 0.55, "pet": 0.3},
                                                "volume": 0.25},
              str(again["cameras"][0]["alerts"]))
        # The single confidence this used to be becomes one per class rather than
        # being dropped: it was a deliberate choice when it was set.
        again["cameras"][0]["alerts"] = {"person": True, "score": 0.72}
        app_config.save_config(again)
        migrated = app_config.load_config()["cameras"][0]["alerts"]
        check("an old single confidence migrates to one per class",
              migrated["scores"] == {"person": 0.72, "dog": 0.72, "cat": 0.72}
              and "score" not in migrated,
              str(migrated))
        # A camera that overrides nothing inherits the global rather than pinning a
        # copy of it, so changing the global later reaches every camera that did not
        # ask for something else.
        plain = app_config.load_config()
        plain["alert_scores"] = {"person": 0.5, "pet": 0.2}
        plain["cameras"] = [{"id": "camA", "name": "Fixture", "host": "192.0.2.1"}]
        app_config.save_config(plain)
        reading = app_config.load_config()
        check("a camera that overrides no confidence stores none",
              "scores" not in reading["cameras"][0]["alerts"],
              str(reading["cameras"][0]["alerts"]))
        from tapo.alerts import Alerts as Policy
        check("and inherits the global one, including a global `pet` for both animals",
              Policy(reading).settings(reading["cameras"][0])["scores"]
              == {"person": 0.5, "dog": 0.2, "cat": 0.2},
              str(Policy(reading).settings(reading["cameras"][0])["scores"]))
        reloaded["cameras"] = []
        app_config.save_config(reloaded)
        check("config can be emptied", app_config.load_config()["cameras"] == [])
    finally:
        restore()
    return config_path


def check_config_write(scratch: Path) -> None:
    """A save must not drop a setting the running process has never heard of."""
    print("\nConfig writes")
    scratch = scratch / "config-write"
    scratch.mkdir()
    restore = patch_globals(CONFIG_PATH=scratch / "cameras.json", LOG_PATH=scratch / "cfg.log")
    try:
        config = app_config.load_config(create=True)
        config["port"] = 8770
        app_config.save_config(config)
        fresh = json.loads((scratch / "cameras.json").read_text(encoding="utf-8"))
        fresh["detect_event_model"] = "yolox_m.onnx"        # as if added by hand
        (scratch / "cameras.json").write_text(json.dumps(fresh, indent=2), encoding="utf-8")
        stale = app_config.load_config()                     # a build that knows the key
        stale.pop("detect_event_model")                      # but this copy predates it
        app_config.save_config(stale)                        # a tile click, say
        after = json.loads((scratch / "cameras.json").read_text(encoding="utf-8"))
        check("a save keeps a key this copy of the config does not have",
              after.get("detect_event_model") == "yolox_m.onnx", str(sorted(after)))
        check("and the caller's own values still win", after.get("port") == 8770, str(after.get("port")))
    finally:
        restore()


def check_startup_errors(scratch: Path) -> None:
    """A slip in the settings file, or any crash, is told to someone who has no console."""
    print("\nStartup errors")
    from unittest.mock import patch

    from tapo import cli

    path = scratch / "mistake.json"
    camera = {"id": "door", "host": "192.0.2.1"}

    def refusal(content) -> str:
        path.write_text(json.dumps(content), encoding="utf-8")
        with patch.object(app_config, "fatal", side_effect=SystemExit) as fatal:
            try:
                app_config.load_config()
            except SystemExit:
                return str(fatal.call_args.args[0])
        return ""

    restore = patch_globals(CONFIG_PATH=path)
    try:
        said = refusal({"cameras": [{**camera, "recording": "alway"}]})
        check("a mistyped recording mode is explained by camera and choices",
              "camera door" in said and "always, motion or off" in said, said)
        check("a camera without an id or address is named by its place",
              "number 2" in refusal({"cameras": [camera, {"id": "yard"}]}))
        check("settings of the wrong shape are refused, not crashed on",
              refusal([]) != "" and refusal({"cameras": {"id": "door"}}) != "")
        check("correct settings still load", refusal({"cameras": [camera]}) == "")
    finally:
        restore()

    logged: list[str] = []
    error = RuntimeError("cannot open rtsp://user:secret@192.0.2.1/stream1")
    with patch.object(sys, "argv", ["tapoview.py", "run", "--window"]), \
            patch.object(cli, "cmd_run", side_effect=error), \
            patch.object(cli, "log", side_effect=logged.append), \
            patch.object(cli, "fatal", side_effect=SystemExit) as fatal, \
            patch.object(cli.sys, "stdout", None):
        try:
            cli.main()
        except SystemExit:
            pass
    shown = str(fatal.call_args.args[0]) if fatal.call_args else ""
    check("a crash without a console shows a message and logs where it happened",
          "RuntimeError" in shown and "Traceback" in "".join(logged))
    check("neither of them contains a camera password", "secret" not in shown + "".join(logged))


def check_config_passwords(scratch: Path) -> None:
    """Passwords are encrypted on disk, plain in memory, and never lost by a save."""
    print("\nConfig passwords")
    from unittest.mock import patch

    from tapo import dpapi
    if not dpapi.AVAILABLE:
        print("  skip  DPAPI is Windows only")
        return
    scratch = scratch / "passwords"
    scratch.mkdir()
    path = scratch / "cameras.json"
    restore = patch_globals(CONFIG_PATH=path, LOG_PATH=scratch / "pw.log")
    secret = "fixture-\u00f1-p\"w"
    try:
        legacy = {"port": 8771, "by_hand": 1,
                  "cameras": [{"id": "camA", "host": "192.0.2.1", "password": secret},
                              {"id": "camB", "host": "192.0.2.2"}]}
        path.write_text(json.dumps(legacy), encoding="utf-8")
        check("a plaintext config still loads", app_config.load_config()["cameras"][0]["password"] == secret)
        check("the conversion reports what it encrypted", app_config.encrypt_saved_passwords() == 1)
        disk = json.loads(path.read_text(encoding="utf-8"))
        check("the converted file has no plaintext password",
              "password" not in disk["cameras"][0] and "fixture-" not in path.read_text(encoding="utf-8"))
        disk["cameras"][0].pop("password_dpapi")
        legacy["cameras"][0].pop("password")
        check("and nothing else in it changed", disk == legacy, str(disk))
        check("a second conversion has nothing to do", app_config.encrypt_saved_passwords() == 0)

        config = app_config.load_config()
        camera = config["cameras"][0]
        check("it loads back exactly", camera["password"] == secret and "password_dpapi" not in camera)
        app_config.save_config(config)
        check("a save encrypts, and leaves the running camera alone",
              "fixture-" not in path.read_text(encoding="utf-8")
              and config["cameras"][0] is camera and camera["password"] == secret
              and app_config.load_config()["cameras"][0]["password"] == secret)

        edited = json.loads(path.read_text(encoding="utf-8"))
        edited["cameras"][0]["password"] = "typed-by-hand"
        path.write_text(json.dumps(edited), encoding="utf-8")
        check("a password typed into the file wins",
              app_config.load_config()["cameras"][0]["password"] == "typed-by-hand")
        app_config.encrypt_saved_passwords()
        check("and is what gets encrypted", "typed-by-hand" not in path.read_text(encoding="utf-8")
              and app_config.load_config()["cameras"][0]["password"] == "typed-by-hand")

        before = path.read_bytes()
        with patch.object(dpapi, "protect", side_effect=OSError("fixture")):
            try:
                app_config.save_config(app_config.load_config())
                refused = False
            except OSError:
                refused = True
        check("a failed encryption fails the save instead of writing plaintext",
              refused and path.read_bytes() == before)

        token = json.loads(before)["cameras"][0]["password_dpapi"]
        with patch.object(dpapi, "unprotect", side_effect=OSError("another account")):
            locked = app_config.load_config()
            app_config.save_config(locked)
        check("an undecryptable password survives a save from the wrong account",
              not locked["cameras"][0].get("password")
              and json.loads(path.read_text(encoding="utf-8"))["cameras"][0]["password_dpapi"] == token)
        try:
            dpapi.unprotect("not base64!")
            damaged = False
        except OSError:
            damaged = True
        check("a damaged value is an error, not a crash", damaged)
    finally:
        restore()


def check_setup(scratch: Path) -> None:
    """Running setup again adds and updates cameras; it never breaks the ones that work."""
    print("\nSetup")
    import contextlib
    import io
    from argparse import Namespace
    from unittest.mock import patch

    from tapo import setup_flow

    folder = scratch / "setup"
    folder.mkdir()
    accounts = {"192.0.2.1": ("a", "pw-a"), "192.0.2.2": ("b", "pw-b"), "192.0.2.3": ("a", "pw-a"),
                "192.0.2.4": ("a", "pw-a"), "192.0.2.5": ("z", "unknown")}
    serials = {"192.0.2.1": "S1", "192.0.2.2": "S2", "192.0.2.3": "S3", "192.0.2.4": "S4"}

    def saved(number, user, password, **extra):
        return {"id": f"cam{number}", "name": f"Camera {number}", "host": f"192.0.2.{number}",
                "user": user, "password": password, "serial": f"S{number}", **extra}

    def describe(host, path, user, password, **_):
        return {"state": "ok" if accounts[host] == (user, password) else "denied", "detail": ""}

    def identity(camera):
        host = camera["host"]
        return {"serial": serials[host]} if accounts[host] == (camera["user"], camera["password"]) else {}

    def run(name, cameras, answering, *, replace=False, password=None):
        restore = patch_globals(LOG_PATH=folder / f"{name}.log", CONFIG_PATH=folder / f"{name}.json")
        try:
            app_config.save_config({**app_config.DEFAULT_CONFIG, "cameras": cameras})
            before = (folder / f"{name}.json").read_bytes()
            probe = [{"host": host, **describe(host, "", "a", password or "pw-a")} for host in answering]
            with patch.object(setup_flow, "discover", return_value=answering), \
                    patch.object(setup_flow, "report_probe", return_value=probe), \
                    patch.object(setup_flow, "rtsp_describe", side_effect=describe), \
                    patch.object(setup_flow, "device_identity", side_effect=identity), \
                    patch.object(setup_flow, "arp_table", return_value={}), \
                    patch.object(setup_flow, "ask", side_effect=lambda _prompt, default="": default), \
                    contextlib.redirect_stdout(io.StringIO()) as said:
                setup_flow.cmd_setup(Namespace(hosts=None, user=None, password=password, port=None,
                                               replace=replace))
            config = app_config.load_config()
            return ({camera["id"]: camera for camera in config["cameras"]},
                    said.getvalue(), before, sorted(folder.glob(f"{name}.backup-*")))
        finally:
            restore()

    three = [saved(1, "a", "pw-a"), saved(2, "b", "pw-b", alerts={"motion": True}),
             saved(3, "a", "pw-a", recording="always")]
    cameras, said, before, backups = run("rerun", three, ["192.0.2.2", "192.0.2.1", "192.0.2.4"])
    check("a camera with an account of its own keeps the one that works",
          (cameras["cam2"]["user"], cameras["cam2"]["password"]) == ("b", "pw-b")
          and cameras["cam2"]["serial"] == "S2" and cameras["cam2"]["alerts"]["motion"] is True)
    check("a camera that is switched off stays configured",
          cameras.get("cam3", {}).get("recording") == "always" and "Camera 3 did not answer" in said)
    check("a new camera is added after the others, which keep their places",
          list(cameras) == ["cam1", "cam2", "cam3", "cam4"], str(list(cameras)))
    check("the previous settings are kept in a backup",
          len(backups) == 1 and backups[0].read_bytes() == before and str(backups[0]) in said)

    cameras, *_ = run("refused", [saved(1, "a", "pw-a")], ["192.0.2.1"], password="mistyped")
    check("a mistyped password does not replace a saved one", cameras["cam1"]["password"] == "pw-a")
    cameras, *_ = run("unknown", [saved(1, "a", "pw-a")], ["192.0.2.1", "192.0.2.5"])
    check("a new camera that takes no known account is still listed, to be corrected",
          cameras["cam2"]["host"] == "192.0.2.5" and cameras["cam2"]["user"] == "a")
    cameras, *_ = run("replace", three, ["192.0.2.1"], replace=True)
    check("--replace removes the cameras that were not found", list(cameras) == ["cam1"])
    cameras, said, *_ = run("taken", [saved(1, "a", "pw-a"), {**saved(9, "a", "pw-a"), "host": "192.0.2.3"}],
                            ["192.0.2.1", "192.0.2.3"])
    check("a different camera at a saved address does not inherit the old one's identity",
          "cam9" not in cameras and any(c["serial"] == "S3" and c["host"] == "192.0.2.3" for c in cameras.values())
          and "another camera has its address" in said)


def check_older_settings(scratch: Path) -> None:
    """A settings file from an older version: read as today's, and saved as today's."""
    print("\nSettings of older versions")

    def read(spans, count=3):
        config = app_config.normalize_config({"cameras": [{"id": name, "host": name} for name in "abcdefgh"[:count]],
                                              "layout": spans, "ui_grid_layout": "same"})
        check("the old sizes are gone", "layout" not in config)
        return "".join(camera["id"] for camera in config["cameras"]), config["ui_grid_layout"]

    check("the camera that had the most room comes first, as the large one",
          read([[1, 1], [2, 2], [1, 1]]) == ("bac", "one"))
    check("two that had more room are the two large ones, the largest first",
          read([[1, 1], [1, 2], [1, 1], [2, 2]], 4) == ("dbac", "two"))
    check("equal sizes stay the same size, in the same order",
          read([[1, 1]] * 3) == read([[2, 2]] * 3) == ("abc", "same"))
    check("sizes that make no sense are ignored",
          [read(spans) for spans in ([[2, 2]], "abc", None, [["x"], None, [1, float("inf")]])] == [("abc", "same")] * 4)

    path = scratch / "older.json"
    restore = patch_globals(CONFIG_PATH=path, LOG_PATH=scratch / "older.log")
    try:
        path.write_text(json.dumps({"cameras": [{"id": "a", "host": "h"}, {"id": "b", "host": "h"}],
                                    "layout": [[1, 1], [2, 2]], "alert_score": 0.7, "mine": 1}), encoding="utf-8")
        config = app_config.load_config()
        config["ui_grid_layout"] = "same"
        app_config.save_config(config)
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        check("a choice made since is not undone by the old sizes at the next start",
              app_config.load_config()["ui_grid_layout"] == "same" and on_disk["mine"] == 1
              and not set(on_disk) & set(app_config.RETIRED), str(sorted(set(on_disk) & set(app_config.RETIRED))))
    finally:
        restore()


def check_setting_changes() -> None:
    """What a page may change, before anything is saved."""
    print("\nSetting changes")
    from tapo import settings

    def refused(change, *arguments) -> bool:
        try:
            change(*arguments)
        except ValueError as error:
            return bool(str(error))
        return False

    cameras = [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]
    moved = settings.layout_changes(cameras, {"order": ["b", "a"]})
    check("a new order is the same cameras, and changes nothing else",
          list(moved) == ["cameras"] and moved["cameras"][0] is cameras[1] and moved["cameras"][1] is cameras[0])
    check("an order that loses, repeats or invents a camera is refused",
          all(refused(settings.layout_changes, cameras, {"order": order})
              for order in (None, "ab", ["a"], ["a", "a"], ["a", "b", "c"], ["a", {"id": "b"}])))
    check("recording limits are saved under their own names",
          settings.recording_changes({"enabled": True, "max_gb": 50, "reserve_gb": 0})
          == {"recording": True, "recording_max_gb": 50, "recording_reserve_gb": 0})
    check("a request that changes nothing is refused everywhere",
          refused(settings.recording_changes, {}) and refused(settings.display_changes, {})
          and refused(settings.check_camera, {}) and refused(settings.layout_changes, cameras, {}))
    camera = {"id": "a", "beep": True, "alerts": {"pet": False, "scores": {"dog": 0.3}}}
    before = json.dumps(camera)
    changed = settings.changed_camera(camera, {"beep": False, "volume": 0.2, "scores": {"person": 0.7}})
    check("a camera change adds to its alert settings and leaves the running camera alone",
          changed["beep"] is False and json.dumps(camera) == before
          and changed["alerts"] == {"pet": False, "volume": 0.2, "scores": {"dog": 0.3, "person": 0.7}})


def check_manual() -> None:
    """A setting nobody can look up might as well not exist."""
    print("\nManual")
    manual = (ROOT / "README.md").read_text(encoding="utf-8")
    absent = [name for name in app_config.DEFAULT_CONFIG if f"`{name}`" not in manual]
    check("README explains every setting", not absent, str(absent))
