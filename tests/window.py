"""The app window, and only one of it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from tapo import config as app_config
from tapo.web.server import ViewerServer
from tests.common import ROOT, check, free_port, get, patch_globals


def check_single_instance(scratch: Path) -> None:
    """Two shortcut clicks must end in one viewer, also while the first is still starting."""
    print("\nSingle instance")
    from argparse import Namespace
    from unittest.mock import patch

    from tapo import launch

    restore = patch_globals(LOG_PATH=scratch / "single.log", CONFIG_PATH=scratch / "single.json",
                            EVENTS_DIR=scratch / "single-events", EVENTS_DB=scratch / "single.db")
    port = free_port()
    config = {**app_config.DEFAULT_CONFIG, "port": port,
              "cameras": [{"id": "one", "name": "One", "host": "192.0.2.1", "user": "u", "password": "p"}]}
    first = ViewerServer(config, ("127.0.0.1", port))      # bound, but not answering yet
    try:
        reused: list[int] = []
        with patch.object(launch, "load_config", return_value=config), \
                patch.object(launch, "encrypt_saved_passwords"), \
                patch.object(launch, "_show_window", side_effect=AssertionError("a second viewer started")), \
                patch.object(launch, "is_our_server", side_effect=[False, False, True]), \
                patch.object(launch, "_reuse_viewer", side_effect=lambda *_: reused.append(port) or True):
            result = launch.cmd_run(Namespace(window=True, open=False))
        check("a second launch during startup joins the first viewer", result == 0 and reused == [port])
    finally:
        serving = threading.Thread(target=first.serve_forever, kwargs={"poll_interval": 0.05})
        serving.start()
        first.stop()
        serving.join(10)
        first.server_close()
    again = None
    try:
        again = ViewerServer(config, ("127.0.0.1", port))
    except OSError:
        pass
    check("a restart gets the port back at once", again is not None)
    if again is not None:
        serving = threading.Thread(target=again.serve_forever, kwargs={"poll_interval": 0.05})
        serving.start()
        again.stop()
        serving.join(10)
        again.server_close()
    restore()


def check_native_window(scratch: Path) -> None:
    """The WebView2 window's contract with the service, and when Chrome or Edge steps in."""
    if sys.platform != "win32":
        return
    print("\nNative window")
    import ctypes
    from argparse import Namespace
    from unittest.mock import patch

    from tapo import launch
    from tapo import native_window as native

    restore = patch_globals(LOG_PATH=scratch / "native.log")
    try:
        config = {"port": 8765}
        calls: list[str] = []

        class Fallback:
            def __init__(self, on_close):
                on_close()

            def wait(self, timeout=None):
                return True

            def close(self):
                calls.append("fallback closed")

        def fallback(url, config, on_close):
            calls.append("fallback")
            return Fallback(on_close)

        def show(shown, *, settings=None, stopped=None):
            calls.clear()
            with patch.object(launch, "run_native_window", side_effect=shown), \
                    patch.object(launch, "open_viewer_window", side_effect=fallback):
                launch._show_window("http://fixture/", settings or config, stopped or threading.Event(),
                                 lambda: calls.append("close"))
            return list(calls)

        check("closing the native window stops the service once, without a browser",
              show(lambda url, config, stopped, on_close: on_close() or True) == ["close"])
        check("an unavailable native window opens Chrome or Edge",
              show(lambda *_: False) == ["fallback", "close", "fallback closed"])
        check("native_window: false goes straight to Chrome or Edge",
              show(AssertionError("not asked"), settings={"port": 8765, "native_window": False})
              == ["fallback", "close", "fallback closed"])

        def service_ends(url, config, stopped, on_close):
            stopped.set()
            return True
        check("a service that stops by itself is not asked to stop again", show(service_ends) == [])

        def fails_after_stop(url, config, stopped, on_close):
            stopped.set()
            return False
        check("and opens no browser on its way out", show(fails_after_stop) == [])

        with patch.object(native, "_engine", side_effect=RuntimeError("no runtime")):
            check("a missing WebView2 is reported, not raised",
                  native.run_native_window("http://fixture/", config, threading.Event(), lambda: None) is False)
        with patch("webview.platforms.winforms.renderer", "mshtml"):
            check("the obsolete MSHTML engine is refused",
                  native.run_native_window("http://fixture/", config, threading.Event(), lambda: None) is False)

        user32 = ctypes.WinDLL("user32")
        user32.CreateWindowExW.restype = ctypes.c_void_p
        user32.DestroyWindow.argtypes = [ctypes.c_void_p]
        port = free_port()
        handle = user32.CreateWindowExW(0, "STATIC", "Any title", 0x10CF0000, 0, 0, 200, 100,
                                        None, None, None, None)
        try:
            check("an unmarked window is never taken for the viewer", native.find_window(port) == 0)
            native.mark_window(handle, port)
            check("a second launch finds the window by its mark, not its title",
                  native.find_window(port) == handle and native.find_window(port + 1) == 0)

        finally:
            user32.DestroyWindow(handle)
        check("and not after it closes", not native.focus_window(port))

        with patch.object(launch, "focus_window", return_value=True), \
                patch.object(launch, "_show_window", side_effect=AssertionError("second window")):
            launch._reuse_viewer(Namespace(window=True, open=False), "http://fixture/", config)
        check("a second shortcut click opens no second window", True)
    finally:
        restore()


def check_desktop_lifecycle() -> None:
    """Exercise native HWND lifetime, not a mocked browser-process exit."""
    if sys.platform != "win32":
        return
    print("\nDesktop lifecycle")
    import ctypes
    from ctypes import wintypes

    from tapo.windows import ViewerWindow, _window_api

    user32 = _window_api()
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    user32.SetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
    user32.DestroyWindow.argtypes = [wintypes.HWND]

    def create():
        handle = user32.CreateWindowExW(0, "STATIC", "Lifecycle fixture", 0x00CF0000,
                                       0, 0, 200, 100, None, None, None, None)
        if not handle:
            raise ctypes.WinError()
        return handle

    handle = create()
    closed = threading.Event()
    calls = []

    def on_close():
        calls.append(True)
        closed.set()

    window = ViewerWindow(handle, on_close)
    try:
        user32.SetWindowTextW(handle, "Review fixture")
        user32.ShowWindow(handle, 6)
        check("navigation/title changes and minimising do not quit the app",
              not closed.wait(0.6))
        user32.DestroyWindow(handle)
        check("closing the owned native window requests shutdown exactly once",
              closed.wait(2) and len(calls) == 1)
    finally:
        window.close()
        if user32.IsWindow(handle):
            user32.DestroyWindow(handle)

    handle = create()
    closed = threading.Event()
    window = ViewerWindow(handle, closed.set)
    try:
        window.close()
        user32.DestroyWindow(handle)
        check("service-driven window cleanup does not recursively request shutdown",
              not closed.wait(0.6))
    finally:
        window.close()
        if user32.IsWindow(handle):
            user32.DestroyWindow(handle)


def check_first_start(scratch: Path) -> None:
    """Without cameras the app opens setup; a double click opens the window."""
    print("\nFirst start")
    from argparse import Namespace
    from unittest.mock import patch

    from tapo import cli, launch

    restore = patch_globals(LOG_PATH=scratch / "first.log", CONFIG_PATH=scratch / "first.json")
    try:
        started: list[tuple] = []
        with patch.object(launch, "INSTALLED", True), \
                patch.object(launch, "start_program", side_effect=lambda *words: started.append(words)):
            result = launch.cmd_run(Namespace(window=True, open=False))
        check("the first start of the installed app opens setup", result == 0 and started == [("tapoview.exe", "setup")])

        asked: list[bool] = []
        for words, console in (([], None), ([], sys.stdout), (["run"], None)):
            with patch.object(sys, "argv", ["tapoview", *words]), patch.object(sys, "stdout", console), \
                    patch.object(cli, "cmd_run", side_effect=lambda args: asked.append(args.window) or 0):
                cli.main()
        check("a double click opens the window; a command does only what it says", asked == [True, False, False])
    finally:
        restore()


def check_stop_command(scratch: Path) -> None:
    """The installer relies on this: files of a program that still runs cannot be replaced."""
    print("\nStop command")
    data = scratch / "stop"
    data.mkdir()
    port = free_port()
    (data / "cameras.json").write_text(json.dumps({"port": port, "cameras": [
        {"id": "one", "host": "127.0.0.1", "rtsp_port": 1, "onvif_port": 1}]}), encoding="utf-8")
    environment = {**os.environ, "TAPOVIEW_DATA": str(data)}
    program = [sys.executable, str(ROOT / "tapoview.py")]

    def stop():
        return subprocess.run([*program, "stop"], env=environment, capture_output=True, text=True, timeout=70)

    nothing = stop()
    check("stopping when nothing runs is no error", nothing.returncode == 0, nothing.stderr[-300:])
    viewer = subprocess.Popen([*program, "run"], env=environment, stdout=subprocess.DEVNULL)
    try:
        pid, deadline = 0, time.monotonic() + 20
        while not pid and time.monotonic() < deadline:
            try:
                pid = json.loads(get(f"http://127.0.0.1:{port}/status")[1])["pid"]
            except OSError:
                time.sleep(0.1)
        stopped = stop()
        running = subprocess.run(["tasklist", "/fi", f"pid eq {pid}", "/nh"], capture_output=True, text=True).stdout
        check("stop returns when the process has ended, not before",
              pid > 0 and stopped.returncode == 0 and str(pid) not in running, stopped.stdout + stopped.stderr[-300:])
    finally:
        if viewer.poll() is None:
            viewer.kill()


def check_built(scratch: Path) -> None:
    """The built program has everything it needs. Opens its window for a few seconds."""
    print("\nBuilt program (--built)")
    folder = ROOT / "dist" / "Tapo Cameras"
    data = scratch / "built"
    (data / "models").mkdir(parents=True)
    (data / "models" / "yolox_nano.onnx").write_bytes(b"not a model")       # enough to load what reads models
    port = free_port()
    (data / "cameras.json").write_text(json.dumps({
        "port": port, "detect": True, "recording": True, "window_width": 900, "window_height": 600,
        "cameras": [{"id": "one", "name": "One", "host": "127.0.0.1", "rtsp_port": free_port(), "onvif_port": free_port(),
                     "user": "u", "password": "p", "recording": "always"}]}), encoding="utf-8")
    environment = {**os.environ, "TAPOVIEW_DATA": str(data)}
    viewer = subprocess.Popen([folder / "Tapo Cameras.exe"], env=environment)
    try:
        log, deadline = "", time.monotonic() + 40
        while "opened with WebView2" not in log and viewer.poll() is None and time.monotonic() < deadline:
            time.sleep(0.25)
            log = (data / "tapoview.log").read_text(encoding="utf-8") if (data / "tapoview.log").exists() else ""
        check("a double click opens the app's own window", "opened with WebView2" in log, log[-600:])
        base = f"http://127.0.0.1:{port}"
        pages = {path: get(base + path)[0] for path in ("/", "/recordings", "/favicon.ico")}
        check("its pages and icon are there", set(pages.values()) == {200}, str(pages))
        try:
            get(base + "/audio/one", timeout=2)     # sound and video need the same library
        except OSError:
            pass
        state: dict = {}
        while time.monotonic() < deadline and not (
                state.get("detector", {}).get("model", {}).get("error") and state["cameras"][0]["audio"]["error"]):
            state = json.loads(get(base + "/status")[1])
            time.sleep(0.25)
        model = state["detector"]["model"]
        check("recognition can use the graphics card",
              "DmlExecutionProvider" in model.get("available_providers", []), str(model))
        said = json.dumps(state) + (data / "tapoview.log").read_text(encoding="utf-8")
        check("no library is missing", not any(words in said for words in ("is missing", "not installed", "No module")), said[-900:])
        licences = folder / "_internal" / "licenses"
        check("the licences of its parts come with it", (licences / "LICENSE").is_file()
              and {"Python", "av", "opencv-python", "onnxruntime-directml"} <= {path.name for path in licences.iterdir()})
        check("the passwords are encrypted", '"password"' not in (data / "cameras.json").read_text(encoding="utf-8"))
        stopped = subprocess.run([folder / "tapoview.exe", "stop"], env=environment, capture_output=True, text=True, timeout=70)
        check("and it stops when asked", stopped.returncode == 0 and viewer.wait(15) == 0, stopped.stdout + stopped.stderr)
    finally:
        if viewer.poll() is None:
            viewer.kill()
