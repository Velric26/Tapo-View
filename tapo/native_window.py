"""The app's own window: the viewer's pages in WebView2, with no browser involved.

WebView2 ships with Windows 11. pywebview hosts it; this module adds what that host
leaves out: real fullscreen for the Recordings player, a mark other launches can find
the window by, and a refusal to run on the obsolete MSHTML engine pywebview would
otherwise fall back to silently. Anything that prevents a working window is reported
as False, and the caller opens Chrome or Edge instead.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

from tapo.config import CONFIG_DIR, DEFAULT_CONFIG, ICON_PATH, display_settings
from tapo.console import log

MARK = "TapoViewPort"            # window property holding the viewer's port; survives title changes
START_SECONDS = 20.0             # WebView2 normally answers in one or two


def _user32():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SetPropW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.HANDLE]
    user32.GetPropW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
    user32.GetPropW.restype = wintypes.HANDLE
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    return user32


def mark_window(handle: int, port: int) -> None:
    _user32().SetPropW(handle, MARK, port)


def find_window(port: int) -> int:
    """The visible window marked for this port, whichever process owns it, or 0."""
    user32 = _user32()
    found: list[int] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(handle, _):
        if user32.GetPropW(handle, MARK) == port and user32.IsWindowVisible(handle):
            found.append(int(handle))
        return True

    callback = callback_type(visit)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.EnumWindows(callback, 0)
    return found[0] if found else 0


def focus_window(port: int, wait: float = 0.0) -> bool:
    """Bring the running viewer's window forward. `wait` covers one still being created."""
    if sys.platform != "win32":
        return False
    deadline = time.monotonic() + wait
    while not (handle := find_window(port)):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    user32 = _user32()
    if user32.IsIconic(handle):          # restoring a maximised window would shrink it
        user32.ShowWindow(handle, 9)
    user32.SetForegroundWindow(handle)
    return True


def _engine():
    """pywebview on WebView2, or an exception saying why not."""
    import webview
    from webview.platforms import winforms
    if winforms.renderer != "edgechromium":
        raise RuntimeError("the WebView2 runtime is not installed")
    return webview


def _follow_fullscreen(form, core) -> None:
    """Give an element's fullscreen request the whole screen, and put the window back after."""
    import System.Windows.Forms as WinForms  # pyright: ignore[reportMissingImports]

    borderless = getattr(WinForms.FormBorderStyle, "None")
    before: dict = {}

    def changed(sender, _):
        if sender.ContainsFullScreenElement and not before:
            before.update(state=form.WindowState, border=form.FormBorderStyle, bounds=form.Bounds)
            form.WindowState = WinForms.FormWindowState.Normal   # else the taskbar stays on top
            form.FormBorderStyle = borderless
            form.WindowState = WinForms.FormWindowState.Maximized
        elif not sender.ContainsFullScreenElement and before:
            form.WindowState = WinForms.FormWindowState.Normal
            form.FormBorderStyle = before["border"]
            if before["state"] == WinForms.FormWindowState.Maximized:
                form.WindowState = before["state"]
            else:
                form.Bounds = before["bounds"]
            before.clear()

    core.ContainsFullScreenElementChanged += changed


def run_native_window(url: str, config: dict, stopped: threading.Event) -> bool:
    """Show the viewer until its window closes or `stopped` is set. Main thread only.

    False means no usable window appeared, so the caller should open another kind.
    """
    if sys.platform != "win32":
        return False
    try:
        webview = _engine()
    except Exception as exc:                     # a missing package, .NET or runtime
        log(f"native window unavailable: {exc}")
        return False

    port = int(config.get("port", DEFAULT_CONFIG["port"]))
    profile = CONFIG_DIR / "webview-profile"
    failure: list[str] = []

    def supervise(window) -> None:
        from System import Func, Object  # pyright: ignore[reportMissingImports]

        def on_ui(function):
            return window.native.Invoke(Func[Object](function))

        def prepare():
            core = window.native.webview.CoreWebView2
            if core is None:
                return False
            core.Settings.AreBrowserAcceleratorKeysEnabled = True   # F5, Ctrl+F, zoom keys
            _follow_fullscreen(window.native, core)
            mark_window(window.native.Handle.ToInt64(), port)
            return True

        ready = False
        deadline = time.monotonic() + START_SECONDS
        try:
            while not window.events.closed.is_set() and not stopped.is_set():
                if not ready:
                    ready = window.events.shown.is_set() and bool(on_ui(prepare))
                    if ready:
                        log("viewer window opened with WebView2")
                    elif time.monotonic() > deadline:
                        failure.append("WebView2 did not start")
                        break
                stopped.wait(0.25 if ready else 0.05)
        except Exception as exc:
            if not window.events.closed.is_set():        # closing mid-call is not a failure
                failure.append(str(exc))
        if not window.events.closed.is_set():
            window.destroy()

    try:
        profile.mkdir(parents=True, exist_ok=True)
        webview.settings["ALLOW_DOWNLOADS"] = True       # Recordings > Download original
        webview.settings["ALLOW_FILE_URLS"] = False
        window = webview.create_window(
            "Tapo Cameras", url,
            width=int(config.get("window_width", DEFAULT_CONFIG["window_width"])),
            height=int(config.get("window_height", DEFAULT_CONFIG["window_height"])),
            # The page owns dragging, selection and zoom, exactly as in a browser.
            easy_drag=False, draggable=True, text_select=True, zoomable=True,
            background_color="#0b0c0e" if display_settings(config)["theme"] == "dark" else "#f4f4f2")
        # resolve(): Python from the Store redirects this folder, and WebView2 does not see that
        webview.start(supervise, (window,), private_mode=False,
                      storage_path=str(Path(profile).resolve()),
                      icon=str(ICON_PATH) if ICON_PATH.is_file() else None)
    except Exception as exc:
        failure.append(str(exc))
    if failure:
        log(f"native window failed: {failure[0]}")
        return False
    return True
