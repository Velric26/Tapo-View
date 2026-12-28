"""The app's own window: the viewer's pages in WebView2, with no browser involved.

WebView2 ships with Windows 11. pywebview hosts it; this module adds what that host
leaves out: real fullscreen for the Recordings player, a mark other launches can find
the window by, a refusal to run on the obsolete MSHTML engine pywebview would otherwise
fall back to silently, and repairs for a window that froze (see window_watch.py).
Anything that prevents a working window is reported as False, and the caller opens
Chrome or Edge instead.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path

from tapo.config import CONFIG_DIR, DEFAULT_CONFIG, ICON_PATH, display_settings
from tapo.console import log
from tapo.window_watch import (
    EVERY,
    EVERY_BLANK,
    REDRAW,
    RELOAD,
    REOPEN,
    SHOW,
    Engine,
    Screen,
    Watch,
)
from tapo.windows import notice

MARK = "TapoViewPort"            # window property holding the viewer's port; survives title changes
START_SECONDS = 20.0             # WebView2 normally answers in one or two
CLOSE_SECONDS = 5.0              # and closes as fast; one that hangs never does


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


class _Placement(ctypes.Structure):
    _fields_ = [("length", wintypes.UINT), ("flags", wintypes.UINT), ("show", wintypes.UINT),
                ("minimised", wintypes.POINT), ("maximised", wintypes.POINT), ("normal", wintypes.RECT)]


def _placement(handle: int) -> _Placement:
    """Where the window is, also while it hangs: Windows itself knows."""
    placement = _Placement(length=ctypes.sizeof(_Placement))
    _user32().GetWindowPlacement(wintypes.HWND(handle), ctypes.byref(placement))
    return placement


def run_native_window(url: str, config: dict, stopped: threading.Event, on_close: Callable[[], None]) -> bool:
    """Show the viewer until its window closes or `stopped` is set. Main thread only.

    `on_close` runs once, as soon as the person closes the window. False means no usable
    window appeared, so the caller should open another kind.
    """
    if sys.platform != "win32":
        return False
    try:
        webview = _engine()
    except Exception as exc:                     # a missing package, .NET or runtime
        log(f"native window unavailable: {exc}")
        return False
    watch, screen, place = Watch(), Screen(), None
    while True:
        window = _Window(url, config, stopped, on_close, watch, screen, place)
        failure = window.show(webview)
        if failure:
            log(f"native window failed: {failure}")
            return False
        if not window.reopen:
            return True
        place = window.place


class _Window:
    """One window, from opening to gone. A frozen one that nothing else helps asks for another."""

    def __init__(self, url: str, config: dict, stopped: threading.Event, on_close: Callable[[], None],
                 watch: Watch, screen: Screen, place: _Placement | None) -> None:
        self.url, self.config, self.stopped, self.on_close = url, config, stopped, on_close
        self.port = int(config.get("port", DEFAULT_CONFIG["port"]))
        self.watch, self.screen, self.place = watch, screen, place
        self.reopen = False
        self.failure = ""
        self.handle = 0
        self.minimised = self.returned = False
        self.finished = threading.Event()       # nothing of the window is left
        self.supervisor: threading.Thread | None = None

    def show(self, webview) -> str:
        """Returns when the window is gone, with the reason if it never worked."""
        profile = CONFIG_DIR / "webview-profile"
        try:
            profile.mkdir(parents=True, exist_ok=True)
            webview.settings["ALLOW_DOWNLOADS"] = True       # Recordings > Download original
            webview.settings["ALLOW_FILE_URLS"] = False
            window = webview.create_window(
                "Tapo Cameras", self.url,
                width=int(self.config.get("window_width", DEFAULT_CONFIG["window_width"])),
                height=int(self.config.get("window_height", DEFAULT_CONFIG["window_height"])),
                # The page owns dragging, selection and zoom, exactly as in a browser.
                easy_drag=False, draggable=True, text_select=True, zoomable=True,
                background_color="#0b0c0e" if display_settings(self.config)["theme"] == "dark" else "#f4f4f2")
            # resolve(): Python from the Store redirects this folder, and WebView2 does not see that
            webview.start(self._supervise, (window,), private_mode=False,
                          storage_path=str(Path(profile).resolve()),
                          icon=str(ICON_PATH) if ICON_PATH.is_file() else None)
        except Exception as exc:
            self.failure = self.failure or str(exc)
        finally:
            self.finished.set()
        if self.supervisor is not None:
            self.supervisor.join()
        return self.failure

    def _supervise(self, window) -> None:
        """Everything but the window's own events, in a thread beside it."""
        self.supervisor = threading.current_thread()
        engine = Engine(window)
        closed = window.events.closed
        try:
            if self._prepare(window, engine):
                self._keep(closed, engine)
        except Exception as exc:
            if not closed.is_set():             # closing mid-call is not a failure
                self.failure = str(exc) or type(exc).__name__
        if self.reopen:
            engine.end()                        # it hangs, and so would closing the window
        elif closed.is_set() and not self.stopped.is_set():
            log("viewer window closed - stopping the app")
            self.on_close()                     # at once: what is left of the window may take long
        if not closed.is_set():
            threading.Thread(target=window.destroy, daemon=True).start()
        if not self.finished.wait(CLOSE_SECONDS):
            log("viewer window does not finish closing - ending its engine")
            engine.end()

    def _prepare(self, window, engine: Engine) -> bool:
        """Wait for WebView2 and set it up. False if the window closed or the app stopped first."""

        def prepare():
            core = window.native.webview.CoreWebView2
            if core is None:
                return False
            core.Settings.AreBrowserAcceleratorKeysEnabled = True   # F5, Ctrl+F, zoom keys
            _follow_fullscreen(window.native, core)
            engine.follow(core)
            self.handle = window.native.Handle.ToInt64()
            mark_window(self.handle, self.port)
            window.native.Resize += self._resized
            if self.place is not None:                              # a new window goes where the old one was
                _user32().SetWindowPlacement(wintypes.HWND(self.handle), ctypes.byref(self.place))
            return True

        deadline = time.monotonic() + START_SECONDS
        while not window.events.closed.is_set() and not self.stopped.is_set():
            if window.events.shown.is_set() and engine.on_ui(prepare, START_SECONDS):
                log("viewer window opened with WebView2")
                return True
            if time.monotonic() > deadline:
                raise RuntimeError("WebView2 did not start")
            self.stopped.wait(0.05)
        return False

    def _resized(self, form, _) -> None:
        minimised = str(form.WindowState) == "Minimized"
        self.returned = self.returned or (self.minimised and not minimised)
        self.minimised = minimised

    def _keep(self, closed: threading.Event, engine: Engine) -> None:
        """Until the window closes or the app stops, repair it whenever it freezes."""
        self.watch.rest(time.monotonic())
        next_look = next_blank = 0.0
        while not closed.is_set() and not self.stopped.wait(0.25):
            now = time.monotonic()
            if now < next_look and not engine.gone and not self.returned:
                continue
            next_look = now + EVERY
            if _user32().IsIconic(self.handle) or not self.screen.in_use():
                self.watch.rest(now)            # nobody can see it, and it does not draw
                continue
            if self.returned:
                self.returned, repair, next_blank = False, SHOW, now
            else:
                drawn, blank = None if engine.gone else engine.drawn(), None
                if drawn is not None and now >= next_blank:
                    blank = engine.blank()
                    next_blank = now + (EVERY if blank else EVERY_BLANK)
                repair = self.watch.look(now, drawn, engine.gone, blank)
            if closed.is_set():
                return
            if repair == REOPEN:
                self.reopen, self.place = True, _placement(self.handle)
                return
            try:
                if repair == SHOW:
                    engine.show()
                elif repair == REDRAW:
                    engine.redraw()
                elif repair == RELOAD:
                    engine.reload()
            except Exception as exc:            # the next look tries something stronger
                log(f"viewer window: that repair did not work ({type(exc).__name__})")
            if self.watch.tell(now):
                notice("Tapo Cameras is frozen", "The window shows an old picture and could not be repaired. "
                       "Close it and open Tapo Cameras again.")
