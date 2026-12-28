"""Notices a window that shows an old picture, and repairs it with as little as will do.

The parts of WebView2 are separate programs. When one of them hangs, for example after the PC
ran out of memory, the window keeps its last picture while cameras, server and even the page
carry on, so nothing else in the app can tell. This module can: it asks the page when it last
drew, and Windows whether the window shows anything. `Watch` decides, `Engine` does.
"""

from __future__ import annotations

import ctypes
import time
import uuid
from ctypes import wintypes
from pathlib import PureWindowsPath
from typing import Any

from tapo.console import log

EVERY = 2.0             # seconds between two looks at the page
EVERY_BLANK = 10.0      # and at the window itself, which costs 40 ms on a large screen
LATE = 6.0              # a visible page draws many times a second; this long without is no pause
SILENT = 10.0           # a page this long without an answer hangs
GRACE = 10.0            # what a repair gets before the next, stronger one
REOPEN_AGAIN = 300.0    # a new window that is no better: do not keep opening them
TELL = 60.0             # tell the person when the repairs have not worked for this long

SHOW, REDRAW, RELOAD, REOPEN = range(4)  # from the smallest repair to the largest
_DOING = {SHOW: "showing the page again", REDRAW: "replacing its drawing part", RELOAD: "loading the page again", REOPEN: "opening a new window"}

# Seconds since the page last drew. Drawing is asked for on every look, so it is due even when
# no picture arrives; a page nobody can see does not draw, and is not late.
DRAWN = """(() => {
  const now = performance.now();
  if (document.hidden || window.tapoDrawn === undefined) window.tapoDrawn = now;
  requestAnimationFrame(() => { window.tapoDrawn = performance.now(); });
  return (now - window.tapoDrawn) / 1000;
})()"""


class Watch:
    """Whether the window is frozen, from one answer every `EVERY` seconds, and what to try next."""

    def __init__(self) -> None:
        self.since: float | None = None     # when this freeze was noticed
        self.told = False
        self._next_step = SHOW
        self._next_try = 0.0
        self.rest(0.0)

    def rest(self, now: float) -> None:
        """Nobody can see the window, or it has just opened: what came before says nothing."""
        self._heard = now
        self._late = self._unanswered = self._blank = 0

    def look(self, now: float, drawn: float | None, gone: str = "", blank: bool | None = None) -> int | None:
        """One of the repairs above, or None for nothing to do.

        `drawn` is how many seconds ago the page drew, None while it does not answer.
        `gone` names what ended by itself, "page" or "engine": then there is nothing to wait for.
        `blank` is a window without anything in it, whatever the page believes; None is not looked at.
        """
        if drawn is None:
            self._unanswered += 1
        else:
            self._heard, self._unanswered = now, 0
            self._late = self._late + 1 if drawn > LATE else 0
            self._blank = self._blank if blank is None else self._blank + 1 if blank else 0
        # Never on one answer alone: after a pause, such as the PC sleeping, the first is late by nature.
        if gone:
            trouble, least = f"its {gone} ended", REOPEN if gone == "engine" else RELOAD
        elif self._unanswered > 2 and now - self._heard > SILENT:
            trouble, least = "the page does not answer", RELOAD
        elif self._late > 1:
            trouble, least = "nothing is drawn", REDRAW
        elif self._blank > 1:
            trouble, least = "the window is blank", SHOW
        else:
            if self.since is not None and drawn is not None and not self._late and not self._blank:
                log(f"viewer window works again after {now - self.since:.0f} s")
                self.since, self.told, self._next_step, self._next_try = None, False, SHOW, 0.0
            return None
        if self.since is None:
            self.since = now
        if now < self._next_try:
            return None
        repair = max(self._next_step, least)
        self._next_step = min(repair + 1, REOPEN)
        self._next_try = now + (REOPEN_AGAIN if repair == REOPEN else GRACE)
        log(f"viewer window frozen: {trouble} - {_DOING[repair]}")
        return repair

    def tell(self, now: float) -> bool:
        """True once for a freeze that the repairs do not end."""
        if self.since is None or self.told or now - self.since < TELL:
            return False
        self.told = True
        return True


class Engine:
    """The WebView2 of one window, for a thread that must not hang when the window does."""

    def __init__(self, window) -> None:
        self.window = window
        self.core: Any = None
        self.gone = ""                              # "page" or "engine", once its program ended
        self._parts: dict[int, str] = {}            # process id: what it does
        self._question: Any = None                  # an answer the page still owes

    def on_ui(self, function, seconds: float = 3.0):
        """The function's result from the window's own thread, or TimeoutError if that hangs."""
        from System import Func, Object  # pyright: ignore[reportMissingImports]

        form = self.window.native
        call = form.BeginInvoke(Func[Object](function))
        deadline = time.monotonic() + seconds
        while not call.IsCompleted:
            if time.monotonic() > deadline:
                raise TimeoutError("the window does not react")
            time.sleep(0.01)
        return form.EndInvoke(call)

    def follow(self, core) -> None:
        """Start watching; runs on the window's thread."""
        self.core = core
        self._parts = {int(core.BrowserProcessId): "Browser"}
        core.ProcessFailed += self._failed

    def _failed(self, _, event) -> None:
        what = str(event.ProcessFailedKind)
        log(f"viewer window: {what} ({event.Reason})")
        if what in ("BrowserProcessExited", "RenderProcessExited"):
            self.gone = "engine" if what.startswith("Browser") else self.gone or "page"

    def drawn(self) -> float | None:
        """How many seconds ago the page drew; None if it does not say so within a second."""
        def ask():
            self._parts = {int(part.ProcessId): str(part.Kind) for part in self.core.Environment.GetProcessInfos()}
            return self.core.ExecuteScriptAsync(DRAWN)
        try:
            if self._question is None:
                self._question = self.on_ui(ask)
            deadline = time.monotonic() + 1
            while not self._question.IsCompleted and time.monotonic() < deadline:
                time.sleep(0.02)
            if not self._question.IsCompleted:
                return None
            question, self._question = self._question, None
            return float(question.Result)
        except Exception:                           # no window, no page, or an answer that is none
            return None

    def blank(self) -> bool:
        """Whether Windows shows one single colour where the page should be."""
        try:
            return self.on_ui(lambda: _one_colour(self.window.native.Handle.ToInt64()))
        except Exception:
            return False

    def show(self) -> None:
        """Hide and show the page. After a minimised window returns, WebView2 can leave it blank otherwise."""
        def again():
            self.window.native.webview.Visible = False
            self.window.native.webview.Visible = True
        self.on_ui(again)

    def redraw(self) -> None:
        self.end("Gpu")                             # WebView2 starts a new one by itself

    def reload(self) -> None:
        if not self.gone:
            self.end("Renderer")                    # one that hangs would also load the page
            time.sleep(0.5)
        self.gone, self._question = "", None
        self.on_ui(self.core.Reload)

    def end(self, *kinds: str) -> None:
        """End these parts of this window's own engine, or all of it."""
        for process, kind in self._parts.items():
            if not kinds or kind in kinds:
                _end_process(process)


def _kernel32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                    ctypes.POINTER(wintypes.DWORD)]
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel32


def _end_process(process: int) -> bool:
    """End a part of WebView2. The name is checked: Windows gives the numbers of ended programs away again."""
    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(0x1001, False, process)       # terminate, ask for the name
    if not handle:
        return False
    try:
        size = wintypes.DWORD(1024)
        path = ctypes.create_unicode_buffer(size.value)
        return bool(kernel32.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size))
                    and PureWindowsPath(path.value).name.lower() == "msedgewebview2.exe"
                    and kernel32.TerminateProcess(handle, 1))
    finally:
        kernel32.CloseHandle(handle)


def _one_colour(handle: int) -> bool:
    """Whether the inside of a window is one flat colour, also where other windows cover it."""
    user32, gdi32, pointer = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32"), ctypes.c_void_p
    for function in (user32.GetDC, gdi32.CreateCompatibleDC, gdi32.CreateCompatibleBitmap, gdi32.SelectObject):
        function.restype = pointer
    area = wintypes.RECT()
    user32.GetClientRect(pointer(handle), ctypes.byref(area))
    edge = 12                               # Windows 11 draws its own border and round corners in here
    if min(area.right, area.bottom) < 3 * edge:
        return False
    # Shrunk by averaging, so that even one line of text on an empty page leaves a trace.
    width, height = 256, 144
    head = (ctypes.c_uint32 * 10)(40, width, height, 1 | 24 << 16)
    pixels = ctypes.create_string_buffer(width * height * 3)
    window = pointer(user32.GetDC(pointer(handle)))
    whole, small = pointer(gdi32.CreateCompatibleDC(window)), pointer(gdi32.CreateCompatibleDC(window))
    picture = pointer(gdi32.CreateCompatibleBitmap(window, area.right, area.bottom))
    shrunk = pointer(gdi32.CreateCompatibleBitmap(window, width, height))
    before = pointer(gdi32.SelectObject(whole, picture)), pointer(gdi32.SelectObject(small, shrunk))
    try:
        gdi32.SetStretchBltMode(small, 4)
        done = (user32.PrintWindow(pointer(handle), whole, 3)       # only the inside, as the screen has it
                and gdi32.StretchBlt(small, 0, 0, width, height, whole, edge, edge,
                                         area.right - 2 * edge, area.bottom - 2 * edge, 0x00CC0020))
        gdi32.SelectObject(small, before[1])
        done = done and gdi32.GetDIBits(small, shrunk, 0, height, pixels, ctypes.byref(head), 0) == height
        return bool(done) and pixels.raw == pixels.raw[:3] * (width * height)
    finally:
        gdi32.SelectObject(whole, before[0])
        for drawing in (whole, small):
            gdi32.DeleteDC(drawing)
        for bitmap in (picture, shrunk):
            gdi32.DeleteObject(bitmap)
        user32.ReleaseDC(pointer(handle), window)


class _PowerSetting(ctypes.Structure):
    _fields_ = [("setting", ctypes.c_ubyte * 16), ("length", wintypes.DWORD), ("value", wintypes.DWORD)]


class Screen:
    """Whether anyone could see a window. A display that is off, or a locked PC, stops all drawing."""

    # GUID_CONSOLE_DISPLAY_STATE: 0 off, 1 on, 2 dimmed. Windows says it at once and on every change.
    DISPLAY = (ctypes.c_ubyte * 16)(*uuid.UUID("6fe69556-704a-47a0-8f24-c28d936fda47").bytes_le)

    def __init__(self) -> None:
        self.display = 1
        kind = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(_PowerSetting))
        self._changed = kind(self._display_changed)             # kept: Windows calls it for as long as we run
        self._parameters = (ctypes.c_void_p * 2)(ctypes.cast(self._changed, ctypes.c_void_p).value, None)
        self._handle = ctypes.c_void_p()
        self._user32 = ctypes.WinDLL("user32")
        self._user32.OpenInputDesktop.restype = wintypes.HANDLE
        self._user32.CloseDesktop.argtypes = [wintypes.HANDLE]
        try:
            ctypes.WinDLL("powrprof").PowerSettingRegisterNotification(
                ctypes.byref(self.DISPLAY), 2, ctypes.byref(self._parameters), ctypes.byref(self._handle))
        except (OSError, AttributeError):
            pass                                                # then the display counts as on

    def _display_changed(self, _context, _kind, setting) -> int:
        self.display = int(setting.contents.value)
        return 0

    def in_use(self) -> bool:
        desktop = self._user32.OpenInputDesktop(0, False, 1)    # refused while the PC is locked
        if desktop:
            self._user32.CloseDesktop(desktop)
        return bool(desktop) and self.display != 0
