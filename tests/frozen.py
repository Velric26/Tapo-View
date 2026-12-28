"""A picture that stands still although the camera is fine: noticed, repaired, and never imagined."""

from __future__ import annotations

import contextlib
import ctypes
import json
import sys
import threading
import time
import urllib.request
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tapo import config as app_config
from tapo import launch, window_watch
from tapo import native_window as native
from tapo.capture import Capture
from tapo.web.server import ViewerServer
from tapo.window_watch import EVERY, REDRAW, RELOAD, REOPEN, SHOW, Engine, Screen, Watch
from tests.common import check, free_port, get, patch_globals


@contextlib.contextmanager
def viewer(scratch: Path, name: str, cameras: int = 1, **settings):
    """A viewer whose cameras send a new colour twelve times a second."""
    def moving(self) -> None:
        size = (1080, 1920, 3) if self.lane == "hi" else (360, 640, 3)
        self.generation += 1
        self._set_state("live")
        while not self.stopped.wait(1 / 12):
            with self.condition:
                self.seq += 1
                self.native = self.image = np.full(size, (self.seq * 9 % 200 + 40, 90, 200 - self.seq * 9 % 200), np.uint8)
                self.frame_time = self.last_frame_at = time.monotonic()
                self.resolution, self.measured_fps = f"{size[1]}x{size[0]}", 12.0
                self.condition.notify_all()

    folder = scratch / name
    folder.mkdir()
    restore = patch_globals(CONFIG_DIR=folder, CONFIG_PATH=folder / "cameras.json", LOG_PATH=folder / "log.txt",
                            EVENTS_DIR=folder / "events", EVENTS_DB=folder / "events.db")
    config = {**app_config.DEFAULT_CONFIG, "port": free_port(), "camera_events": False, "ui_view": "grid", **settings,
              "cameras": [{"id": f"cam{n}", "name": f"Camera {n}", "host": "127.0.0.1", "rtsp_port": 9, "onvif_port": 9,
                           "user": "u", "password": "p"} for n in range(1, cameras + 1)]}
    server = ViewerServer(config, ("127.0.0.1", config["port"]))
    serving = threading.Thread(target=server.serve_forever, args=(0.05,))
    with patch.object(Capture, "_run", moving):
        serving.start()
        try:
            yield SimpleNamespace(server=server, viewer=server.viewer, config=config, folder=folder,
                                  base=f"http://127.0.0.1:{config['port']}",
                                  log=lambda: (folder / "log.txt").read_text(encoding="utf-8"))
        finally:
            server.stop()
            serving.join(10)
            server.server_close()
            restore()


def check_stopped_pictures(scratch: Path) -> None:
    """The page can only know from /status that one of its pictures no longer arrives."""
    print("\nPictures that stop")
    with viewer(scratch, "pictures") as app:
        def pictures() -> dict:
            return json.loads(get(app.base + "/status")[1])["pictures"]

        other = app.viewer.registry.acquire("cam1", "lo")       # something else that uses the camera, like recording
        assert other is not None
        with urllib.request.urlopen(app.base + "/stream/cam1?q=lo&t=page-1", timeout=5) as response:
            response.read(20_000)
            time.sleep(0.5)
            response.read(20_000)
            check("/status names each picture with the time since it was sent something",
                  0 <= pictures().get("page-1", 99) < 2, str(pictures()))
        deadline = time.monotonic() + 5
        while "page-1" in pictures() and time.monotonic() < deadline:
            time.sleep(0.05)
        check("one that ended is no longer named, although the camera stays live",
              "page-1" not in pictures() and other.snapshot()["state"] == "live", str(pictures()))
        urllib.request.urlopen(app.base + "/stream/cam1?q=lo&t=page-2&again=1", timeout=5).close()
        check("the log says which picture the page had to ask for again",
              "cam1/lo from 127.0.0.1 - the page's picture had stopped" in app.log())

        real, trouble = Capture.wait_frame, []

        class NoMemory(Exception):
            code = -4                                           # what OpenCV raises

        def wait_frame(self, *args, **options):
            if trouble:
                raise trouble.pop()
            return real(self, *args, **options)
        with patch.object(Capture, "wait_frame", wait_frame):
            with urllib.request.urlopen(app.base + "/stream/cam1?q=lo&t=page-3", timeout=5) as response:
                response.read(5_000)
                trouble[:] = [MemoryError("none left"), NoMemory("none left")]
                while trouble:
                    response.read(1_000)
                got = len(response.read(60_000))
            check("a PC short of memory skips pictures instead of ending them", got == 60_000, str(got))
            check("and says so once, not for every picture", app.log().count("short of memory") == 1, app.log()[-400:])
            trouble[:] = [ValueError("something else")]
            with urllib.request.urlopen(app.base + "/stream/cam1?q=lo&t=page-4", timeout=5) as response:
                check("any other error still ends the picture, so that it is asked for again",
                      len(response.read()) < 20_000)
        app.viewer.registry.release(other)


def check_watch() -> None:
    """What the window's own guard concludes, with a clock that only moves when told to."""
    print("\nFrozen window: decisions")

    def follow(*answers, start: float = 100.0, watch: Watch | None = None):
        """Feed one answer every two seconds: seconds since drawn, None for silence, or what ended."""
        watch = watch or Watch()
        watch.rest(start)
        done, now = [], start
        for answer in answers:
            now += EVERY
            ended = isinstance(answer, str)
            repair = watch.look(now, None if ended else answer, answer if ended else "")
            if repair is not None:
                done.append((now - start, repair))
        return watch, done

    log: list[str] = []
    with patch.object(window_watch, "log", log.append):
        _, done = follow(*[0.0, 2.1, 0.4] * 40)
        check("a window that draws is left alone", done == [] and log == [])
        _, done = follow(0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
        check("nothing drawn for some seconds: only the drawing part is replaced", done == [(12.0, REDRAW)], str(done))
        check("and the log says what and why", "nothing is drawn - replacing its drawing part" in log[-1], str(log))
        watch, done = follow(8.0, 10.0, 0.1, 0.1)
        check("then it says that the window works again, and starts from the beginning next time",
              done == [(4.0, REDRAW)] and watch.since is None and "works again" in log[-1]
              and follow(8.0, 10.0, watch=watch)[1] == [(4.0, REDRAW)], str(log))
        _, done = follow(*[8.0 + 2 * n for n in range(20)])
        check("each repair gets ten seconds, then a stronger one follows",
              done == [(4.0, REDRAW), (14.0, RELOAD), (24.0, REOPEN)], str(done))
        _, done = follow(*[20.0] * 200)
        check("and new windows do not keep opening", [step for _, step in done] == [REDRAW, RELOAD, REOPEN, REOPEN], str(done))
        _, done = follow(*[None] * 12)
        check("a page that does not answer for ten seconds is loaded again, then gets a new window",
              done == [(12.0, RELOAD), (22.0, REOPEN)], str(done))
        _, done = follow(0.1, "page")
        check("a page that ended is loaded again at once", done == [(4.0, RELOAD)], str(done))
        _, done = follow(0.1, "engine")
        check("and an engine that ended means a new window", done == [(4.0, REOPEN)], str(done))
        watch = Watch()
        watch.rest(100)
        blank = [watch.look(100 + 2 * n, 0.5, blank=n not in (1, 9)) for n in range(1, 10)]
        check("a blank window is shown again, although its page draws",
              blank == [None, None, SHOW, *[None] * 4, REDRAW, None] and watch.since is None, str(blank))
        _, done = follow(0.1, 9.0, 0.1, None, None, 0.1, 7.0, 1.0)
        check("one late or missing answer is no reason", done == [], str(done))

        watch = Watch()
        watch.rest(100)
        slept = [watch.look(102, 0.0), watch.look(30_000, 29_898.0), watch.look(30_002, 0.1), watch.look(60_000, None),
                 watch.look(60_002, None), watch.look(60_004, 0.0)]
        check("a PC that slept is not a frozen window", slept == [None] * 6, str(slept))

        watch, _ = follow(*[20.0] * 32)
        told = [watch.tell(now) for now in (150.0, 164.5, 300.0)]
        check("the person hears of it once, after a minute of repairs that did not help", told == [False, True, False], str(told))

    if sys.platform != "win32":
        return
    user32 = ctypes.WinDLL("user32")
    user32.CreateWindowExW.restype = wintypes.HWND
    seen = []
    for text in ("", "Live"):
        handle = user32.CreateWindowExW(0, "STATIC", text, 0x10CF0000, 40, 40, 1600, 900, None, None, None, None)
        time.sleep(0.3)                                     # Windows fades it in
        seen.append(window_watch._one_colour(handle))
        user32.DestroyWindow(wintypes.HWND(handle))
    check("a window of one colour is blank, and a single small word in it is enough not to be", seen == [True, False], str(seen))

    screen, states = Screen(), []
    for desktop, display in ((1, 1), (1, 0), (None, 1)):
        with patch.object(screen._user32, "OpenInputDesktop", return_value=desktop):
            screen._display_changed(None, 0x8013, ctypes.pointer(window_watch._PowerSetting(length=4, value=display)))
            states.append(screen.in_use())
    check("nothing is expected of a window while the display is off or the PC is locked", states == [True, False, False], str(states))


def check_start_while_closing(scratch: Path) -> None:
    """The viewer that was just closed still holds the port: the new one waits instead of joining it."""
    print("\nStarting again while the old one closes")
    restore = patch_globals(LOG_PATH=scratch / "again.log", CONFIG_PATH=scratch / "again.json",
                            EVENTS_DIR=scratch / "again-events", EVENTS_DB=scratch / "again.db")
    config = {**app_config.DEFAULT_CONFIG, "port": free_port(), "camera_events": False, "cameras": [
        {"id": "one", "name": "One", "host": "127.0.0.1", "rtsp_port": 9, "onvif_port": 9, "user": "u", "password": "p"}]}
    old = ViewerServer(config, ("127.0.0.1", config["port"]))
    serving = threading.Thread(target=old.serve_forever, args=(0.05,))
    serving.start()

    def close_old(*_, **__) -> bool:
        """The old window is gone and its viewer stops, which takes a moment."""
        old.stop()
        threading.Timer(1.0, old.server_close).start()
        return False
    shown: list[str] = []
    try:
        with patch.object(launch, "load_config", return_value=config), patch.object(launch, "encrypt_saved_passwords"), \
                patch.object(launch, "focus_window", side_effect=close_old), \
                patch.object(launch, "focus_existing_window", return_value=False), \
                patch.object(launch, "_show_window", side_effect=lambda url, *_: shown.append(url)):
            result = launch.cmd_run(SimpleNamespace(window=True, open=False))
        check("it opens its own window once the old one is gone, and not one that closes with it",
              result == 0 and len(shown) == 1 and "linked" not in (scratch / "again.log").read_text(encoding="utf-8"))
    finally:
        serving.join(10)
        restore()


# --- on request: a real window, whose real parts are made to hang -------------------------

def _screen_moves(handle: int) -> bool:
    """Whether the window's own pixels change, as Windows shows them. No word of the app is taken for it."""
    user32, gdi32 = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
    for function in (user32.GetWindowDC, gdi32.CreateCompatibleDC, gdi32.CreateCompatibleBitmap, gdi32.SelectObject):
        function.restype = ctypes.c_void_p
    pointer = ctypes.c_void_p

    def picture():
        area = wintypes.RECT()
        user32.GetWindowRect(pointer(handle), ctypes.byref(area))
        width, height = area.right - area.left, area.bottom - area.top
        window = user32.GetWindowDC(pointer(handle))
        memory = gdi32.CreateCompatibleDC(pointer(window))
        bitmap = gdi32.CreateCompatibleBitmap(pointer(window), width, height)
        before = gdi32.SelectObject(pointer(memory), pointer(bitmap))
        user32.PrintWindow(pointer(handle), pointer(memory), 2)
        gdi32.SelectObject(pointer(memory), pointer(before))
        head = np.array([40, width, -height, 1 | 32 << 16, 0, 0, 0, 0, 0, 0, 0], np.int32)
        pixels = np.zeros((height, width, 4), np.uint8)
        gdi32.GetDIBits(pointer(memory), pointer(bitmap), 0, height, pointer(pixels.ctypes.data), pointer(head.ctypes.data), 0)
        gdi32.DeleteObject(pointer(bitmap))
        gdi32.DeleteDC(pointer(memory))
        user32.ReleaseDC(pointer(handle), pointer(window))
        return pixels[height // 5:, :, :3].astype(int)
    first = picture()
    time.sleep(0.45)
    second = picture()
    return first.shape == second.shape and bool((abs(first - second).max(2) > 6).mean() > 0.2)


def _hang(process: int, hang: bool = True) -> None:
    kernel32, ntdll = window_watch._kernel32(), ctypes.WinDLL("ntdll")
    handle = kernel32.OpenProcess(0x800, False, process)
    (ntdll.NtSuspendProcess if hang else ntdll.NtResumeProcess)(ctypes.c_void_p(handle))
    kernel32.CloseHandle(handle)


def _with_window(scratch: Path, name: str, act) -> None:
    """Open the app's window for `act`, which runs beside it, then close it the way a person does."""
    if sys.platform != "win32":
        return
    engines: list[Engine] = []

    class Seen(Engine):
        def __init__(self, window) -> None:
            super().__init__(window)
            engines.append(self)

    with viewer(scratch, name, 3, window_width=760, window_height=520) as app:
        closed_at: list[float] = []

        def until(condition, seconds: float) -> bool:
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                with contextlib.suppress(Exception):
                    if condition():
                        return True
                time.sleep(0.1)
            return False
        def parts(kind: str) -> list[int]:
            return [process for process, what in engines[-1]._parts.items() if what == kind]
        def moves() -> bool:
            handle = native.find_window(app.config["port"])
            return bool(handle) and _screen_moves(handle)
        app.until, app.parts, app.moves, app.engines, app.closed_at = until, parts, moves, engines, closed_at

        def drive() -> None:
            try:
                if check("the window opens and its pictures move", until(lambda: parts("Gpu") and moves(), 30), app.log()[-500:]):
                    act(app)
            finally:
                ctypes.WinDLL("user32").PostMessageW(wintypes.HWND(native.find_window(app.config["port"])), 0x10, 0, 0)
                closed_at.append(time.monotonic())
        beside = threading.Thread(target=drive)
        beside.start()
        closed: list[float] = []
        with patch.object(native, "Engine", Seen):
            shown = native.run_native_window(app.base + "/", app.config, threading.Event(),
                                             lambda: closed.append(time.monotonic()))
        took = time.monotonic()
        beside.join()
        check("closing it stops the app at once, and the window ends within seconds",
              shown and len(closed) == 1 and closed[0] - closed_at[0] < 2 and took - closed_at[0] < 9,
              f"{shown} {closed} {closed_at} {took}")


def check_real_hangs(scratch: Path) -> None:
    print("\nReal window (--window): the drawing part hangs")

    def act(app) -> None:
        _hang(app.parts("Gpu")[0])
        stood = not app.moves()
        states = [camera["lanes"][lane]["state"] for camera in json.loads(get(app.base + "/status")[1])["cameras"]
                  for lane in ("hi", "lo") if camera["lanes"][lane]["clients"]]
        check("then the screen stands still while every camera reads live", stood and states == ["live"] * 3, str(states))
        check("the pictures move again by themselves", app.until(app.moves, 25), app.log()[-900:])
        check("with a new drawing part and the same window",
              "replacing its drawing part" in app.log() and "loading" not in app.log() and len(app.engines) == 1)
        check("and the log says that it works again", app.until(lambda: "works again" in app.log(), 8), app.log()[-600:])
    _with_window(scratch, "hangs", act)


def check_real_page(scratch: Path) -> None:
    print("\nReal window (--window): the page ends, then hangs")

    def act(app) -> None:
        window_watch._end_process(app.parts("Renderer")[0])
        check("a page that ended comes back", app.until(lambda: "loading the page again" in app.log() and app.moves(), 15),
              app.log()[-900:])
        app.until(lambda: "works again" in app.log(), 8)
        ended = app.parts("Renderer")[0]
        _hang(ended)
        check("and so does one that hangs", app.until(lambda: ended not in app.parts("Renderer") and app.moves(), 35),
              app.log()[-900:])
        check("in the same window", len(app.engines) == 1)
    _with_window(scratch, "page", act)


def check_real_reopen(scratch: Path) -> None:
    print("\nReal window (--window): all of it hangs")

    def act(app) -> None:
        handle = native.find_window(app.config["port"])
        ctypes.WinDLL("user32").MoveWindow(wintypes.HWND(handle), 150, 120, 700, 480, True)
        time.sleep(3)
        for process in list(app.engines[0]._parts):
            _hang(process)
        check("a new window opens and its pictures move",
              app.until(lambda: len(app.engines) == 2 and app.parts("Gpu") and app.moves(), 60), app.log()[-1200:])
        area = wintypes.RECT()
        again = native.find_window(app.config["port"])
        ctypes.WinDLL("user32").GetWindowRect(wintypes.HWND(again), ctypes.byref(area))
        check("in the place of the old one, which is gone",
              again != handle and (area.left, area.top, area.right - area.left, area.bottom - area.top) == (150, 120, 700, 480),
              f"{area.left} {area.top} {area.right} {area.bottom}")
    _with_window(scratch, "reopen", act)


def check_real_closing(scratch: Path) -> None:
    print("\nReal window (--window): closed while it hangs")
    _with_window(scratch, "closing", lambda app: _hang(app.parts("Gpu")[0]))


def check_real_unseen(scratch: Path) -> None:
    print("\nReal window (--window): minimised, covered, and a picture that never changes")

    def act(app) -> None:
        user32 = ctypes.WinDLL("user32")
        handle = wintypes.HWND(native.find_window(app.config["port"]))
        back = []
        for seconds in (16, 2, 1, 2, 1, 2):
            user32.ShowWindow(handle, 6)
            time.sleep(seconds)
            user32.ShowWindow(handle, 9)
            time.sleep(1.5)
            back.append(app.until(app.moves, 2))
        check("a minimised window is not repaired, and moves again whenever it is back",
              back == [True] * 6 and "frozen" not in app.log(), f"{back} {app.log()[-600:]}")
        area = wintypes.RECT()
        user32.GetWindowRect(handle, ctypes.byref(area))
        user32.CreateWindowExW.restype = wintypes.HWND
        cover = user32.CreateWindowExW(8, "STATIC", "Cover", 0x90000000, area.left - 20, area.top - 20,
                                       area.right - area.left + 40, area.bottom - area.top + 40, None, None, None, None)
        time.sleep(16)
        user32.DestroyWindow(wintypes.HWND(cover))
        check("nor is one behind another window", app.until(app.moves, 8) and "frozen" not in app.log(), app.log()[-600:])

        def still(self) -> None:                    # a quiet night: pictures arrive, and all look the same
            self._set_state("live")
            while not self.stopped.wait(1 / 12):
                with self.condition:
                    self.seq += 1
                    self.native = self.image = np.full((360, 640, 3), 20, np.uint8)
                    self.frame_time = self.last_frame_at = time.monotonic()
                    self.condition.notify_all()
        attached = app.log().count("viewer attached")
        with patch.object(Capture, "_run", still):
            for number in (1, 2, 3):
                app.viewer.registry.drop(f"cam{number}")
            app.until(lambda: app.log().count("viewer attached") >= attached + 3, 12)
            time.sleep(16)
        check("nor one whose cameras show a scene without any change",
              "frozen" not in app.log() and "had stopped" not in app.log() and not app.moves(), app.log()[-900:])
    _with_window(scratch, "unseen", act)


def check_real_blank(scratch: Path) -> None:
    print("\nReal window (--window): blank after it was minimised")

    def act(app) -> None:
        user32, handle = ctypes.WinDLL("user32"), wintypes.HWND(native.find_window(app.config["port"]))
        with patch.object(Engine, "show"):              # without the precaution, to see that a blank window is noticed
            for _ in range(8):
                user32.ShowWindow(handle, 6)
                time.sleep(1.5)
                user32.ShowWindow(handle, 9)
                time.sleep(1.5)
                if app.engines[0].blank():
                    break
            else:
                print("  note  this WebView2 never left it blank: nothing to repair")
                return
            check("a blank window really is one", not app.moves())
        check("it is noticed and shown again", app.until(app.moves, 20) and "the window is blank" in app.log(), app.log()[-600:])
    _with_window(scratch, "blank", act)
