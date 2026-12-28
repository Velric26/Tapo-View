"""Windows integration: the browser window used without WebView2, and notices."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from tapo.config import CONFIG_DIR, DEFAULT_CONFIG, ICON_PATH
from tapo.console import log
from tapo.console import say as console_say


def find_app_browser() -> str:
    """Path of Chrome or Edge, whichever is installed, for the app window."""
    for pattern in BROWSER_PATHS:
        path = Path(os.path.expandvars(pattern))
        if path.is_file():
            return str(path)
    return ""


class ViewerWindow:
    """Own one native window; navigation and minimising do not end its lifetime."""

    def __init__(self, handle: int, on_close):
        self.handle = handle
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, args=(on_close,), daemon=True)
        self._thread.start()

    def _watch(self, on_close):
        user32 = _window_api()
        try:
            while not self._stop.wait(0.25):
                if not user32.IsWindow(self.handle):
                    log("viewer window closed - stopping the app")
                    on_close()
                    return
        finally:
            self._done.set()

    def wait(self, timeout=None):
        return self._done.wait(timeout)

    def close(self):
        self._stop.set()
        user32 = _window_api()
        if user32.IsWindow(self.handle):
            user32.PostMessageW(self.handle, 0x0010, 0, 0)  # WM_CLOSE
        if threading.current_thread() is not self._thread:
            self._thread.join()
        self._done.set()


def _window_api():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    return user32


def _process_windows(pids):
    import ctypes
    from ctypes import wintypes

    user32 = _window_api()
    found = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(handle, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        if pid.value in pids and user32.IsWindowVisible(handle):
            found.append(int(handle))
        return True

    callback = callback_type(visit)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.EnumWindows(callback, 0)
    return found


def _profile_windows(profile):
    """Resolve Chrome's profile owner, including its detached/reused process."""
    import json

    script = r'''
    $profile = $env:TAPOVIEW_WINDOW_PROFILE
    $ids = @(Get-CimInstance Win32_Process | Where-Object {
      $_.Name -in @('chrome.exe', 'msedge.exe') -and
      $_.CommandLine -notlike '*--type=*' -and
      $_.CommandLine -match '(?:^|\s)(?:"--user-data-dir=([^"]+)"|--user-data-dir="([^"]+)"|--user-data-dir=([^\s"]+))(?=\s|$)' -and
      [string]::Equals(($Matches[1] + $Matches[2] + $Matches[3]), $profile,
                       [StringComparison]::OrdinalIgnoreCase)
    } | ForEach-Object { $_.ProcessId })
    ConvertTo-Json -InputObject $ids -Compress
    '''
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", script],
        env={**os.environ, "TAPOVIEW_WINDOW_PROFILE": str(profile)},
        capture_output=True, text=True, timeout=10, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    pids = json.loads(result.stdout)
    return _process_windows(set(pids))


def focus_existing_window() -> bool:
    """Focus this app's private-profile window even after navigating to another page."""
    if sys.platform != "win32":
        return False
    handles = _profile_windows(CONFIG_DIR / "window-profile")
    if not handles:
        return False
    user32 = _window_api()
    user32.ShowWindow(handles[0], 9)
    user32.SetForegroundWindow(handles[0])
    return True


def open_viewer_window(url: str, config: dict, *, on_close) -> ViewerWindow:
    """Open/focus the dedicated app window and own its close-to-quit lifecycle."""
    if sys.platform != "win32":
        raise RuntimeError("the linked desktop app requires Windows; use run --open for a browser")
    browser = find_app_browser()
    if not browser:
        raise RuntimeError("Chrome or Edge is required for the linked desktop app")
    profile = CONFIG_DIR / "window-profile"
    profile.mkdir(parents=True, exist_ok=True)
    handles = _profile_windows(profile)
    if handles:
        user32 = _window_api()
        user32.ShowWindow(handles[0], 9)
        user32.SetForegroundWindow(handles[0])
        log("viewer window already open - brought it to the front")
    else:
        width = int(config.get("window_width", DEFAULT_CONFIG["window_width"]))
        height = int(config.get("window_height", DEFAULT_CONFIG["window_height"]))
        process = subprocess.Popen(
            [browser, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run",
             "--no-default-browser-check", "--disable-features=Translate",
             f"--window-size={width},{height}"],
            creationflags=getattr(subprocess, "DETACHED_PROCESS", 0), close_fds=True)
        deadline = time.monotonic() + 30
        next_profile_check = time.monotonic() + 2
        while not handles and time.monotonic() < deadline:
            handles = _process_windows({process.pid})
            if not handles and time.monotonic() >= next_profile_check:
                handles = _profile_windows(profile)
                next_profile_check = time.monotonic() + 2
            if not handles:
                time.sleep(0.1)
        if not handles:
            raise RuntimeError("the viewer browser did not create a desktop window")
        log(f"viewer window opened with {Path(browser).name}")
    return ViewerWindow(handles[0], on_close)


def notice(title: str, message: str) -> None:
    """A Windows notification, for something that happens while nobody asked for anything.

    It needs the .NET that the app's own window already loaded. The log has it in any case.
    """
    log(f"{title}: {message}")

    def show():
        try:
            import clr
            clr.AddReference("System.Windows.Forms")  # pyright: ignore[reportAttributeAccessIssue]
            clr.AddReference("System.Drawing")        # pyright: ignore[reportAttributeAccessIssue]
            import System.Windows.Forms as WinForms  # pyright: ignore[reportMissingImports]
            from System.Drawing import Icon, SystemIcons  # pyright: ignore[reportMissingImports]

            icon = WinForms.NotifyIcon()
            icon.Icon = Icon(str(ICON_PATH)) if ICON_PATH.is_file() else SystemIcons.Warning
            icon.Text = title
            icon.Visible = True
            icon.ShowBalloonTip(10_000, title, message, WinForms.ToolTipIcon.Warning)
            time.sleep(15)                      # the notification goes away with its icon
            icon.Dispose()
        except Exception as exc:                # a notice must never do harm of its own
            log(f"no Windows notification: {exc}")

    threading.Thread(target=show, daemon=True).start()


def notify(title: str, message: str) -> None:
    """Say something where a person will see it: the log, the console, and - when
    there is no console at all - a message box.

    The app has no console, so `say` is silent exactly where this matters most. A launcher that finds a viewer already running used to
    reopen the browser on the old process and produce no other sign of it, which is
    how a restart can look like it worked and change nothing.
    """
    log(f"{title}: {message}")
    console_say(f"{title} - {message}")
    if sys.stdout is None:                      # nowhere to print
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, title, 0x40)
        except Exception:                       # never let a notice break a start
            pass


BROWSER_PATHS = (
    r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
    r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
    r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe",
    r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
)
