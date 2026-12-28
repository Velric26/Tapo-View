"""Starting the viewer: one instance, its window, and an orderly stop."""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from tapo import APP, INSTALLED
from tapo.config import (
    CONFIG_PATH,
    DEFAULT_CONFIG,
    encrypt_saved_passwords,
    load_config,
)
from tapo.console import fatal, log, say
from tapo.native_window import focus_window, run_native_window
from tapo.ptz import warm_capabilities
from tapo.web.server import ViewerServer
from tapo.windows import focus_existing_window, notify, open_viewer_window

PORT_ATTEMPTS = 20              # with a viewer that is ending each takes 2 s, with another program 0.3 s


def _status(host: str, port: int) -> dict:
    """What the viewer on this port says about itself; empty if none runs there."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    try:
        with urllib.request.urlopen(f"http://{probe_host}:{port}/status", timeout=2) as response:
            status = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return {}
    return status if isinstance(status, dict) and status.get("app") == APP.lower() else {}


def is_our_server(host: str, port: int) -> bool:
    return bool(_status(host, port))


def viewer_url(config: dict) -> str:
    host = config.get("bind", "127.0.0.1")
    host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    return f"http://{host}:{int(config.get('port', DEFAULT_CONFIG['port']))}/"


def _show_window(url: str, config: dict, stopped: threading.Event, on_close) -> None:
    """Hold the main thread on the app's window; `on_close` runs once if the person closes it.

    WebView2 first, Chrome or Edge if that cannot open. `stopped` means the service
    ended by itself, so the window goes without asking for another shutdown.
    """
    if config.get("native_window", True) and run_native_window(url, config, stopped, on_close):
        return
    if stopped.is_set():
        return
    window = open_viewer_window(url, config, on_close=on_close)
    try:
        while not stopped.wait(0.25) and not window.wait(0):
            pass
    finally:
        window.close()


def _reuse_viewer(args, url, config) -> bool:
    """Show the viewer that already runs. False if it was just closing and is gone now."""
    # A few seconds' grace: an impatient second click lands while the first window is opening.
    if args.window and (focus_window(int(config["port"]), wait=3) or focus_existing_window()):
        log("viewer already running - brought its app window to the front")
        return True
    if args.window:
        if not is_our_server(str(config.get("bind") or "127.0.0.1"), int(config["port"])):
            return False
        log("viewer already running - attaching a linked app window")
        def stop_existing():
            if not is_our_server(str(config.get("bind") or "127.0.0.1"), int(config["port"])):
                return
            request = urllib.request.Request(url + "quit", method="POST")
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()

        host, port = str(config.get("bind") or "127.0.0.1"), int(config["port"])
        gone, finished = threading.Event(), threading.Event()

        def watch_service():
            while not finished.wait(1):
                if not is_our_server(host, port):
                    gone.set()
                    return

        threading.Thread(target=watch_service, daemon=True).start()
        try:
            _show_window(url, config, gone, stop_existing)
        finally:
            finished.set()
    else:
        notify("Viewer already running",
               f"A viewer is already running at {url}. To load current code, stop it\n"
               "and start the shortcut again.")
        if args.open:
            webbrowser.open(url)
    return True


def _start_server(args, url: str, config: dict, host: str, port: int) -> ViewerServer | None:
    """The server on its port, or None once another viewer is shown instead.

    The port can be taken by a viewer that another click is starting, or by one that was
    closed and is finishing its recordings: join the first, wait for the second to end.
    """
    for attempt in range(PORT_ATTEMPTS):
        try:
            return ViewerServer(config, (host, port))
        except OSError as exc:
            if attempt == PORT_ATTEMPTS - 1:
                fatal(f"cannot listen on {host}:{port} ({exc}) - another program may use that port, "
                      f"edit 'port' in {CONFIG_PATH}")
        time.sleep(0.3)
        if is_our_server(host, port) and _reuse_viewer(args, url, config):
            return None
    return None


def start_program(name: str, *arguments: str) -> None:
    """Start one of the installed programs by itself: closing this one does not end it."""
    subprocess.Popen([Path(sys.executable).with_name(name), *arguments],
                     creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0), close_fds=True)


def cmd_stop(args) -> int:
    """Stop the running viewer and wait until its process has ended, so its files can be replaced."""
    import ctypes

    config = load_config(create=True)
    pid = _status(str(config.get("bind") or "127.0.0.1"), int(config["port"])).get("pid")
    if pid is None:
        say("The viewer is not running.")
        return 0
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    process = ctypes.c_void_p(kernel32.OpenProcess(0x00100000, False, pid))         # SYNCHRONIZE
    urllib.request.urlopen(urllib.request.Request(viewer_url(config) + "quit", method="POST"), timeout=30).close()
    ended = kernel32.WaitForSingleObject(process, 60_000) == 0
    kernel32.CloseHandle(process)
    say("Stopped." if ended else "The viewer is still stopping after a minute.")
    return 0 if ended else 1


def cmd_run(args) -> int:
    config = load_config(create=True)
    # An empty bind string is INADDR_ANY - every interface - while viewer_url and
    # the startup log both print loopback, so the unauthenticated video, audio, PTZ
    # and /quit surface would be on the LAN with nothing saying so.
    host = str(config.get("bind") or "127.0.0.1")
    port = int(config.get("port", DEFAULT_CONFIG["port"]))
    url = viewer_url(config)

    if not config.get("cameras"):
        if INSTALLED and args.window:               # the first start
            start_program("tapoview.exe", "setup")
            return 0
        fatal("no cameras yet - run setup first")

    if is_our_server(host, port) and _reuse_viewer(args, url, config):
        return 0

    try:
        encrypt_saved_passwords()  # a file from an older build, or a password typed in by hand
    except (OSError, ValueError) as exc:
        log(f"config: saved passwords could not be encrypted: {exc}")

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", f"rtsp_transport;{config.get('transport', 'tcp')}")
    server = _start_server(args, url, config, host, port)
    if server is None:
        return 0

    log(f"viewer listening on {url} with {len(config['cameras'])} camera(s)")
    threading.Thread(target=warm_capabilities,
                     args=(config["cameras"], server.viewer.stopping), daemon=True).start()
    startup_failed = False
    if args.window:
        say(f"Opening {url} in its own window")
    elif args.open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        say(f"Opening {url}")
    else:
        say(f"Viewer on {url}  (Ctrl+C to stop)")
    try:
        if args.window:
            # A native window must own the main thread, so the service takes another.
            stopped = threading.Event()

            def serve():
                try:
                    server.serve_forever(poll_interval=0.5)
                finally:
                    stopped.set()

            service = threading.Thread(target=serve, name="service")
            service.start()
            try:
                _show_window(url, config, stopped, server.shutdown)
            except Exception as exc:
                startup_failed = True
                log(f"cannot open viewer window: {exc}")
            finally:
                server.shutdown()
                service.join()
        else:
            server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        say("\nStopping ...")
    finally:
        server.stop()
        server.server_close()
    return 1 if startup_failed else 0
