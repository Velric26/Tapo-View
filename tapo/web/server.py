"""The local web server: which address answers with what."""

import json
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from tapo import APP, VERSION
from tapo.config import ICON_PATH
from tapo.console import log
from tapo.viewer import Stopping, UnknownCamera, Viewer
from tapo.web.pages import live_page, recordings_page, review_page
from tapo.web.recordings import RecordingsAPI
from tapo.web.review import Review
from tapo.web.streams import send_pictures, send_recording, send_sound

Reply = tuple[int, str, bytes]          # status, content type, body


def _json(value, status: int = 200) -> Reply:
    return status, "application/json", json.dumps(value).encode()


LOOPBACK = ("127.0.0.1", "localhost", "::1")


class ViewerHandler(BaseHTTPRequestHandler):
    server_version = f"{APP}/{VERSION}"
    protocol_version = "HTTP/1.1"
    MAX_BODY = 256 * 1024           # far above any payload this API takes

    def __init__(self, request, client_address, server: "ViewerServer") -> None:
        self.viewer = server.viewer
        super().__init__(request, client_address, server)

    def log_message(self, format: str, *args: object) -> None:
        return

    # -- answering ---------------------------------------------------------- #

    def _send(self, status: int, content_type: str, body: bytes, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _page(self, html: str) -> None:
        self._send(200, "text/html; charset=utf-8", html.encode())

    def _answer(self, action: Callable[[], dict | Reply]) -> None:
        """Send what the action returns, or say in JSON why it was not done."""
        try:
            result = action()
        except UnknownCamera:
            result = _json({"error": "unknown camera"}, 404)
        except ValueError as error:                 # json.JSONDecodeError is one too
            result = _json({"error": str(error)}, 400)
        except RuntimeError as error:               # stopping, or a store closed under a last request
            result = _json({"error": str(error)}, 503)
        except OSError as error:
            log(f"{self.command} {self.path}: {error!r}")
            result = _json({"error": f"could not {'save' if self.command == 'POST' else 'read'}: {error}"}, 500)
        self._send(*(result if isinstance(result, tuple) else _json(result)))

    def _change(self, action: Callable[[dict], dict | Reply]) -> None:
        self._answer(lambda: action(self._json_body()))

    def _json_body(self) -> dict:
        """The request body, bounded and parsed.

        A declared length is a claim by the client: a negative one made rfile.read
        block the thread until the socket closed, and an enormous one buffered
        whatever was sent, on a server that makes a thread per connection.
        """
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= self.MAX_BODY:
            self.close_connection = True            # the unread body is not the next request
            raise ValueError(f"body length {length} is out of range")
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        return payload

    # -- who may ask -------------------------------------------------------- #

    def _foreign_request(self) -> bool:
        """Whether this request did not come from this page on this machine.

        Every write route is unauthenticated by design, so without this any page the
        user visits could switch a camera's alerts off, move a camera or stop
        collection with a CORS-simple POST - and /quit with a bare <img>. A browser
        on this machine always names a loopback host and says same-origin; anything
        else is refused.
        """
        try:
            host = urlsplit("http://" + (self.headers.get("Host") or ""))
            hostname = (host.hostname or "").lower()
            port = host.port or 80
            if (hostname not in LOOPBACK
                    or host.username is not None or host.password is not None
                    or host.path or host.query or host.fragment):
                return True
            site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if site and site not in ("same-origin", "none"):
                return not self._picture_for_our_page(port)
            origin = self.headers.get("Origin")
            if origin:
                source = urlsplit(origin)
                return (source.scheme != "http"
                        or (source.hostname or "").lower() != hostname
                        or (source.port or 80) != port
                        or source.username is not None or source.password is not None
                        or bool(source.path or source.query or source.fragment))
            return False
        except ValueError:
            return True

    def _picture_for_our_page(self, port: int) -> bool:
        """Whether this is a live picture on our page, opened under this PC's other name.

        The page asks for some pictures as `localhost` instead of `127.0.0.1` (see `src` in
        live.html), which a browser calls another site. It fills in Referer itself, so no
        other page can claim to be ours, and one that hides it is refused.
        """
        page = urlsplit(self.headers.get("Referer") or "")
        return (self.command == "GET" and self._route()[0][0] == "stream" and page.scheme == "http"
                and (page.hostname or "").lower() in LOOPBACK and (page.port or 80) == port)

    def _refused(self) -> bool:
        if self.viewer.stopping.is_set():
            self.send_error(503, "viewer is stopping")
        elif self._foreign_request():
            self.send_error(403, "not this page")
        else:
            return False
        return True

    # -- routes ------------------------------------------------------------- #

    def _route(self) -> tuple[list[str], dict]:
        url = urlsplit(self.path)
        return [unquote(part) for part in url.path.strip("/").split("/")], parse_qs(url.query)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self._refused():
            return
        viewer = self.viewer
        parts, args = self._route()
        match parts:
            case [""] | ["index.html"]:
                with viewer.activity_lock, viewer.config_lock:
                    html = live_page(viewer.config, viewer.alerts, viewer.recognition_state())
                self._page(html)
            case ["recordings"]:
                self._page(recordings_page(viewer.config))
            case ["review"] if viewer.config.get("review_enabled", False):
                self._page(review_page(viewer.config))
            case ["status"]:
                self._send(*_json(viewer.status()))
            case ["stream", camera_id]:
                send_pictures(self, camera_id, (args.get("q") or ["lo"])[0],
                              (args.get("t") or [""])[0], again="again" in args)
            case ["audio", camera_id]:
                send_sound(self, camera_id)
            case ["api", "recognition"]:
                self._send(*_json(viewer.recognition_state()))
            case ["api", "activity"]:
                self._answer(lambda: {"events": viewer.recent_activity()})
            case ["api", "cameras", camera_id, "settings"]:
                self._answer(lambda: viewer.camera_settings(camera_id))
            case ["api", "recordings", "clip", clip_id, "video"]:
                send_recording(self, clip_id, args)
            case ["api", "recordings", *rest]:
                self._answer(lambda: self._recordings(lambda api: api.get(rest, args)))
            case ["api", *rest]:
                self._answer(lambda: self._review(lambda api: api.get(rest, args)))
            case ["favicon.ico"] if ICON_PATH.is_file():
                self._send(200, "image/x-icon", ICON_PATH.read_bytes(), cache="max-age=86400")
            case _:
                self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self._refused():
            return
        viewer = self.viewer
        parts, _ = self._route()
        match parts:
            case ["api", "recognition"]:
                self._change(viewer.configure_recognition)
            case ["api", "view-only"]:
                self._change(viewer.configure_view_only)
            case ["api", "display"]:
                self._change(viewer.configure_display)
            case ["api", "cameras", camera_id, "settings"]:
                self._change(lambda payload: viewer.configure_camera(camera_id, payload))
            case ["api", "recordings", "settings"]:
                self._change(self._configure_recordings)
            case ["api", "recordings", *rest]:
                self._change(lambda payload: self._recordings(lambda api: api.post(rest, payload)))
            case ["api", *rest]:
                self._change(lambda payload: self._review(lambda api: api.post(rest, payload)))
            case ["layout"]:
                self._change(viewer.configure_layout)
            case ["ptz", camera_id]:
                self._change(lambda payload: viewer.move_camera(camera_id, payload))
            case ["rescan"]:
                self._change(lambda _: viewer.find_cameras())
            case ["quit"]:                  # a POST, so no <img> on another site can reach it
                self._send(200, "text/plain", b"stopping")
                log("stop requested from the viewer")
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            case _:
                self.send_error(404)

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self._refused():
            return
        match self._route():
            case ["api", "recordings", "clip", clip_id, "video"], args:
                send_recording(self, clip_id, args, head=True)
            case _:
                self.send_error(404)

    def _recordings(self, action: Callable[[RecordingsAPI], Reply]) -> Reply:
        with self.viewer.recording_lock:
            if self.viewer.stopping.is_set():
                raise Stopping
            return action(self.viewer.recordings_api())

    def _configure_recordings(self, payload: dict) -> Reply:
        # No recording lock here: retired recorders are drained inside this call.
        self.viewer.configure_recordings(payload)
        return self._recordings(lambda api: api.get(["settings"], {}))

    def _review(self, action: Callable[[Review], Reply]) -> Reply:
        if not self.viewer.config.get("review_enabled", False):
            return _json({"error": "Review is disabled"}, 404)
        with self.viewer.review_lock:
            if self.viewer.stopping.is_set():
                raise Stopping
            return action(self.viewer.review_api())


class ViewerServer(ThreadingHTTPServer):
    """A viewer on a port. The port is taken first, so a second instance starts nothing."""
    daemon_threads = True
    # On Windows this flag means sharing the port with a server that is still running,
    # so a second viewer would start beside the first and record the same cameras.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, config: dict, address: tuple[str, int]) -> None:
        super().__init__(address, ViewerHandler)
        self.viewer = Viewer(config)

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        log(f"request error from {client_address[0]}: {exc!r}")

    def stop(self) -> None:
        self.viewer.stop()
        self.shutdown()
