"""The connection to a camera: pictures, login, sound and motors."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from tapo import config as app_config
from tapo.web.server import ViewerServer
from tests.common import check, free_port, get, patch_globals

if TYPE_CHECKING:


    pass

def check_capture_delivery(scratch: Path) -> None:
    """Deferred HD delivery must retain native pixels, frame identity and packet passthrough."""
    print("\nShared live frame delivery")
    import itertools
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    import av
    import cv2
    import numpy as np

    from tapo.capture import Capture, _next_due

    def shown(arrivals, fps):
        due, count = 0.0, 0
        for now in arrivals:
            if now >= due:
                due, count = _next_due(due, now, fps), count + 1
        return count / arrivals[-1]

    check("a frame rate cap is reached, not rounded down to every other frame",
          abs(shown([n / 15 for n in range(1500)], 12) - 12) < 0.2
          and abs(shown([n / 25 for n in range(2500)], 12) - 12) < 0.2)
    check("a camera at the cap loses almost nothing to uneven arrival",
          shown([n / 12 + 0.02 * (n % 3) for n in range(1200)], 12) > 11.5)
    check("a stall is not followed by a rush of late frames",
          _next_due(1.0, 60.0, 12) == 60.0)

    source = scratch / "live-delivery.mp4"
    with av.open(str(source), "w") as media:
        stream = media.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        stream.options = {"bf": "0", "g": "1"}
        for number in range(6):
            image = np.zeros((96, 160, 3), dtype=np.uint8)
            image[:, :, 1] = number * 30
            image[20:70, number * 10:number * 10 + 40, 2] = 220
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                media.mux(packet)
        for packet in stream.encode():
            media.mux(packet)
    with av.open(str(source)) as media:
        expected_native = list(media.decode(video=0))[-1].to_ndarray(format="bgr24")
    expected_capped = cv2.resize(expected_native, (80, 48), interpolation=cv2.INTER_AREA)
    camera = {"id": "live-delivery", "host": "192.0.2.1"}
    capture = Capture(camera, "hi", {"hi_width": 80, "jpeg_quality": 68})
    capture.url = str(source)
    capture.clients = 1
    with patch("tapo.capture.time.monotonic", side_effect=itertools.count(1, 1)):
        capture._read_native()
    native, capped = capture.full_frame(), capture.latest()
    assert native is not None and capped is not None
    check("native and capped frames retain identical sequence, time and generation after decoder close",
          native[1:] == capped[1:] and np.array_equal(native[0], expected_native)
          and np.array_equal(capped[0], expected_capped))
    expected = {}
    for full, image in ((False, expected_capped), (True, expected_native)):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 68])
        assert ok
        expected[full] = encoded.tobytes()
    with ThreadPoolExecutor(max_workers=4) as workers:
        deliveries = list(workers.map(
            lambda full: (full, capture.wait_frame(-1, timeout=0, full=full)), [True, False] * 4))
    check("mixed concurrent native and capped viewers receive matching pixels and frame identity",
          all(data == expected[full] and sequence == native[1]
              for full, (data, sequence) in deliveries))
    check("a timed-out viewer cannot replay an unchanged cached image as a new frame",
          capture.wait_frame(native[1], timeout=0, full=True) == (None, native[1]))
    with patch("tapo.capture.time.monotonic", side_effect=itertools.count(1, 1)):
        capture._read_native()
    reconnected = capture.full_frame()
    assert reconnected is not None
    check("reconnect publishes fresh generation and sequence rather than retiring cached JPEGs as current",
          reconnected[1] > native[1] and reconnected[3] == native[3] + 1
          and capture.wait_frame(native[1], timeout=0, full=True) == (expected[True], reconnected[1]))
    uncapped = Capture(camera, "hi", {"jpeg_quality": 68})
    uncapped.url, uncapped.clients = str(source), 1
    with patch("tapo.capture.time.monotonic", side_effect=itertools.count(1, 1)):
        uncapped._read_native()
    full_data, sequence = uncapped.wait_frame(-1, timeout=0, full=True)
    check("an uncapped tile and its native view deliver the same full-resolution media",
          full_data == expected[True]
          and uncapped.wait_frame(-1, timeout=0) == (full_data, sequence))
    packet_only = Capture(camera, "hi", {})
    packet_only.url = str(source)
    delivered = []
    packet_only.packet_sinks.add(
        lambda packet, _stream, _wall, _generation: delivered.append(bytes(packet)) if packet else None)
    packet_only._read_native()
    with av.open(str(source)) as media:
        original = [bytes(packet) for packet in media.demux(video=0)
                    if packet.size and packet.pts is not None and packet.dts is not None]
    check("packet-only recording keeps exact encoded media without producing decoded viewer frames",
          delivered == original and packet_only.latest() is None and packet_only.full_frame() is None)
    low = Capture(camera, "lo", {"lo_width": 80})
    low.url = str(source)
    with patch("tapo.capture.time.monotonic", side_effect=itertools.count(1, 1)):
        low._read(cv2)
    low_native, low_capped = low.full_frame(), low.latest()
    check("resource-limited SD decoding preserves native and capped pixel/frame contracts",
          low_native is not None and low_capped is not None
          and low_native[1:] == low_capped[1:]
          and np.array_equal(low_native[0], expected_native)
          and np.array_equal(low_capped[0], expected_capped))


def check_camera_login() -> None:
    """Cameras word their login challenge in different ways."""
    print("\nCamera login")
    from tapo.rtsp import authorization_header, parse_challenge
    challenge = parse_challenge("Digest realm=IPC, qop=auth, nonce=abc123")
    check("an unquoted digest challenge is parsed, not dropped",
          challenge["realm"] == "IPC" and challenge["nonce"] == "abc123",
          str(challenge))
    check("and a quoted one still is",
          parse_challenge('Digest realm="CCTV", nonce="d4e5"')["realm"] == "CCTV",
          str(parse_challenge('Digest realm="CCTV", nonce="d4e5"')))
    check("so the qop form is used when the camera asks for one",
          "qop=auth" in authorization_header("DESCRIBE", "rtsp://h/s", "u", "p", challenge),
          authorization_header("DESCRIBE", "rtsp://h/s", "u", "p", challenge))


def check_audio_redaction() -> None:
    """A failed RTSP open must not carry the camera password into the log or /status.

    PyAV appends the input URL to its errors, and the URL this tool builds carries the
    camera account password. The audio source stores that string and serves it in
    /status, so the redaction is a security boundary rather than a nicety.
    """
    print("\nAudio error redaction")
    from types import ModuleType, SimpleNamespace

    from tapo.audio import AudioSource
    from tapo.rtsp import redact

    secret = "rtsp://user:hunter2@10.0.0.9:554/stream1"
    check("redact removes the credentials from a URL in a message",
          "hunter2" not in redact(f"open failed on '{secret}'") and "10.0.0.9" in redact(f"'{secret}'"),
          redact(f"open failed on '{secret}'"))
    check("and leaves a message without a URL alone", redact("no url here") == "no url here")

    class FailingAV(ModuleType):
        def open(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError(f"open failed: '{secret}'")

    fake = FailingAV("av")
    original = sys.modules.get("av")
    sys.modules["av"] = fake
    try:
        source = AudioSource({"id": "camA", "host": "10.0.0.9", "user": "user",
                              "password": "hunter2"}, {"fps": 12})
        source.start()
        deadline = time.time() + 5
        while time.time() < deadline and not source.error:
            time.sleep(0.05)
        source.stop()
        check("a failed audio open keeps the address and drops the password",
              "hunter2" not in source.error and "10.0.0.9" in source.error, source.error)
        check("and /status would serve that same redacted text",
              "hunter2" not in str(source.snapshot()), str(source.snapshot()))

        class EmptyAudio:
            streams = SimpleNamespace(audio=())

            def __init__(self, owner: AudioSource, fail: bool) -> None:
                self.owner, self.fail = owner, fail
                self.closes = 0

            def close(self) -> None:
                self.closes += 1
                self.owner.stopped.set()
                if self.fail:
                    raise OSError(f"close failed: '{secret}'")

        class NoTrackAV(ModuleType):
            def __init__(self, container: EmptyAudio) -> None:
                super().__init__("av")
                self.container = container

            def open(self, *_args: object, **_kwargs: object) -> EmptyAudio:
                return self.container

        for fail in (False, True):
            source = AudioSource({"id": "camA", "host": "10.0.0.9", "user": "user",
                                  "password": "hunter2"}, {})
            container = EmptyAudio(source, fail)
            sys.modules["av"] = NoTrackAV(container)
            source._run()
            check("a missing audio track closes once" + (" even when close fails" if fail else ""),
                  container.closes == 1, str(container.closes))
            if fail:
                check("audio-close failure stays visible without credentials",
                      "hunter2" not in source.error and "10.0.0.9" in source.error,
                      source.error)
            else:
                check("a missing audio track reports its real cause", source.error == "no audio track")
    finally:
        if original is None:
            sys.modules.pop("av", None)
        else:
            sys.modules["av"] = original


def check_ptz_route(scratch: Path) -> None:
    """Pan/tilt commands and capability discovery after a page opens.

    No camera is moved: missing media profiles make movement fail locally.
    """
    print("\nPan and tilt")
    from tapo.onvif import _ONVIF_CACHE
    restore = patch_globals(CONFIG_PATH=scratch / "ptz-cameras.json", LOG_PATH=scratch / "ptz.log",
                            EVENTS_DB=scratch / "ptz-events.db")
    server = None
    try:
        config = {"cameras": [
            {"id": "camA", "name": "Fixture", "host": "127.0.0.1", "model": "Tapo"},
            {"id": "camB", "name": "Fixed", "host": "127.0.0.1", "model": "Tapo"}],
                  "camera_events": False, "bind": "127.0.0.1", "collect": False}
        _ONVIF_CACHE["camA"] = {"profile": ""}            # capability probe has not finished
        _ONVIF_CACHE["camB"] = {"profile": "", "ptz": False}
        port = free_port()
        server = ViewerServer(config, ("127.0.0.1", port))
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        get(base + "/")                                # page opens before discovery
        _, status_body = get(base + "/status")
        before = {camera["id"]: camera.get("ptz") for camera in json.loads(status_body)["cameras"]}
        _ONVIF_CACHE["camA"]["ptz"] = True                # background discovery completes
        _, status_body = get(base + "/status")
        after = {camera["id"]: camera.get("ptz") for camera in json.loads(status_body)["cameras"]}
        check("an open page learns PTZ support when discovery finishes",
              before == {"camA": False, "camB": False} and after == {"camA": True, "camB": False},
              str((before, after)))

        def post(path, payload, raw=None):
            body = raw if raw is not None else json.dumps(payload).encode()
            request = urllib.request.Request(base + path, method="POST", data=body,
                                             headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=8) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                blob = error.read() or b"{}"
                try:
                    return error.code, json.loads(blob)     # send_error answers HTML, not JSON
                except json.JSONDecodeError:
                    return error.code, {}

        status, result = post("/ptz/camA", {"x": 0.5, "y": -0.5})
        check("a move is accepted for a known camera", status == 200, str(status))
        check("and the answer says whether the camera took it", result["ok"] is False, str(result))
        status, result = post("/ptz/camA", {"x": 5, "y": -5})
        check("a velocity outside the range is clamped",
              status == 200 and result["x"] == 1.0 and result["y"] == -1.0, str(result))
        status, result = post("/ptz/camA", {"x": 0, "y": 0})
        check("zero is a stop", status == 200 and result["x"] == 0.0 and result["y"] == 0.0, str(result))
        status, _ = post("/ptz/nope", {"x": 1, "y": 0})
        check("an unknown camera is 404", status == 404, str(status))
        status, _ = post("/ptz/camA", None, raw=b"not json")
        check("a body that is not JSON is refused", status == 400, str(status))

    finally:
        if server is not None:
            server.stop()
        _ONVIF_CACHE.pop("camA", None)
        _ONVIF_CACHE.pop("camB", None)
        restore()


def check_ptz_safety(scratch: Path) -> None:
    """Exercise command ordering, failed acknowledgements and service teardown."""
    print("\nPTZ safety and discovery")
    from unittest.mock import patch

    import tapo.onvif as onvif
    import tapo.ptz as ptz
    camera = {"id": "safety-fixture", "host": "192.0.2.1"}
    timers, commands = [], []
    motor = {"moving": False, "fail_stop": False}
    entered, resume = threading.Event(), threading.Event()
    block_move = [False]

    class Deadline:
        def __init__(self, interval, callback, args=()):
            self.callback, self.args = callback, args
            self.cancelled = False
            self.daemon = True
            timers.append(self)
        def start(self):
            pass
        def cancel(self):
            self.cancelled = True
        def fire(self):
            self.callback(*self.args)

    def soap(_camera, service, action, body):
        name = action.rsplit("/", 1)[-1]
        if name == "ContinuousMove" and block_move[0]:
            entered.set()
            if not resume.wait(3):
                raise RuntimeError("fixture move deadline")
        commands.append(name)
        if name == "ContinuousMove":
            motor["moving"] = True
        elif motor["fail_stop"]:
            motor["fail_stop"] = False
            return ""
        else:
            motor["moving"] = False
        return "HTTP/1.1 200\r\n<OK/>"

    restore = patch_globals(LOG_PATH=scratch / "safety.log")
    try:
        onvif._ONVIF_CACHE[camera["id"]] = {"profile": "profile"}
        with patch.object(ptz.threading, "Timer", Deadline), patch.object(ptz, "onvif_call", soap):
            ptz.ptz_start([camera])
            ptz.ptz_move(camera, 0.6, 0)
            motor["fail_stop"] = True
            refused = ptz.ptz_stop(camera)
            for timer in list(timers):
                if not timer.cancelled:
                    timer.fire()
            check("a refused Stop still reaches the camera through the safety deadline",
                  not refused and not motor["moving"] and commands[-2:] == ["Stop", "Stop"])

            ptz.ptz_move(camera, 0.6, 0)
            obsolete = timers[-1]
            ptz.ptz_move(camera, 0.6, 0)
            before = list(commands)
            obsolete.fire()                         # an already-running canceled callback
            check("an obsolete deadline cannot stop a newer movement",
                  motor["moving"] and commands == before)
            timers[-1].fire()
            check("the current deadline still stops that movement", not motor["moving"])

            block_move[0] = True
            issuing_stop = threading.Event()
            moving = threading.Thread(target=ptz.ptz_move, args=(camera, 0.6, 0), daemon=True)
            moving.start()
            reached = entered.wait(3)
            def stop():
                issuing_stop.set()
                ptz.ptz_stop(camera)
            stopping = threading.Thread(target=stop, daemon=True)
            stopping.start()
            issuing_stop.wait(3)
            resume.set()
            moving.join(3)
            stopping.join(3)
            block_move[0] = False
            check("a release cannot overtake an in-flight Move",
                  reached and not moving.is_alive() and not stopping.is_alive()
                  and commands[-2:] == ["ContinuousMove", "Stop"] and not motor["moving"])

            from tapo import listen
            with patch.object(listen, "LISTEN_DIR", scratch / "safety-listen"):
                server = ViewerServer(
                    {"cameras": [camera], "camera_events": False}, ("127.0.0.1", 0))
                service = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
                service.start()
                try:
                    ptz.ptz_move(camera, 0.6, 0)
                    server.stop()
                    service.join(3)
                    late = ptz.ptz_move(camera, 0.6, 0)
                    check("service shutdown stops motors and rejects late moves",
                          not motor["moving"] and commands[-1] == "Stop"
                          and late is False and not service.is_alive())
                finally:
                    motor["fail_stop"] = False
                    ptz.ptz_stop(camera)
                    server.stop()
                    server.server_close()
            motor["fail_stop"], order = False, []
            answering = threading.Event()
            waiting = threading.Event()

            def unreachable(_camera, _service, action, _body):
                if action.endswith("Stop") and not answering.is_set():
                    order.append("stop sent")
                    return ""
                return "HTTP/1.1 200\r\n<OK/>"

            def finish_recordings():
                order.append("recordings finished")
                waiting.set()

            with patch.object(listen, "LISTEN_DIR", scratch / "safety-listen"), \
                    patch.object(ptz, "onvif_call", unreachable):
                server = ViewerServer(
                    {"cameras": [camera], "camera_events": False}, ("127.0.0.1", 0))
                service = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
                service.start()
                ptz.ptz_move(camera, 0.6, 0)
                with patch.object(server.viewer, "_stop_recording_producers", side_effect=finish_recordings):
                    closing = threading.Thread(target=server.stop, daemon=True)
                    closing.start()
                    finished = waiting.wait(3)
                    closing.join(0.3)
                    held = closing.is_alive()
                    answering.set()
                    timers[-1].fire()                   # the camera is back; the retry reaches it
                    closing.join(3)
                    server.server_close()
            check("a camera that cannot confirm Stop delays the exit, not the saving of recordings",
                  finished and order == ["stop sent", "recordings finished"]
                  and held and not closing.is_alive(), f"{order}, held {held}")
        good = ("HTTP/1.1 200\r\n"
                "<s:Envelope xmlns:s='http://www.w3.org/2003/05/soap-envelope'><s:Body>"
                "<GetCapabilitiesResponse xmlns='http://www.onvif.org/ver10/device/wsdl'>"
                "<Capabilities><Device><XAddr>http://192.0.2.1/device</XAddr></Device>"
                "<PTZ><XAddr>http://192.0.2.1/ptz</XAddr></PTZ></Capabilities>"
                "</GetCapabilitiesResponse></s:Body></s:Envelope>")
        onvif._ONVIF_CACHE.pop(camera["id"], None)
        with patch.object(onvif, "_onvif_raw", side_effect=["", good, good]):
            first = ptz.ptz_available(camera)
            recovered = ptz.ptz_available(camera)
        check("a failed capability probe does not permanently hide PTZ",
              first is False and recovered is True)
        changed = {**camera, "password": "new-account"}
        check("an account change discards old capability and media metadata",
              ptz.ptz_supported(changed) is False and "profile" not in onvif.onvif_cache(changed))
        def identity(host, port, path, action, body, probe, timeout, **kwargs):
            if probe["user"] == "wrong":
                return "HTTP/1.1 401\r\nDenied"
            if action.endswith("GetCapabilities"):
                return good
            return "HTTP/1.1 200\r\n<Model>Fixture</Model><SerialNumber>fixture-serial</SerialNumber>"
        with patch.object(onvif, "_onvif_raw", identity):
            found = onvif.identify({"cameras": [{**camera, "user": "wrong"},
                                               {**camera, "user": "right"}]}, camera["host"], {})
        check("discovery tries the valid account after an earlier denied account",
              found.get("serial") == "fixture-serial")
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        class ClosedSoap(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"
            def log_message(self, format: str, *args: object) -> None:
                pass
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"OK")
        endpoint = ThreadingHTTPServer(("127.0.0.1", 0), ClosedSoap)
        serving = threading.Thread(target=endpoint.serve_forever, args=(0.01,), daemon=True)
        serving.start()
        try:
            reply = onvif._onvif_raw("127.0.0.1", endpoint.server_address[1], "/fixture",
                                     "fixture", "<Fixture/>",
                                     {"user": "fixture", "password": "fixture"}, 2)
            check("a complete SOAP response survives camera Connection-close semantics",
                  reply == "HTTP/1.1 200\r\nOK")
        finally:
            endpoint.shutdown()
            endpoint.server_close()
            serving.join(2)
    finally:
        onvif._ONVIF_CACHE.pop(camera["id"], None)
        onvif._ONVIF_CACHE.pop("probe-" + camera["host"], None)
        ptz._MOTIONS.pop(camera["id"], None)
        restore()


def check_live() -> None:
    print("\nLive camera (--live)")
    config = app_config.load_config()
    if not config.get("cameras"):
        check("a camera is configured", False, "no cameras in the real config")
        return
    camera = config["cameras"][0]
    config = dict(config, cameras=[camera], camera_events=False, bind="127.0.0.1",
                  monitoring=False, collect=False, recording=False, detect=False,
                  review_enabled=False)
    port = free_port()
    server = ViewerServer(config, ("127.0.0.1", port))
    threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        # A lane opens when a viewer asks for it, so attach first and then look at
        # the status: polling alone would never make it live.
        connection = socket.create_connection(("127.0.0.1", port), timeout=10)
        connection.sendall(
            f"GET /stream/{camera['id']}?q=lo HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode())
        connection.settimeout(3.0)
        received = b""
        deadline = time.monotonic() + 25
        while b"image/jpeg" not in received and time.monotonic() < deadline:
            try:
                chunk = connection.recv(65536)
            except TimeoutError:
                continue
            if not chunk:
                break
            received += chunk
        check("a real lane delivers a frame", b"image/jpeg" in received, f"{len(received)} bytes")
        lane = json.loads(get(base + "/status")[1])["cameras"][0]["lanes"]["lo"]
        check("the lane reports a resolution while streaming",
              lane["state"] == "live" and bool(lane["resolution"]),
              f"state={lane['state']} resolution={lane['resolution']}")
        connection.close()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            lane = json.loads(get(base + "/status")[1])["cameras"][0]["lanes"]["lo"]
            if lane["state"] == "idle":
                break
            time.sleep(1.0)
        check("the lane idles out after the viewer leaves", lane["state"] == "idle", f"state={lane['state']}")
    finally:
        server.shutdown()
        server.server_close()
