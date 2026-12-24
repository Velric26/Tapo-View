"""One RTSP connection per camera lane: native HD packets and on-demand images."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Protocol

from tapo.console import log
from tapo.constants import IDLE_TEARDOWN, LANES, STALE_AFTER
from tapo.rtsp import public_url, stream_url

if TYPE_CHECKING:
    import numpy as np
    from av import VideoFrame
    from numpy.typing import NDArray

    Image = NDArray[np.integer | np.floating]
    FrameSnapshot = tuple[Image, int, float, int]


class FrameSource(Protocol):
    """Decoded frames consumed by collection and detection."""

    @property
    def label(self) -> str: ...

    @property
    def stopped(self) -> threading.Event: ...

    def latest(self) -> FrameSnapshot | None: ...

    def full_frame(self) -> FrameSnapshot | None: ...


class FrameRegistry[CaptureT: FrameSource](Protocol):
    """Keep acquisition and release tied to the registry's own capture type."""

    def acquire(self, camera_id: str, lane: str) -> CaptureT | None: ...

    def is_current(self, capture: CaptureT) -> bool: ...

    def release(self, capture: CaptureT) -> None: ...


def _next_due(due: float, now: float, fps: float) -> float:
    """When the next picture may be shown, counted from when this one was due.

    Counting from when it came would round every wait up to a whole camera frame: a
    15 fps camera under a 12 fps cap showed 7.5.
    """
    return max(due + 1.0 / fps, now)


class Capture:
    """Share an HD demuxer with recorders, viewers and background consumers.

    The cheap LO lane keeps its OpenCV reader. HD only decodes while an image
    consumer is attached; packet-only subscribers never request decoded frames.
    """

    def __init__(self, camera: dict, lane: str, config: dict):
        self.camera_id = camera["id"]
        self.lane = lane
        self.label = f"{camera['id']}/{lane}"
        self.url = stream_url(camera, lane)
        self.public_url = public_url(camera, lane)
        self.fps = float(config.get(f"{lane}_fps", config.get("fps", 12)) or 12.0)
        self.max_width = int(config.get(f"{lane}_width", 0) or 0)
        self.quality = int(config.get("jpeg_quality", 72))
        self.transport = str(config.get("transport", "tcp"))

        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.frame: bytes | None = None
        self.seq = 0
        self.jpeg_seq = -1
        self.native_jpeg: bytes | None = None
        self.native_jpeg_seq = -1
        self.generation = 0
        self.state = "connecting"
        self.error = ""
        self.resolution = ""
        self.measured_fps = 0.0
        self.last_frame_at = 0.0   # monotonic time of the last published frame; 0 = none yet
        self.image: Image | None = None   # read-only once published
        self.native: Image | None = None  # before the tile cap, for the enlarged view
        self._decoded: VideoFrame | None = None  # HD sample, converted only on demand
        self.frame_time = 0.0      # monotonic time that frame arrived
        self.clients = 0
        self.packet_sinks = set()
        self.timer: threading.Timer | None = None
        self.stopped = threading.Event()
        self.thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------- #

    def start(self) -> None:
        with self.lock:
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name=f"cap-{self.label}", daemon=True)
                self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        with self.condition:
            self.condition.notify_all()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join()
        log(f"stream stopped: {self.label}")

    def _set_state(self, state: str, error: str = "") -> None:
        with self.condition:
            if state != self.state:
                log(f"stream {self.label}: {state}{(' - ' + error) if error else ''}")
            self.state = state
            self.error = error
            self.condition.notify_all()

    # -- reader thread ------------------------------------------------------ #

    def _run(self) -> None:
        cv2 = None
        if self.lane != "hi":
            try:
                import cv2
            except ImportError:
                self._set_state("error", "opencv-python is missing")
                return

        backoff = 1.0
        while not self.stopped.is_set():
            try:
                opened = self._read_native() if self.lane == "hi" else self._read(cv2)
            except Exception as exc:
                # A decode error must not kill this lane silently: the tile would
                # keep the last picture and a green dot, and /status would never
                # tell the page to re-request it.
                opened = False
                # Library exceptions can contain authentication options, not just URLs.
                self._set_state("error", f"stream failure ({type(exc).__name__})")
            if opened:
                backoff = 1.0            # a connection that opened resets the retry delay
            if self.stopped.is_set():
                break
            if self.stopped.wait(backoff):
                break
            backoff = min(backoff * 2, 15.0)

    def _read(self, cv2) -> bool:
        """One RTSP connection, until it fails or ends. True when it opened.

        `last_frame_at` is what makes an opened connection distinguishable from a
        working picture: a lane that connects but never delivers reads as stale
        rather than live.
        """
        capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_N_THREADS, 1,
        ])
        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                self._set_state("error", "cannot open the RTSP stream")
                return False

            with self.lock:
                self.generation += 1
                self.last_frame_at = 0.0     # staleness is measured from this connection
            self._set_state("live")
            frames = 0
            window = time.monotonic()
            next_frame = time.monotonic()
            while not self.stopped.is_set():
                if not capture.grab():  # blocks at the camera's own frame rate
                    break
                now = time.monotonic()
                if now < next_frame:
                    time.sleep(min(0.01, next_frame - now))
                    continue  # drop this frame; keeps latency low
                next_frame = _next_due(next_frame, now, self.fps)
                ok, image = capture.retrieve()
                if not ok or image is None:
                    continue
                native = image          # the camera's own frame, before any tile cap
                if self.max_width and image.shape[1] > self.max_width:
                    width = self.max_width
                    height = max(1, round(image.shape[0] * width / image.shape[1]))
                    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                frames += 1
                with self.condition:
                    # Background consumers need decoded images, not JPEGs.
                    # Published arrays remain read-only; tiles encode on demand.
                    self.image = image
                    self.native = native
                    self.frame_time = now
                    self.frame = None
                    self.native_jpeg = None
                    self.seq += 1
                    self.resolution = f"{image.shape[1]}x{image.shape[0]}"
                    self.last_frame_at = now
                    self.condition.notify_all()
                if now - window >= 1.0:
                    self.measured_fps = frames / (now - window)
                    frames = 0
                    window = now
            if not self.stopped.is_set():
                self._set_state("reconnecting", "stream ended")
            # Only a connection that delivered a picture counts as opened, or a
            # camera that accepts the session and drops it is retried every second
            # instead of backing off - and every attempt reloads every tile.
            return self.last_frame_at > 0
        finally:
            capture.release()

    def _packets(self, packet, stream, wall: float, generation: int) -> None:
        with self.lock:
            sinks = tuple(self.packet_sinks)
        for sink in sinks:
            try:
                sink(packet, stream, wall, generation)
            except Exception as exc:
                log(f"stream {self.label}: packet subscriber failed ({type(exc).__name__})")

    def _read_native(self) -> bool:
        import av

        container = av.open(self.url, options={
            "rtsp_transport": self.transport, "stimeout": "5000000",
        }, timeout=(5.0, 5.0))
        delivered = False
        stream = None
        generation = self.generation
        try:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                self._set_state("error", "RTSP stream has no video")
                return False
            with self.condition:
                self.generation += 1
                generation = self.generation
                self.last_frame_at = 0.0
                self.image = self.native = self.frame = None
                self._decoded = None
                self.native_jpeg = None
                self.resolution = f"{stream.codec_context.width}x{stream.codec_context.height}"
            self._set_state("live")
            decoding = False
            frames = 0
            window = next_frame = time.monotonic()
            for packet in container.demux(stream):
                if self.stopped.is_set():
                    break
                if not packet.size or packet.dts is None or packet.pts is None:
                    continue
                now = time.monotonic()
                delivered = True
                with self.lock:
                    self.last_frame_at = now
                    wanted = self.clients > 0
                self._packets(packet, stream, time.time(), generation)
                if not wanted:
                    decoding = False
                    continue
                if not decoding:
                    if not packet.is_keyframe:
                        continue
                    stream.codec_context.flush_buffers()
                    decoding = True
                # All reference frames must decode. Keep the newest displayed
                # sample in its decoder format until a consumer needs pixels.
                for frame in packet.decode():
                    now = time.monotonic()
                    if now < next_frame:
                        continue
                    next_frame = _next_due(next_frame, now, self.fps)
                    width, height = frame.width, frame.height
                    if self.max_width and width > self.max_width:
                        height = max(1, round(height * self.max_width / width))
                        width = self.max_width
                    with self.condition:
                        self._decoded = frame
                        self.image = self.native = None
                        self.frame_time = now
                        self.frame = None
                        self.native_jpeg = None
                        self.seq += 1
                        self.resolution = f"{width}x{height}"
                        self.condition.notify_all()
                    frames += 1
                    if now - window >= 1.0:
                        self.measured_fps = frames / (now - window)
                        frames = 0
                        window = now
            if not self.stopped.is_set():
                self._set_state("reconnecting", "stream ended")
            return delivered
        finally:
            # Subscribers finalize before this generation's codec context goes away.
            self._packets(None, stream, time.time(), generation)
            container.close()

    # -- viewer interface --------------------------------------------------- #

    def _image_locked(self, *, full: bool = False) -> Image | None:
        """Materialize a sampled image once, with the capture lock held."""
        if self.native is None:
            if self._decoded is None:
                return None
            self.native = self._decoded.to_ndarray(format="bgr24")
            self._decoded = None
        if self.image is None:
            if not self.max_width or self.native.shape[1] <= self.max_width:
                self.image = self.native
            elif not full:
                import cv2
                width = self.max_width
                height = max(1, round(self.native.shape[0] * width / self.native.shape[1]))
                self.image = cv2.resize(self.native, (width, height), interpolation=cv2.INTER_AREA)
        return self.native if full else self.image

    def wait_frame(self, last_seq: int, timeout: float = 2.0, *,
                   full: bool = False) -> tuple[bytes | None, int]:
        """Wait for a sample and share its capped or native JPEG across viewers."""
        with self.condition:
            self.condition.wait_for(
                lambda: self.seq != last_seq or self.stopped.is_set(), timeout)
            if self.seq == last_seq:
                return None, self.seq
            image = self._image_locked(full=full)
            if image is None:
                return None, self.seq
            # When the tile cap does not apply, both views share the same bytes.
            native = full and image is not self.image
            jpeg_seq = self.native_jpeg_seq if native else self.jpeg_seq
            if jpeg_seq != self.seq:
                import cv2
                ok, buffer = cv2.imencode(".jpg", image,
                                         [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
                data = buffer.tobytes() if ok else None
                if native:
                    self.native_jpeg, self.native_jpeg_seq = data, self.seq
                else:
                    self.frame, self.jpeg_seq = data, self.seq
            return (self.native_jpeg if native else self.frame), self.seq

    def latest(self) -> FrameSnapshot | None:
        """Newest decoded frame with its metadata: (image, seq, frame_time, generation).

        None until the first frame arrives. The array is the one the reader
        published and is read-only by contract - a consumer works on a copy if it
        needs to modify anything.
        """
        with self.lock:
            image = self._image_locked()
            if image is None:
                return None
            return image, self.seq, self.frame_time, self.generation

    def full_frame(self) -> FrameSnapshot | None:
        """The newest frame at the camera's own resolution, before the tile cap.

        Decoded pixels are shared with capped consumers, but resizing is deferred
        until a capped consumer actually requests the sample.
        """
        with self.lock:
            image = self._image_locked(full=True)
            if image is None:
                return None
            return image, self.seq, self.frame_time, self.generation

    def snapshot(self) -> dict:
        """What the page and the log see; staleness is derived, never stored.

        An open RTSP connection is not the same thing as a picture. A lane whose
        reader stopped delivering is reported `stale` rather than green, so a
        frozen tile and a healthy one are never confused.
        """
        with self.lock:
            age = round(time.monotonic() - self.last_frame_at, 1) if self.last_frame_at else None
            stale = self.state == "live" and (age is None or age > STALE_AFTER)
            native = (f"{self.native.shape[1]}x{self.native.shape[0]}"
                      if self.native is not None else "")
            if self._decoded is not None:
                native = f"{self._decoded.width}x{self._decoded.height}"
            return {
                "state": "stale" if stale else self.state,
                "error": ("no frame yet" if age is None else f"no frame for {age:.1f}s") if stale else self.error,
                "resolution": self.resolution,
                "native": native,
                "fps": round(self.measured_fps, 1),
                "clients": self.clients,
                "generation": self.generation,
                "frame_age": age,
                "url": self.public_url,
            }

class Registry:
    """Lazily starts streams when a viewer arrives and stops them when it leaves."""

    def __init__(self, config: dict):
        self.config = config
        self.cameras = {camera["id"]: camera for camera in config.get("cameras", [])}
        self._captures: dict[tuple[str, str], Capture] = {}
        self._lock = threading.Lock()

    def acquire(self, camera_id: str, lane: str, *, packet_sink=None) -> Capture | None:
        camera = self.cameras.get(camera_id)
        if camera is None:
            return None
        key = (camera_id, lane)
        with self._lock:
            capture = self._captures.get(key)
            if capture is None:
                capture = self._captures[key] = Capture(camera, lane, self.config)
            elif capture.timer is not None:
                capture.timer.cancel()
                capture.timer = None
            with capture.lock:
                if packet_sink is None:
                    capture.clients += 1
                else:
                    capture.packet_sinks.add(packet_sink)
        capture.start()
        return capture

    def is_current(self, capture: Capture) -> bool:
        """Whether this capture is still the one this camera/lane maps to.

        A rescan drops the old capture and the next viewer builds a new one, so a
        background holder has to be able to tell that the object it is holding is
        no longer what the registry serves.
        """
        with self._lock:
            return self._captures.get((capture.camera_id, capture.lane)) is capture

    def release(self, capture: Capture, *, packet_sink=None) -> None:
        """Detach this exact capture, not whichever one now holds the key.

        A handler can outlive its capture: a rescan drops one and the next viewer
        builds another. Decrementing by key would then retire a capture nobody
        is holding and free a stream a viewer is watching.
        """
        key = (capture.camera_id, capture.lane)
        with self._lock:
            with capture.lock:
                if packet_sink is None:
                    capture.clients = max(0, capture.clients - 1)
                else:
                    capture.packet_sinks.discard(packet_sink)
                held = capture.clients or capture.packet_sinks
            if held or self._captures.get(key) is not capture:
                return
            timer = threading.Timer(IDLE_TEARDOWN, self._drop, args=(capture,))
            timer.daemon = True
            capture.timer = timer
            timer.start()

    def _drop(self, capture: Capture) -> None:
        """Idle teardown, refused when the capture is no longer the idle one."""
        key = (capture.camera_id, capture.lane)
        with self._lock:
            capture.timer = None
            if self._captures.get(key) is not capture:
                return                  # replaced (a rescan) while the timer ran
            if capture.clients or capture.packet_sinks:
                return                  # a viewer attached in the gap; keep streaming
            self._captures.pop(key, None)
        capture.stop()

    def drop(self, camera_id: str) -> None:
        """Stop this camera's streams so they reopen on its new address."""
        for lane in LANES:
            with self._lock:
                capture = self._captures.pop((camera_id, lane), None)
                if capture is not None and capture.timer is not None:
                    capture.timer.cancel()
                    capture.timer = None
            if capture is not None:
                capture.stop()

    def stop_all(self) -> None:
        with self._lock:
            captures = list(self._captures.values())
            self._captures.clear()
        for capture in captures:
            capture.stop()

    def status(self) -> list[dict]:
        out = []
        for camera in self.config.get("cameras", []):
            lanes = {}
            for lane in LANES:
                with self._lock:
                    capture = self._captures.get((camera["id"], lane))
                lanes[lane] = capture.snapshot() if capture else {
                    "state": "idle", "error": "", "resolution": "", "native": "", "fps": 0.0,
                    "clients": 0, "generation": 0, "frame_age": None,
                    "url": public_url(camera, lane),
                }
            out.append({"id": camera["id"], "host": camera.get("host", camera["id"]),
                        "name": camera.get("name") or camera.get("host", camera["id"]),
                        "model": camera.get("model", ""),
                        "beep": bool(camera.get("beep", True)), "lanes": lanes})
        return out
