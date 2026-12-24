"""The camera's microphone, decoded to the 8 kHz PCM a browser wants."""

import threading

from tapo.console import log
from tapo.constants import IDLE_TEARDOWN
from tapo.rtsp import redact, stream_url


class AudioSource:
    """One RTSP audio track -> raw PCM, shared by every listener of that camera.

    G.711 A-law at 8 kHz, exactly what a browser AudioContext wants, so no
    resampling happens on the way out.
    """

    def __init__(self, camera: dict, config: dict):
        self.camera_id = camera["id"]
        self.label = f"{camera['id']}/audio"
        self.url = stream_url(camera, "hi")
        self.buffer = bytearray()
        self.produced = 0            # bytes this source has ever produced, buffer or not
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.clients = 0
        self.state = "idle"
        self.error = ""
        self.stopped = threading.Event()
        self.timer: threading.Timer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        with self.lock:
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, name=f"audio-{self.camera_id}", daemon=True)
                self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        with self.condition:
            self.condition.notify_all()
        log(f"audio stopped: {self.label}")

    def copy_read(self, cursor: list[int], timeout: float = 0.25) -> bytes:
        """Advance this consumer's byte cursor without draining shared PCM.

        Each browser stream and alert listen retains its own ``[0]`` cursor for
        its lifetime. The buffer holds about a second; consumers farther behind
        skip expired samples rather than delaying everyone else's live audio.
        """
        with self.condition:
            if cursor[0] >= self.produced:
                self.condition.wait(timeout)
            earliest = self.produced - len(self.buffer)
            data = bytes(self.buffer[max(0, cursor[0] - earliest):])
            cursor[0] = self.produced
            return data

    def _run(self) -> None:
        try:
            import av
        except ImportError:
            self.state, self.error = "error", "PyAV is missing"
            log(f"audio {self.label}: {self.error}")
            return
        backoff = 1.0
        while not self.stopped.is_set():
            try:
                container = av.open(self.url, options={"rtsp_transport": "tcp", "stimeout": "5000000"},
                                    timeout=8)
            except Exception as exc:
                self.state, self.error = "error", redact(str(exc))[:120]
                log(f"audio {self.label}: cannot open ({self.error})")
                if self.stopped.wait(backoff):
                    break
                backoff = min(backoff * 2, 15.0)
                continue
            try:
                stream = next(iter(container.streams.audio), None)
                if stream is None:
                    self.state, self.error = "error", "no audio track"
                    empty, container = container, None
                    empty.close()
                    if self.stopped.wait(10):
                        break
                    continue
                backoff = 1.0
                self.state, self.error = "live", ""
                log(f"audio {self.label}: live")
                resampler = av.AudioResampler(format="s16", layout="mono", rate=8000)
                for packet in container.demux(stream):
                    if self.stopped.is_set():
                        break
                    for frame in packet.decode():
                        for chunk in resampler.resample(frame):
                            if chunk is None:
                                continue
                            with self.condition:
                                fresh = bytes(chunk.planes[0])
                                self.buffer.extend(fresh)
                                self.produced += len(fresh)
                                if len(self.buffer) > 8000 * 2:      # never lag more than a second
                                    del self.buffer[:-8000 * 2]
                                self.condition.notify_all()
            except Exception as exc:
                self.state, self.error = "reconnecting", redact(str(exc))[:120]
                log(f"audio {self.label}: {self.error}")
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception as exc:
                        self.state, self.error = "reconnecting", redact(str(exc))[:120]
                        log(f"audio {self.label}: close failed ({self.error})")
            if self.stopped.wait(backoff):
                break
            backoff = min(backoff * 2, 15.0)

    def snapshot(self) -> dict:
        return {"state": self.state, "error": self.error, "clients": self.clients}

class AudioRegistry:
    """Same lazy lifecycle as the video streams: start on demand, idle out."""

    def __init__(self, config: dict):
        self.config = config
        self.cameras = {camera["id"]: camera for camera in config.get("cameras", [])}
        self._sources: dict[str, AudioSource] = {}
        self._lock = threading.Lock()

    def acquire(self, camera_id: str) -> AudioSource | None:
        camera = self.cameras.get(camera_id)
        if camera is None:
            return None
        with self._lock:
            source = self._sources.get(camera_id)
            if source is None or source.stopped.is_set():
                if source is not None and source.timer is not None:
                    source.timer.cancel()
                    source.timer = None
                source = self._sources[camera_id] = AudioSource(camera, self.config)
            elif source.timer is not None:
                source.timer.cancel()
                source.timer = None
            source.clients += 1
        source.start()
        return source

    def is_current(self, source: AudioSource) -> bool:
        """Whether this exact live source still owns its camera's audio."""
        with self._lock:
            return (self._sources.get(source.camera_id) is source
                    and not source.stopped.is_set())

    def release(self, source: AudioSource) -> None:
        """Detach this exact source, not whichever one now holds the camera id."""
        with self._lock:
            source.clients = max(0, source.clients - 1)
            if source.clients or self._sources.get(source.camera_id) is not source:
                return
            timer = threading.Timer(IDLE_TEARDOWN, self._drop, args=(source,))
            timer.daemon = True
            source.timer = timer
            timer.start()

    def _drop(self, source: AudioSource) -> None:
        with self._lock:
            source.timer = None
            if self._sources.get(source.camera_id) is not source:
                return
            if source.clients:
                return
            self._sources.pop(source.camera_id, None)
        source.stop()

    def drop(self, camera_id: str) -> None:
        with self._lock:
            source = self._sources.pop(camera_id, None)
            if source is not None and source.timer is not None:
                source.timer.cancel()
                source.timer = None
        if source is not None:
            source.stop()

    def stop_all(self) -> None:
        with self._lock:
            sources = list(self._sources.values())
            self._sources.clear()
            for source in sources:
                if source.timer is not None:
                    source.timer.cancel()
                    source.timer = None
        for source in sources:
            source.stop()

    def status(self) -> dict:
        with self._lock:
            return {camera_id: source.snapshot() for camera_id, source in self._sources.items()}
