"""Play the latest alerting camera's microphone through this PC.

Windows' asynchronous PlaySound has one process-wide output and requires WAV
files. One explicit owner schedules non-overlapping PCM chunks at their actual
sample duration. A different camera cancels the old listen; the same camera
extends it. Beeps temporarily replace output and reserve their own duration.
Microphone chunks are removed after playback, on cancellation and at shutdown;
startup also removes abandoned chunks, without touching reusable beep files.
"""

import array
import io
import os
import re
import sys
import threading
import time
import uuid
import wave

from tapo import APP_DIR
from tapo.console import log

CHUNK_SECONDS = 0.5
RATE = 8000
WIDTH = 2
CHANNELS = 1
BYTES_PER_SECOND = RATE * WIDTH * CHANNELS
LISTEN_DIR = APP_DIR / "beeps"
KEEP_SECONDS = 90.0
MAX_CHUNK_FILES = 4                 # stop writing if the OS refuses cleanup
POLL_SECONDS = 0.05                 # cancellation/mute checks during playback

DEFAULT_SECONDS = 15.0
DEFAULT_VOLUME = 1.0
MIN_SECONDS = 0.5
MAX_SECONDS = 300.0

# All instances, including instances with injected outputs, protect active files
# from startup/age pruning by other listeners in this process.
_CHUNKS_LOCK = threading.Lock()
_ACTIVE_CHUNKS: set[str] = set()
_CHUNK_NAME = re.compile(r"listen-.+-[0-9]{5,}\.wav")


def _number(value, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def wav_bytes(pcm: bytes, volume: object = 1.0) -> bytes:
    """Wrap 16-bit mono PCM in a WAV header, with sample-scaled volume."""
    volume = max(0.0, min(1.0, _number(volume, DEFAULT_VOLUME)))
    samples = array.array("h")
    samples.frombytes(pcm[:len(pcm) - (len(pcm) % WIDTH)])
    swapped = sys.byteorder == "big"
    if swapped:
        samples.byteswap()
    if volume != 1.0:
        for index, value in enumerate(samples):
            scaled = int(value * volume)
            samples[index] = 32767 if scaled > 32767 else -32768 if scaled < -32768 else scaled
    if swapped:
        samples.byteswap()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(WIDTH)
        handle.setframerate(RATE)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


def play_file(path: str) -> bool:
    """Native output backend; callers must hold their SoundOutput ownership."""
    if sys.platform != "win32":
        return False
    try:
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC
                           | winsound.SND_NODEFAULT)
        return True
    except Exception as exc:
        log(f"listening through the sound output failed: {exc}")
        return False


def stop_file() -> None:
    """Stop actual asynchronous output, not only the thread feeding it."""
    if sys.platform != "win32":
        return
    try:
        import winsound
        winsound.PlaySound(None, 0)
    except Exception as exc:
        log(f"stopping the sound output failed: {exc}")


class SoundOutput:
    """Serialize ownership and beep replacement of process-global PlaySound.

    Tests may supply a private instance with a monotonic fake clock, and inject
    play/stop callbacks into AlertListener; production uses the shared instance.
    All callbacks run under this lock and must not re-enter the listener.
    """

    def __init__(self, clock=None):
        self.clock = clock or time.monotonic
        self.lock = threading.Lock()
        self.owner = None
        self.playing = None
        self.beep_until = 0.0

    def _halt(self) -> None:
        playing, self.playing = self.playing, None
        if playing is not None:
            try:
                playing["stop_play"]()
            except Exception as exc:
                log(f"stopping the listen output failed: {exc}")

    def claim(self, run: dict) -> None:
        with self.lock:
            if self.owner is not run:
                if self.owner is not None:
                    self.owner["stop"].set()
                self._halt()
                self.owner = run

    def ready_in(self, run: dict) -> float:
        with self.lock:
            return max(0.0, self.beep_until - self.clock())

    def start(self, run: dict, path: str, allowed) -> bool | None:
        with self.lock:
            if self.owner is not run or not allowed():
                return None
            if self.clock() < self.beep_until:
                return None
            played = run["play"](path)
            if played is not False:
                self.playing = run
            return played is not False

    def finish(self, run: dict) -> None:
        with self.lock:
            if self.playing is run:
                self._halt()

    def release(self, run: dict) -> None:
        with self.lock:
            if self.owner is run:
                self._halt()
                self.owner = None

    def beep(self, path: str, duration: float) -> bool:
        with self.lock:
            self._halt()
            result = play_file(path)
            self.beep_until = self.clock() + max(0.0, duration) if result else 0.0
            return result

    def cancel_beep(self) -> None:
        """Cancel a still-reserved asynchronous notification tone."""
        with self.lock:
            if self.beep_until > self.clock():
                stop_file()
            self.beep_until = 0.0


_SOUND_OUTPUT = SoundOutput()


def play_beep_file(path: str, duration: float) -> bool:
    """Replace current PCM with a beep, reserving its duration before more PCM."""
    return _SOUND_OUTPUT.beep(path, duration)


def _prune(directory: str, *, abandoned: bool = False) -> None:
    """Remove inactive chunk-format names, never beeps, unrelated WAVs or live PCM."""
    cutoff = time.time() - KEEP_SECONDS
    with _CHUNKS_LOCK:
        try:
            names = os.listdir(directory)
        except OSError:
            return
        for name in names:
            if _CHUNK_NAME.fullmatch(name) is None:
                continue
            path = os.path.abspath(os.path.join(directory, name))
            if path in _ACTIVE_CHUNKS:
                continue
            try:
                if abandoned or os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except OSError as exc:
                log(f"could not remove abandoned listen chunk {name}: {exc}")


class AlertListener:
    """One output owner: a same-camera alert extends, a new camera replaces.

    Injection boundary: play(path), stop_play(), monotonic clock(), and
    wait(stop_event, seconds) replace speakers and real-time waits in checks.
    Output pacing and cancellation use those same boundaries in production.
    """

    def __init__(self, config: dict, audio, play=None, clock=None, *,
                 stop_play=None, wait=None, output=None, enabled: bool = True):
        self.config = config
        self.audio = audio
        self.play = play or play_file
        # An injected player must never stop the real speaker during checks.
        self.stop_play = stop_play or (stop_file if play is None else lambda: None)
        self.clock = clock or time.monotonic
        self.wait = wait or (lambda event, seconds: event.wait(seconds))
        self.output = output or _SOUND_OUTPUT
        self.lock = threading.RLock()
        self.lifecycle_lock = threading.Lock()
        self._enabled = enabled
        self.runs: dict[str, dict] = {}
        self.history: list[dict] = []
        self.counts: dict[str, int] = {}
        self._workers: set[threading.Thread] = set()
        self._files: set[str] = set()
        self._busy_files: set[str] = set()
        self._stopped = False
        self.directory = os.path.abspath(str(LISTEN_DIR))
        _prune(self.directory, abandoned=True)

    def settings(self, camera: dict) -> dict:
        """Read shared values and camera overrides on each alert."""
        given = self.config
        enabled = bool(given.get("alert_listen", True))
        seconds = _number(given.get("alert_listen_seconds"), DEFAULT_SECONDS)
        volume = _number(given.get("alert_listen_volume"), DEFAULT_VOLUME)
        for key, value in (camera or {}).items():
            if key == "listen_seconds" and value not in (None, ""):
                seconds = _number(value, seconds)
            elif key == "listen_volume" and value not in (None, ""):
                volume = _number(value, volume)
        seconds = max(MIN_SECONDS, min(MAX_SECONDS, seconds))
        return {"enabled": enabled, "seconds": seconds,
                "volume": max(0.0, min(1.0, volume))}

    def alerted(self, camera: dict, kind: str, score: float, when: float) -> bool:
        """Take output ownership, or extend this camera's current ownership."""
        camera_id = str((camera or {}).get("id") or "")
        settings = self.settings(camera)
        if not camera_id or not settings["enabled"] or not camera.get("beep", True):
            return False
        with self.lock:
            if self._stopped or not self._enabled:
                return False
            running = self.runs.get(camera_id)
            now = self.clock()
            if (running is not None and not running["stop"].is_set()
                    and now < running["until"] and not running["error"]):
                running["until"] = now + settings["seconds"]
                running["extends"] += 1
                return True
            run = {"until": now + settings["seconds"], "started": time.time(),
                   "seconds": settings["seconds"], "volume": settings["volume"],
                   "kind": kind, "chunks": 0, "extends": 0, "error": "",
                   "stop": threading.Event(), "camera": camera, "id": camera_id,
                   "token": uuid.uuid4().hex, "files": set(),
                   "play": self.play, "stop_play": self.stop_play}
            self.output.claim(run)
            for previous in self.runs.values():
                previous["stop"].set()
            self.runs[camera_id] = run
            self.counts[camera_id] = self.counts.get(camera_id, 0) + 1
            thread = threading.Thread(target=self._listen, args=(run,),
                                      name=f"listen-{camera_id}", daemon=True)
            self._workers = {worker for worker in self._workers if worker.is_alive()}
            self._workers.add(thread)
            thread.start()
        log(f"listening to {camera.get('host') or camera_id} for "
            f"{settings['seconds']:g}s at volume {settings['volume']:.2f} ({kind})")
        return True

    def _allowed(self, run: dict) -> bool:
        return (self._enabled and not self._stopped and not run["stop"].is_set()
                and run["camera"].get("beep", True) and self.clock() < run["until"])

    def _pause(self, run: dict, duration: float) -> bool:
        """Wait an audio duration, interruptibly, without creating timer threads."""
        end = self.clock() + duration
        while self._allowed(run):
            remaining = min(end, run["until"]) - self.clock()
            if remaining <= 0:
                return True
            if self.wait(run["stop"], min(POLL_SECONDS, remaining)):
                return False
        return False

    def _listen(self, run: dict) -> None:
        source = None
        carry = b""
        try:
            if not self._allowed(run):
                return
            source = self.audio.acquire(run["id"])
            if source is None:
                raise RuntimeError("no audio source for this camera")
            os.makedirs(self.directory, exist_ok=True)
            cursor = [0]                         # independent of every browser/listen
            chunk_bytes = int(BYTES_PER_SECOND * CHUNK_SECONDS)
            while self._allowed(run):
                if source.stopped.is_set() or not self.audio.is_current(source):
                    retired, source = source, None
                    self.audio.release(retired)
                    carry = b""                 # never mix generations of PCM
                    cursor = [0]
                    if not self._allowed(run):
                        break
                    source = self.audio.acquire(run["id"])
                    if source is None:
                        raise RuntimeError("no audio source for this camera")
                    if source.stopped.is_set() or not self.audio.is_current(source):
                        break                    # next alert can start a fresh worker
                pcm = source.copy_read(cursor, timeout=min(
                    0.1, max(0.0, run["until"] - self.clock())))
                if not self._allowed(run):
                    break
                if source.stopped.is_set() or not self.audio.is_current(source):
                    continue                    # discard data from the retired source
                if not pcm:
                    failed = source.snapshot()
                    if failed.get("error"):
                        raise RuntimeError(failed["error"])
                    # A short final chunk may play within the remaining window;
                    # expired or muted carry is always discarded, never flushed.
                    if carry and run["until"] - self.clock() < CHUNK_SECONDS:
                        self._chunk(run, carry)
                        carry = b""
                    continue
                carry += pcm
                while len(carry) >= chunk_bytes and self._allowed(run):
                    block, carry = carry[:chunk_bytes], carry[chunk_bytes:]
                    self._chunk(run, block)
        except Exception as exc:
            self._note_error(run, str(exc))
            log(f"listening to {run['camera'].get('host') or run['id']} failed: {exc}")
        finally:
            carry = b""
            run["stop"].set()                   # never extend a worker already cleaning up
            self.output.release(run)             # never stops a replacement owner's sound
            if source is not None:
                try:
                    self.audio.release(source)
                except Exception as exc:
                    log(f"releasing audio for {run['id']} failed: {exc}")
            self._remove_chunks(run["files"], abandoned=True)
            with self.lock:
                if self.runs.get(run["id"]) is run:
                    self.runs.pop(run["id"])
                self.history.append({"camera": run["id"], "kind": run["kind"],
                                     "started": run["started"], "seconds": run["seconds"],
                                     "chunks": run["chunks"], "error": run["error"]})
                del self.history[:-20]

    def _chunk(self, run: dict, pcm: bytes) -> None:
        if not self._allowed(run):
            return
        _prune(self.directory)
        self._remove_chunks(self._files)
        with self.lock:
            if not self._allowed(run):
                return
            if len(self._files) >= MAX_CHUNK_FILES:
                self._note_error(run, "listen chunk cleanup is blocked; no more files written")
                run["stop"].set()
                return
            run["chunks"] += 1
            path = os.path.join(self.directory, f"listen-{run['token']}-{run['chunks']:05d}.wav")
            with _CHUNKS_LOCK:
                _ACTIVE_CHUNKS.add(path)
            self._files.add(path)
            self._busy_files.add(path)
            run["files"].add(path)
        try:
            with open(path, "wb") as handle:
                handle.write(wav_bytes(pcm, run["volume"]))
            while self._allowed(run):
                ready = self.output.ready_in(run)
                if ready and not self._pause(run, ready):
                    break
                played = self.output.start(run, path, lambda: self._allowed(run))
                if played is None:
                    continue                   # a beep arrived between readiness and start
                if not played:
                    self._note_error(run, "the sound output did not take the chunk")
                self._pause(run, len(pcm) / BYTES_PER_SECOND)
                break
        except OSError as exc:
            self._note_error(run, f"could not write the chunk: {exc}")
        finally:
            self.output.finish(run)
            with self.lock:
                self._busy_files.discard(path)
            self._remove_chunks({path})

    def _remove_chunks(self, paths, *, abandoned: bool = False) -> None:
        with self.lock:
            for path in tuple(paths):
                if path in self._busy_files:
                    continue
                with _CHUNKS_LOCK:
                    try:
                        os.remove(path)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        if abandoned:
                            _ACTIVE_CHUNKS.discard(path)
                            log(f"could not remove listen chunk {os.path.basename(path)}: {exc}")
                        continue
                    _ACTIVE_CHUNKS.discard(path)
                self._files.discard(path)
                for run in self.runs.values():
                    run["files"].discard(path)

    def _note_error(self, run: dict, message: str) -> None:
        with self.lock:
            run["error"] = message

    def cancel(self, camera_id: str) -> None:
        """Stop this camera immediately (for a UI mute), without affecting others."""
        with self.lock:
            run = self.runs.get(camera_id)
            if run is not None:
                run["stop"].set()
                self.output.release(run)

    def status(self) -> dict:
        with self.lock:
            playing = {camera_id: {key: run[key] for key in
                                   ("seconds", "volume", "kind", "chunks", "extends", "error")}
                       for camera_id, run in self.runs.items() if not run["stop"].is_set()}
            return {"enabled": self._enabled and not self._stopped
                    and bool(self.config.get("alert_listen", True)),
                    "seconds": _number(self.config.get("alert_listen_seconds"), DEFAULT_SECONDS),
                    "volume": _number(self.config.get("alert_listen_volume"), DEFAULT_VOLUME),
                    "playing": playing, "listens": dict(self.counts),
                    "recent": list(self.history[-5:])}

    def set_enabled(self, enabled: bool) -> None:
        """Pause automatic listening without losing counters or preventing resume."""
        with self.lifecycle_lock:
            with self.lock:
                if self._stopped:
                    return
                self._enabled = enabled
            if not enabled:
                self._cancel_all()

    def _cancel_all(self) -> None:
        # Never join under self.lock: workers take it to release files/history.
        with self.lock:
            for run in self.runs.values():
                run["stop"].set()
                self.output.release(run)
            workers = tuple(self._workers)
        self.output.cancel_beep()
        for thread in workers:
            if thread is not threading.current_thread():
                thread.join()
        self._remove_chunks(self._files, abandoned=True)
        with self.lock:
            self._workers.clear()

    def stop(self) -> None:
        """Permanently cancel output and clean all workers and PCM files."""
        with self.lifecycle_lock:
            with self.lock:
                self._stopped = True
                self._enabled = False
            self._cancel_all()
