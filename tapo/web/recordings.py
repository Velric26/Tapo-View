"""Timeline metadata and bounded on-demand browser playback conversion.

Original H.264 MP4 is immediately ready. HEVC originals are never replaced:
compatible=True creates a video-only libx264 copy through the same quota writer.
Two workers, no unbounded queue, cooperative cancellation and read leases keep
conversion from racing global retention or shutdown. No external ffmpeg binary
is required; PyAV owns demux/decode/encode/mux.
Timeline colors and navigation events come from the store's completed-coverage
snapshot; quiet footage is not inferred to be motion or proven object-free.
"""

import json
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from fractions import Fraction
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tapo.config import recording_mode
from tapo.recordings_store import QuotaExceeded


class _Cancelled(Exception):
    pass


class RecordingsAPI:
    def __init__(self, store, config):
        self.store = store
        self.config = config
        self._lock = threading.RLock()
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="recording-playback")
        self._jobs = {}
        self._failures = OrderedDict()
        self._closed = False

    @staticmethod
    def _json(payload, status=200):
        return status, "application/json", json.dumps(payload, allow_nan=False).encode("utf-8")

    @staticmethod
    def _arg(query, name, default=None):
        value = query.get(name, default)
        if isinstance(value, (list, tuple)):
            return value[0] if value else default
        return value

    def _timezone(self, query):
        value = self._arg(query, "timezone")
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise ValueError("timezone must be an IANA timezone name")
        return ZoneInfo(value)

    def get(self, parts, query):
        """What `/api/recordings/<parts>` answers."""
        match parts:
            case ["timeline"]:
                return self.timeline(query)
            case ["days"]:
                return self.days(query)
            case ["settings"]:
                return self._json({"settings": self.settings(), "storage": self.store.status()})
            case ["clip", clip_id]:
                return self.metadata(clip_id)
        return self._json({"error": "unknown route"}, 404)

    def post(self, parts, payload):
        match parts:
            case ["clip", clip_id, "prepare"]:
                compatible = payload.get("compatible", False)
                if not isinstance(compatible, bool):
                    raise ValueError("compatible must be true or false")
                return self.prepare(clip_id, compatible=compatible)
        return self._json({"error": "unknown route"}, 404)

    def settings(self):
        camera_modes = {str(camera["id"]): recording_mode(camera)
                        for camera in self.config.get("cameras", [])}
        for camera in self.store.cameras():
            camera_modes.setdefault(camera["id"], "off")
        return {"enabled": bool(self.config.get("recording", False)),
                "camera_modes": camera_modes,
                "max_gb": self.store.max_bytes / 1_000_000_000,
                "reserve_gb": self.store.reserve_bytes / 1_000_000_000,
                "pre_seconds": self.config.get("recording_pre_seconds", 5),
                "post_seconds": self.config.get("recording_post_seconds", 10),
                "segment_seconds": self.config.get("recording_segment_seconds", 60)}

    def timeline(self, query):
        cameras = self.store.cameras()
        camera = str(self._arg(query, "camera", cameras[0]["id"] if cameras else ""))
        try:
            zone = self._timezone(query)
        except (ValueError, ZoneInfoNotFoundError):
            return self._json({"error": "timezone must be a known IANA timezone name"}, 400)
        today = datetime.now(zone).replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            start_value = self._arg(query, "start", today.timestamp())
            # Calendar addition, not 86400 seconds, preserves local DST days.
            end_value = self._arg(query, "end", (today + timedelta(days=1)).timestamp())
            if start_value is None or end_value is None:
                raise TypeError("start and end cannot be null")
            start, end = float(start_value), float(end_value)
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                raise ValueError
            # fromtimestamp also rejects values outside the supported calendar.
            datetime.fromtimestamp(start, zone)
            datetime.fromtimestamp(end, zone)
        except (ValueError, TypeError, OverflowError, OSError):
            return self._json({"error": "start and end must be finite epoch seconds with end after start"}, 400)
        snapshot = self.store.timeline_data(camera, start, end)
        return self._json({"camera": camera, "start": start, "end": end,
                           **snapshot, "cameras": cameras,
                           "days": self.store.days(camera, zone), "storage": self.store.status(),
                           "settings": self.settings()})

    def days(self, query):
        cameras = self.store.cameras()
        camera = str(self._arg(query, "camera", cameras[0]["id"] if cameras else ""))
        try:
            zone = self._timezone(query)
        except (ValueError, ZoneInfoNotFoundError):
            return self._json({"error": "timezone must be a known IANA timezone name"}, 400)
        return self._json({"camera": camera, "days": self.store.days(camera, zone)})

    def metadata(self, clip_id):
        clip = self.store.get(clip_id)
        if clip is None:
            return self._json({"error": "no such completed recording"}, 404)
        return self._json({"clip": clip, "proxy": self.store.proxy(clip_id)})

    @staticmethod
    def _media(clip, compatible):
        codec = str(clip["codec"]).lower()
        needs_copy = compatible and codec not in ("h264", "avc", "avc1")
        return {"ready": False,
                "url": "/api/recordings/clip/" + clip["id"] + "/video"
                       + ("?compatible=1" if needs_copy else ""),
                "codec": "h264" if needs_copy else codec, "mime": "video/mp4"}

    def prepare(self, clip_id, compatible=False):
        if not isinstance(compatible, bool):
            return self._json({"ready": False, "error": "compatible must be a boolean"}, 400)
        clip = self.store.get(clip_id)
        if clip is None:
            return self._json({"ready": False, "error": "no such completed recording"}, 404)
        media = self._media(clip, compatible)
        needs_copy = compatible and str(clip["codec"]).lower() not in ("h264", "avc", "avc1")
        if not needs_copy:
            try:
                with self.store.lease(clip_id):
                    pass
            except (OSError, ValueError):
                return self._json({**media, "error": "recording media is unavailable"}, 404)
            return self._json({**media, "ready": True})
        with self._lock:
            if self._closed:
                return self._json({**media, "error": "playback preparation is shutting down"}, 503)
            proxy = self.store.proxy(clip_id)
            if proxy is None:
                return self._json({**media, "error": "recording was removed"}, 404)
            if proxy["state"] == "closed":
                try:
                    with self.store.lease(clip_id, compatible=True):
                        pass
                except (OSError, ValueError):
                    return self._json({**media, "error": "playback copy is unavailable"}, 404)
                self._failures.pop(clip_id, None)
                return self._json({**media, "ready": True, "progress": 1})
            failure = self._failures.pop(clip_id, None)
            if failure is not None:
                # Report a completed failure once. An explicit subsequent prepare
                # retries it, instead of poisoning this recording permanently.
                return self._json({**media, "error": failure[1], "retry_after": 2}, failure[0])
            job = self._jobs.get(clip_id)
            if job is not None:
                return self._json({**media, "progress": job["progress"], "retry_after": 1}, 202)
            if len(self._jobs) >= 2:
                return self._json({**media, "error": "two playback copies are already being prepared",
                                   "retry_after": 2}, 503)
            try:
                if not self.store.begin_proxy(clip_id):
                    return self._json({**media, "error": "playback copy is busy", "retry_after": 1}, 503)
            except FileNotFoundError:
                return self._json({**media, "error": "recording was removed"}, 404)
            except QuotaExceeded:
                return self._json({**media, "error": "recording budget or free disk reserve exhausted"}, 507)
            except OSError:
                return self._json({**media, "error": "failed playback copy cannot be replaced"}, 409)
            job = {"cancel": threading.Event(), "progress": 0.0}
            self._jobs[clip_id] = job
            try:
                job["future"] = self._workers.submit(self._convert, clip, job)
            except RuntimeError:
                self._jobs.pop(clip_id, None)
                self.store.abort_proxy(clip_id, "playback preparation unavailable")
                return self._json({**media, "error": "playback preparation unavailable"}, 503)
            return self._json({**media, "progress": 0, "retry_after": 1}, 202)

    def _progress(self, clip_id, value):
        with self._lock:
            job = self._jobs.get(clip_id)
            if job is not None:
                job["progress"] = min(0.99, max(0.0, value))

    def _convert(self, clip, job):
        clip_id = clip["id"]
        failure = None
        try:
            import av

            with self.store.lease(clip_id) as path:
                if job["cancel"].is_set():
                    raise _Cancelled
                with av.open(str(path), mode="r") as source:
                    video = source.streams.video[0]
                    rate = video.average_rate or video.base_rate or Fraction(25, 1)
                    # Keep native dimensions, timing, and visual content. Only the
                    # browser playback copy is encoded; the source remains intact.
                    with self.store.open_writer(clip_id, compatible=True) as writer:
                        with av.open(writer, mode="w", format="mp4",
                                     options={"movflags": "frag_keyframe+delay_moov+default_base_moof",
                                              "use_editlist": "1", "avoid_negative_ts": "disabled"}) as output:
                            stream = output.add_stream("libx264", rate=rate)
                            stream.width = video.codec_context.width
                            stream.height = video.codec_context.height
                            stream.pix_fmt = "yuv420p"
                            stream.time_base = Fraction(1, 90000)
                            stream.codec_context.time_base = stream.time_base
                            stream.options = {"crf": "23", "preset": "veryfast"}
                            origin = None
                            frames = 0
                            previous = -1
                            for frame in source.decode(video):
                                if job["cancel"].is_set():
                                    raise _Cancelled
                                if frame.pts is not None and frame.time_base is not None:
                                    timestamp = frame.pts * frame.time_base
                                    if origin is None:
                                        origin = timestamp
                                    elapsed = timestamp - origin
                                else:
                                    elapsed = Fraction(frames, 1) / rate
                                # Decoded pictures may retain the source time base;
                                # convert explicitly before sending them to x264.
                                pts = max(previous + 1, round(elapsed * 90000))
                                previous = pts
                                frame.pts = pts
                                frame.time_base = Fraction(1, 90000)
                                for packet in stream.encode(frame):
                                    output.mux(packet)
                                frames += 1
                                self._progress(clip_id, float(elapsed) / max(clip["duration"], 0.001))
                            if not frames:
                                raise OSError("no decodable video")
                            if job["cancel"].is_set():
                                raise _Cancelled
                            for packet in stream.encode(None):
                                output.mux(packet)
                    if job["cancel"].is_set():
                        raise _Cancelled
                    self.store.finish_proxy(clip_id)
        except _Cancelled:
            failure = (503, "playback preparation was cancelled")
        except QuotaExceeded:
            failure = (507, "recording budget or free disk reserve exhausted")
        except Exception:
            # Decoder errors can embed filesystem names; user-facing errors are
            # deliberately stable, credential-free and actionable.
            failure = (422, "playback conversion failed; retry or download the original HEVC recording")
        finally:
            if failure is not None:
                try:
                    self.store.abort_proxy(clip_id, failure[1])
                except Exception:
                    # Ownership/bytes remain in the persisted index even when
                    # cleanup cannot finish. Do not strand a busy worker slot.
                    failure = (507, failure[1] + "; playback cleanup failed and bytes remain charged")
            with self._lock:
                self._jobs.pop(clip_id, None)
                if failure is not None and not self._closed:
                    self._failures[clip_id] = failure
                    while len(self._failures) > 64:
                        self._failures.popitem(last=False)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for job in self._jobs.values():
                job["cancel"].set()
        # Join outside the API lock: workers publish completion under that lock.
        # No future is cancelled before it starts; every reserved proxy is cleaned
        # by its worker, including a cancellation before the first decoded frame.
        self._workers.shutdown(wait=True)
        with self._lock:
            self._failures.clear()
