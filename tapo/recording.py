"""Native packet recording with per-camera modes and bounded compressed context.

The registry owns RTSP connections. Each camera owns one bounded queue and mux
worker, so storage latency cannot make the shared HD viewer fall behind. MP4
writes, including headers and trailers, go through the store's authorized writer.
"""

from __future__ import annotations

import io
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from tapo.config import recording_mode
from tapo.console import log

if TYPE_CHECKING:
    from av.container import OutputContainer
    from av.packet import Packet
    from av.stream import Stream
    from av.video.stream import VideoStream

    from tapo.recordings_store import _MediaWriter


def _number(config, key, default, minimum):
    try:
        value = float(config.get(key, default))
    except (TypeError, ValueError):
        return default
    return max(minimum, value) if math.isfinite(value) else default


_REPAIRED_TIME_BASE = Fraction(1, 90000)  # fine enough for any frame spacing
_EPOCH_WINDOW = 60.0   # seconds over which the least delayed packet sets the wall clock
_LABEL_SLACK = 0.25    # a clip's saved time may differ from the best estimate by this much


class _Source:
    """Detached codec template, valid even after the RTSP container closes."""

    def __init__(self, av, stream: VideoStream, generation):
        self.generation = generation
        self.input = stream
        self.container = av.open(io.BytesIO(), mode="w", format="mp4")
        try:
            self.stream: VideoStream = self.container.add_stream_from_template(stream, opaque=True)
        except Exception:
            self.container.close()
            raise
        self.codec = stream.codec_context.name
        self.width = stream.codec_context.width
        self.height = stream.codec_context.height
        self.reordered = bool(stream.codec_context.has_b_frames)
        self.rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        self.frame_seconds = float(1 / self.rate) if self.rate else 0.0
        if self.rate:
            self.stream.codec_context.framerate = self.rate

    def __del__(self):
        try:
            self.container.close()
        except Exception:
            pass


@dataclass
class _Sample:
    packet: Packet[Stream]
    source: _Source
    wall: float               # when it arrived; once timed, when it was captured
    mono: float
    media: float = 0.0        # seconds on the recorder's clock for this connection

    @property
    def size(self):
        return self.packet.size


class _FrameClock:
    """Even frame times for a camera whose own timestamps repeat or run backwards.

    Such a camera stamps whole groups of frames early or late, yet its clock keeps
    real time on average. The frame rate it advertises does not: one that announces
    25 fps can deliver 17, and spacing frames by that number made an hour of video
    twenty minutes short. So the advertised rate only seeds the spacing, and the
    spacing then follows the stamps slowly enough that their jumps do not show.
    """

    GAIN = 0.03        # settles within seconds; a 0.35 s group jump moves a frame by about 5 ms
    LOST = 5.0         # further than this from the stamps, the footage is not continuous

    def __init__(self, period: float):
        self.period = period
        self.time: float | None = None
        self.origin = self.arrived = 0.0
        self.by_arrival = False

    def restart(self) -> None:
        """Begin again at zero with the next frame, keeping the learned spacing."""
        self.time = None

    def tick(self, stamp: float, arrival: float) -> float | None:
        """This frame's time in seconds since the restart, or None if frames are missing."""
        if self.by_arrival:
            stamp = arrival
        if self.time is None:
            self.origin, self.arrived, self.time = stamp, arrival, 0.0
            return self.time
        error = stamp - self.origin - (self.time + self.period)
        if abs(error) > self.LOST:
            # An outage shows in the arrivals too. If it does not, the stamps broke
            # and cannot be followed any more on this connection.
            if abs((stamp - self.origin) - (arrival - self.arrived)) > self.LOST:
                self.by_arrival = True
            return None
        self.time += min(max(self.period + self.GAIN * error, self.period / 2), self.period * 2)
        self.period = min(max(self.period + self.GAIN ** 2 / 4 * error, 1 / 240), 1.0)
        return self.time


def _copy_packet(av, packet: Packet[Stream]) -> Packet[Stream]:
    # A distinct packet wrapper retains the encoded buffer; changing timestamps
    # or output stream cannot mutate the packet the viewer subsequently decodes.
    copy: Packet[Stream] = av.Packet(packet)
    copy.pts, copy.dts = packet.pts, packet.dts
    copy.time_base, copy.duration = packet.time_base, packet.duration
    copy.is_keyframe = packet.is_keyframe
    copy.is_corrupt = packet.is_corrupt
    for side_data in packet.iter_sidedata():
        copy.set_sidedata(side_data, move=True)
    return copy


class _CameraRecorder:
    def __init__(self, owner, camera):
        self.owner, self.camera = owner, dict(camera)
        self.id = str(camera["id"])
        self.mode = recording_mode(camera)
        # Delayed results from a retired camera incarnation cannot annotate
        # footage saved after this worker's activation.
        self.observation_start_wall = time.time()
        # Only clip creation shares this gate with retirement. Packet and
        # observation producers never wait for filesystem/database operations.
        self.begin_gate = threading.Lock()
        self.condition = threading.Condition()
        self.queue: deque[_Sample | None] = deque()
        self.queue_bytes = 0
        self.buffer: deque[_Sample] = deque()
        self.buffer_bytes = 0
        # Each half has a separate ceiling; combined encoded retention is bounded.
        self.byte_limit = owner.buffer_bytes // 2
        self.source = None
        self.callback_source = None
        self.reset_pending = False
        self.stopping = False
        self.drain_new_clips = False
        self.deadline = 0.0
        self.event_wall = 0.0
        self.serial = 0
        self.handled_serial = 0
        self.observations = deque()
        self.observation_limit = 512
        self.observation_age = max(30.0, owner.pre + owner.post + owner.gop_limit + 6.0)
        self.observation_flush_at = 0.0
        self.retry_at = 0.0
        self.capture = None
        self.thread = threading.Thread(target=self._run, name=f"record-{self.id}", daemon=True)
        # Mux resources are created, used and retired only by this worker.
        self.clip = None
        self.output: OutputContainer | None = None
        self.writer: _MediaWriter | None = None
        self.output_stream: VideoStream | None = None
        self.base_pts: int | None = None
        self.start_wall = self.media_end = self.duration = 0.0
        self.start_media = 0.0
        self.joined_end: float | None = None
        self.last_dts: float | None = None
        # Wall time of media time zero: the lowest seen in this window and the last one.
        self.epoch: float | None = None
        self.epoch_before: float | None = None
        self.epoch_since = 0.0
        self.last_clock_offset = None
        self.frame_seconds = 0.0
        self.clock_source = None
        self.clock: _FrameClock | None = None
        self.stamp_steps: deque[float] = deque(maxlen=32)
        self.clock_rejected = False
        self.timing_error = ""
        self.timestamp_repairs = 0
        self.error = ""
        self.completed = 0
        self.dropped = 0
        self.sink = None
        self.lease_token = None

    def start(self):
        try:
            self.thread.start()
        except Exception as exc:
            with self.condition:
                self.stopping = True
                self.error = f"recording worker failed to start ({type(exc).__name__})"

    def motion(self, when):
        now = time.time()
        if not math.isfinite(when):
            return
        # Late motion cannot hold a camera indefinitely; wall-clock corrections
        # never alter the monotonic post-roll deadline already in progress.
        remaining = min(self.owner.post, max(0.0, when + self.owner.post - now))
        if not remaining:
            return
        with self.condition:
            if self.stopping:
                return
            self.deadline = max(self.deadline, time.monotonic() + remaining)
            self.event_wall = when
            self.serial += 1
            self.condition.notify()

    def active(self):
        with self.condition:
            return not self.stopping and (self.clip is not None or self.deadline > time.monotonic())

    def motion_active(self):
        with self.condition:
            return not self.stopping and self.deadline > time.monotonic()

    def observe(self, kind, start, end):
        now = time.monotonic()
        with self.condition:
            if self.stopping or start < self.observation_start_wall:
                return
            while self.observations and now - self.observations[0][0] > self.observation_age:
                self.observations.popleft()
            # Usually observations of one kind arrive consecutively. Merge only
            # actual overlaps; neither post-roll nor queue pressure creates labels.
            if self.observations:
                _, previous = self.observations[-1]
                if previous["kind"] == kind and start <= previous["end"] and end >= previous["start"]:
                    previous["start"] = min(previous["start"], start)
                    previous["end"] = max(previous["end"], end)
                    self.observations[-1] = (now, previous)
                    self.condition.notify()
                    return
            if len(self.observations) >= self.observation_limit:
                self.observations.popleft()
            self.observations.append((now, {"kind": kind, "start": start, "end": end}))
            self.condition.notify()

    def _flush_observations(self, *, final=False):
        now = time.monotonic()
        with self.condition:
            if not final and now < self.observation_flush_at and len(self.observations) < 128:
                return
            events = [event for queued, event in self.observations
                      if now - queued <= self.observation_age]
            self.observations.clear()
            self.observation_flush_at = now + 0.25
        if events:
            try:
                self.owner.store.record_events(self.id, events)
            except Exception as exc:
                # Annotation failure must not destroy otherwise valid video.
                self.error = f"recording annotations failed ({type(exc).__name__})"

    def _receive(self, token, packet, stream, wall, generation):
        with self.condition:
            # Capture incarnations can overlap during registry replacement.
            # A callback already snapshotted by the retired reader is obsolete,
            # including its disconnect sentinel, regardless of generation number.
            if self.stopping or token is not self.lease_token:
                return
            if packet is None:
                self.callback_source = None
                # Preserve all packets already received; the ordered boundary
                # closes the old generation before processing any reconnect.
                self.queue.append(None)
                self.condition.notify()
                return
            try:
                import av
                source = self.callback_source
                if source is None or source.input is not stream or source.generation != generation:
                    source = self.callback_source = _Source(av, stream, generation)
                copied = _copy_packet(av, packet)
                source.reordered |= (copied.pts != copied.dts
                                     or bool(stream.codec_context.has_b_frames))
                sample = _Sample(copied, source, wall, time.monotonic())
            except Exception as exc:
                self.error = f"packet capture failed ({type(exc).__name__})"
                self.reset_pending = True
                self.condition.notify()
                return
            oldest = next((item for item in self.queue if item is not None), None)
            if (sample.size > self.byte_limit or self.queue_bytes + sample.size > self.byte_limit
                    or (oldest is not None and sample.mono - oldest.mono > 2.0)):
                # Never continue a GOP after packet loss. The worker finalizes the
                # valid prefix and waits for a fresh keyframe, not a corrupt retry.
                self.queue.clear()
                self.queue_bytes = 0
                self.reset_pending = True
                self.dropped += 1
                if sample.size > self.byte_limit:
                    self.condition.notify()
                    return
            self.queue.append(sample)
            self.queue_bytes += sample.size
            self.condition.notify()

    def _attach(self):
        if self.capture is not None and not self.capture.stopped.is_set() and self.owner.registry.is_current(self.capture):
            return
        with self.condition:
            previous, previous_sink = self.capture, self.sink
            self.capture = None
            token = self.lease_token = object()
            self.callback_source = None
            # Drain received old-generation packets before the new lease begins.
            if previous is not None:
                self.queue.append(None)

            def receive(packet, stream, wall, generation):
                self._receive(token, packet, stream, wall, generation)

            self.sink = receive
        if previous is not None:
            self.owner.registry.release(previous, packet_sink=previous_sink)
        self.capture = self.owner.registry.acquire(self.id, "hi", packet_sink=receive)

    def _reset(self):
        self._finish()
        self.buffer.clear()
        self.buffer_bytes = 0
        self.source = None
        self.last_dts = self.epoch = self.epoch_before = self.joined_end = None
        self.last_clock_offset = None
        self.frame_seconds = 0.0

    def _run(self):
        try:
            while True:
                try:
                    if not self.stopping:
                        self._attach()
                    with self.condition:
                        if not self.stopping and not self.reset_pending and not self.queue:
                            self.condition.wait(0.25)
                        stopping = self.stopping
                        reset = self.reset_pending
                        self.reset_pending = False
                        had_item = bool(self.queue)
                        sample = self.queue.popleft() if had_item else None
                        if had_item and sample is None:
                            reset = True
                        if sample is not None:
                            self.queue_bytes -= sample.size
                        deadline, serial = self.deadline, self.serial
                    if stopping and not had_item:
                        break
                    if reset:
                        self._reset()
                    if sample is not None:
                        self._process(sample, deadline, serial)
                    elif self.mode == "motion" and self.clip is not None and time.monotonic() >= deadline:
                        self._finish()
                    self._flush_observations()
                except Exception as exc:
                    self._fail(exc)
                    self._reset()
                    with self.condition:
                        if not self.stopping:
                            self.condition.wait(0.25)
        finally:
            with self.condition:
                self.stopping = True
                self.lease_token = None
            self._finish()
            self._flush_observations(final=True)
            if self.capture is not None:
                self.owner.registry.release(self.capture, packet_sink=self.sink)
                self.capture = None
            with self.condition:
                self.queue.clear()
                self.queue_bytes = 0
                self.callback_source = None
            self.buffer.clear()
            self.buffer_bytes = 0
            self.source = None
            self.clock_source = None

    def _process(self, sample: _Sample, deadline, serial):
        with self.condition:
            if self.stopping and self.clip is None and not self.drain_new_clips:
                return
        packet = sample.packet
        tb = packet.time_base
        pts, packet_dts = packet.pts, packet.dts
        if tb is None or packet_dts is None or pts is None or packet.is_corrupt:
            self._reset()
            return
        source = sample.source
        if self.clock_source is not source:
            self.clock_source = source
            self.clock = None
            self.stamp_steps.clear()
            self.clock_rejected = False
            self.timing_error = ""
        if self.source is not source:
            self._reset()
            self.source = source
        if self.clock_rejected:
            return
        dts = float(packet_dts * tb)
        clock_offset = sample.wall - sample.mono
        if self.clock is None and self.last_dts is not None:
            if dts > self.last_dts:
                self.stamp_steps.append(dts - self.last_dts)
            else:
                # Some cameras publish equal/regressing clocks for valid ordered access
                # units. Time that whole generation evenly from its next keyframe,
                # never by adding an offset at each malformed timestamp.
                self._reset()
                self.source = source
                if source.reordered or packet.pts != packet.dts:
                    self.clock_rejected = True
                    self.timing_error = "cannot repair malformed timestamps with frame reordering"
                    return
                period = self._frame_period(source, packet)
                if period is None:
                    self.clock_rejected = True
                    self.timing_error = "cannot repair malformed timestamps without a native frame rate"
                    return
                self.clock = _FrameClock(period)
                self.timestamp_repairs += 1
                log(f"recording {self.id}: camera timestamps run backwards; timing frames evenly, "
                    f"starting from {1 / period:.3g} fps")
        if self.clock is not None:
            if source.reordered or packet.pts != packet.dts:
                self._reset()
                self.source = source
                self.clock_rejected = True
                self.timing_error = "cannot repair malformed timestamps with frame reordering"
                return
            media = None if self.epoch is None else self.clock.tick(dts, sample.mono)
            if media is None:
                # Nothing to continue: a first frame, or one after missing footage.
                self._reset()
                self.source = source
                if not packet.is_keyframe:
                    return
                self.clock.restart()
                media = self.clock.tick(dts, sample.mono)
                if media is None:
                    raise RuntimeError("a restarted frame clock has no time")
            packet.time_base = tb = _REPAIRED_TIME_BASE
            pts = packet_dts = round(media / tb)
            packet.pts = packet.dts = pts
            packet.duration = max(1, round(self.clock.period / tb))
            dts = float(packet_dts * tb)
        if ((self.last_dts is not None and dts - self.last_dts > 5.0)
                or (self.last_clock_offset is not None and abs(clock_offset - self.last_clock_offset) > 2.0)):
            self._reset()
            self.source = source
        if self.epoch is None and not packet.is_keyframe:
            return
        if self.last_dts is not None:
            self.frame_seconds = dts - self.last_dts
        self.last_dts = dts
        self.last_clock_offset = clock_offset
        sample.media = float(pts * tb)
        sample.wall = self._epoch(sample.media, sample.wall) + sample.media
        if self.mode == "motion":
            self._remember(sample)
        now = time.monotonic()
        wanted = (self.mode == "always" or sample.mono < deadline) and bool(self.owner.config.get("recording", False))
        # Retirement closes ingress immediately but preserves the valid queued
        # suffix of an existing clip. A normal service shutdown may also finish
        # a pending motion request; an Off boundary cannot create another file.
        if self.stopping and self.clip is not None:
            wanted = True
        if self.clip is not None:
            base_pts = self.base_pts
            if base_pts is None:
                raise RuntimeError("active recording has no timestamp origin")
            elapsed = float((pts - base_pts) * tb)
            if not wanted:
                self._finish()
            elif not self.stopping and packet.is_keyframe and elapsed >= self.owner.segment:
                self._finish()
                if now >= self.retry_at and self._begin(sample):
                    self._mux(sample)
            else:
                self._mux(sample)
            return
        if not wanted or now < self.retry_at:
            return
        # A new motion request selects the oldest retained independent GOP. A
        # failed mux must not repeatedly reopen that same broken prefix.
        if self.mode == "motion" and serial != self.handled_serial:
            self.handled_serial = serial
            candidates = list(self.buffer)
            if candidates and candidates[0].packet.is_keyframe:
                if not self._begin(candidates[0]):
                    return
                for retained in candidates:
                    if retained.packet.is_keyframe and self.duration >= self.owner.segment:
                        if not self._finish():
                            return
                        if not self._begin(retained):
                            return
                    self._mux(retained)
                return
        if packet.is_keyframe and self._begin(sample):
            self._mux(sample)

    def _frame_period(self, source: _Source, packet) -> float | None:
        """A first guess at the time between frames: as stamped, else as advertised."""
        if len(self.stamp_steps) >= 5:
            return sorted(self.stamp_steps)[len(self.stamp_steps) // 2]
        if source.rate and source.rate > 0:
            return float(1 / source.rate)
        if packet.duration and packet.duration > 0 and packet.time_base > 0:
            return float(packet.duration * packet.time_base)
        return None

    def _epoch(self, media: float, arrived: float) -> float:
        """The wall time of media time zero, from the least delayed recent packet.

        Delivery only ever makes a frame late. A camera opens a stream with a couple
        of seconds it had stored, so the first packet is the worst one to trust. Two
        windows, so a camera clock that is slightly fast or slow is followed too.
        """
        offset = arrived - media
        if self.epoch is None:
            self.epoch, self.epoch_since = offset, media
        elif media - self.epoch_since >= _EPOCH_WINDOW:
            self.epoch_before, self.epoch, self.epoch_since = self.epoch, offset, media
        else:
            self.epoch = min(self.epoch, offset)
        return self.epoch if self.epoch_before is None else min(self.epoch, self.epoch_before)

    def _remember(self, sample: _Sample):
        if not self.buffer and not sample.packet.is_keyframe:
            return
        self.buffer.append(sample)
        self.buffer_bytes += sample.size
        cutoff = sample.mono - self.owner.pre
        # Keep the keyframe immediately preceding the five-second boundary.
        # At most one bounded extra GOP is retained to make the pre-roll playable.
        remove = 0
        for index, item in enumerate(self.buffer):
            if item.packet.is_keyframe and item.mono <= cutoff:
                remove = index
        for _ in range(remove):
            self.buffer_bytes -= self.buffer.popleft().size
        while self.buffer and (self.buffer_bytes > self.byte_limit
                or sample.mono - self.buffer[0].mono > self.owner.pre + self.owner.gop_limit):
            self.buffer_bytes -= self.buffer.popleft().size
        while self.buffer and not self.buffer[0].packet.is_keyframe:
            self.buffer_bytes -= self.buffer.popleft().size

    def _begin(self, sample: _Sample):
        with self.begin_gate:
            with self.condition:
                if ((self.stopping and not self.drain_new_clips)
                        or not self.owner.config.get("recording", False)):
                    return False
            self._open_clip(sample)
            return True

    def _open_clip(self, sample: _Sample):
        import av
        source = sample.source
        if source.codec not in ("h264", "hevc", "h265"):
            raise ValueError("unsupported native video codec")
        # A split does not leave a hairline gap or overlap between two clips.
        start = sample.wall
        if self.joined_end is not None and abs(start - self.joined_end) < _LABEL_SLACK:
            start = self.joined_end
        self.clip = self.owner.store.begin(self.id, self.camera.get("name") or self.id,
                                          start, source.codec, source.width, source.height,
                                          annotated=True)
        try:
            self.writer = self.owner.store.open_writer(self.clip["id"])
            self.output = av.open(self.writer, mode="w", format="mp4", options={
                # The initial fragment must establish the B-frame decode lead
                # before moov is written. A real edit list trims that lead so
                # presentation time zero is the keyframe's wall-clock start.
                # empty_moov cannot write this offset; negative_cts_offsets also
                # changes the DTS origin and is not a substitute for the edit.
                "movflags": "frag_keyframe+delay_moov+default_base_moof",
                "use_editlist": "1",
                "avoid_negative_ts": "disabled", "flush_packets": "1",
                "frag_duration": "1000000", "frag_size": str(self.byte_limit // 4),
            })
            self.output_stream = self.output.add_stream_from_template(source.stream, opaque=True)
            if source.rate:
                self.output_stream.codec_context.framerate = source.rate
            self.output_stream.time_base = sample.packet.time_base
            if source.codec in ("hevc", "h265"):
                self.output_stream.codec_context.codec_tag = "hvc1"
            self.base_pts = sample.packet.pts
            self.start_wall = start
            self.start_media = sample.media
            self.media_end = self.duration = 0.0
            self.error = ""
        except Exception:
            self._discard()
            raise

    def _mux(self, sample: _Sample):
        import av

        output, output_stream, base_pts = self.output, self.output_stream, self.base_pts
        if output is None or output_stream is None or base_pts is None:
            raise RuntimeError("recording mux resources are missing")
        packet = _copy_packet(av, sample.packet)
        pts, dts, tb = packet.pts, packet.dts, packet.time_base
        if pts is None or dts is None or tb is None:
            raise ValueError("recording packet has no timestamps")
        seconds = float(tb)
        frame_seconds = sample.source.frame_seconds or self.frame_seconds
        duration = packet.duration or max(1, round(frame_seconds / seconds))
        packet.duration = duration
        packet.pts = pts - base_pts
        packet.dts = dts - base_pts
        end = float((pts - base_pts + duration) * tb)
        packet.stream = output_stream
        output.mux(packet)
        self.media_end = max(self.media_end, end)
        self.duration = self.media_end

    def _discard(self):
        clip, self.clip = self.clip, None
        output, self.output = self.output, None
        writer, self.writer = self.writer, None
        self.output_stream = None
        failure = None
        if output is not None:
            try:
                output.close()
            except Exception as exc:
                failure = exc
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                if failure is None:
                    failure = exc
        if clip is not None:
            try:
                self.owner.store.abort(clip["id"])
            except Exception as exc:
                if failure is None:
                    failure = exc
        if failure is not None:
            self.error = f"recording cleanup failed ({type(failure).__name__})"
            log(f"recording {self.id}: {self.error}")

    def _finish(self):
        clip = self.clip
        if clip is None:
            return True
        try:
            if not self.duration:
                self._discard()
                return True
            output, writer = self.output, self.writer
            if output is None or writer is None:
                raise RuntimeError("active recording has no output or writer")
            self.output = None
            output.close()
            self.writer = None
            writer.close()
            # The first packets of a connection are late ones; by now it is known how late.
            epochs = [value for value in (self.epoch, self.epoch_before) if value is not None]
            if epochs and abs(min(epochs) + self.start_media - self.start_wall) >= _LABEL_SLACK:
                self.start_wall = min(epochs) + self.start_media
            end = self.start_wall + self.duration
            self.owner.store.finish(clip["id"], end, self.duration, start=self.start_wall)
            self.joined_end = end
            self.clip = None
            self.output_stream = None
            self.completed += 1
            return True
        except Exception as exc:
            self._fail(exc)
            return False

    def _fail(self, exc):
        # Exception text is intentionally excluded: demux/mux libraries can echo
        # credentials and full private filesystem paths in arbitrary messages.
        error = f"recording failed ({type(exc).__name__})"
        if self.error != error:
            log(f"recording {self.id}: {error}")
        self.error = error
        self.retry_at = time.monotonic() + 5.0
        self.handled_serial = self.serial
        self._discard()
        self.buffer.clear()
        self.buffer_bytes = 0

    def request_stop(self, *, drain=False):
        # Wait outside the manager map lock. Off retirement forbids new clips;
        # ordinary service shutdown can finish already accepted pending media.
        with self.begin_gate:
            with self.condition:
                if self.stopping:
                    return
                self.drain_new_clips = bool(drain)
                self.stopping = True
                self.lease_token = None
                self.condition.notify_all()

    def stop(self, *, drain=False):
        self.request_stop(drain=drain)
        if self.thread.is_alive():
            self.thread.join()
        else:
            with self.condition:
                self.observations.clear()

    def status(self):
        with self.condition:
            snapshot = self.capture.snapshot() if self.capture is not None else {}
            state = snapshot.get("state", "idle")
            clock = self.clock
            return {"camera": self.id, "active": self.active(), "connected": state == "live",
                "recording": self.mode, "motion_active": self.motion_active(),
                "state": state, "generation": snapshot.get("generation", 0),
                "frame_age": snapshot.get("frame_age"),
                "buffer_bytes": self.buffer_bytes, "queued_bytes": self.queue_bytes,
                "buffer_limit_bytes": self.owner.buffer_bytes,
                "timing": ("unsupported" if self.clock_rejected else
                           "repaired" if clock is not None else "source"),
                "measured_fps": round(1 / clock.period, 2) if clock is not None else None,
                "timestamp_repairs": self.timestamp_repairs,
                "timing_error": self.timing_error,
                "native_fps": float(self.clock_source.rate) if self.clock_source and self.clock_source.rate else None,
                "clips": self.completed, "dropped": self.dropped,
                "error": self.timing_error or self.error or snapshot.get("error", "")}


class VideoRecorder:
    """Configured cameras record independently of JPEG evidence and alert toggles."""

    def __init__(self, config, registry, store):
        self.config, self.registry, self.store = config, registry, store
        self.pre = _number(config, "recording_pre_seconds", 5.0, 0.0)
        self.post = _number(config, "recording_post_seconds", 10.0, 0.01)
        self.segment = _number(config, "recording_segment_seconds", 60.0, 1.0)
        self.gop_limit = _number(config, "recording_gop_limit_seconds", 10.0, 1.0)
        self.buffer_bytes = int(_number(config, "recording_buffer_mb", 32.0, 1.0) * 1024 * 1024)
        self.cameras = {str(camera["id"]): _CameraRecorder(self, camera)
                        for camera in config.get("cameras", [])
                        if config.get("recording", False) and recording_mode(camera) != "off"}
        self.lock = threading.Lock()
        # Lifecycle operations may join workers; producers only take the map
        # lock, so one camera's slow finalization cannot stall another camera.
        self.lifecycle_lock = threading.Lock()
        self.started = False
        self.stopped = False

    def start(self):
        with self.lifecycle_lock:
            with self.lock:
                if self.started or self.stopped:
                    return
                self.started = True
                for camera in self.cameras.values():
                    camera.start()

    def configure_camera(self, camera):
        """Apply one mode, synchronously retiring its old worker when needed."""
        camera_id = str(camera["id"])
        mode = recording_mode(camera) if self.config.get("recording", False) else "off"
        with self.lifecycle_lock:
            with self.lock:
                if self.stopped:
                    return
                previous = self.cameras.get(camera_id)
                if previous is not None and previous.mode == mode:
                    with previous.condition:
                        previous.camera = dict(camera)
                    return
                previous = self.cameras.pop(camera_id, None)
            if previous is not None:
                previous.stop()
            if mode != "off":
                replacement = _CameraRecorder(self, camera)
                with self.lock:
                    self.cameras[camera_id] = replacement
                    if self.started:
                        replacement.start()

    def motion(self, camera, when):
        try:
            when = float(when)
        except (TypeError, ValueError, OverflowError):
            return
        with self.lock:
            if self.stopped or not self.started or not self.config.get("recording", False) or recording_mode(camera) == "off":
                return
            recorder = self.cameras.get(str(camera["id"]))
            if recorder is not None:
                recorder.motion(when)

    def observe(self, camera, kind, start, end):
        """Queue real detection spans without filesystem or database work."""
        if kind not in ("motion", "person", "pet"):
            return
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            return
        with self.lock:
            if self.stopped or not self.started or not self.config.get("recording", False) or recording_mode(camera) == "off":
                return
            recorder = self.cameras.get(str(camera["id"]))
            if recorder is not None:
                recorder.observe(kind, start, end)

    def motion_active(self, camera_id):
        """Whether a motion post-roll deadline is live, even in Always mode."""
        with self.lock:
            recorder = self.cameras.get(str(camera_id))
            return recorder.motion_active() if recorder is not None else False

    def status(self):
        with self.lock:
            return {camera_id: camera.status() for camera_id, camera in self.cameras.items()}

    def stop(self):
        with self.lifecycle_lock:
            with self.lock:
                self.stopped = True
                cameras = list(self.cameras.values())
                self.cameras.clear()
            drain = bool(self.config.get("recording", False))
            # Close every producer gate before waiting on any worker's trailer.
            for camera in cameras:
                camera.request_stop(drain=drain)
            for camera in cameras:
                camera.stop(drain=drain)
