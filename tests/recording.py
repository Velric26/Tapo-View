"""Video: the files, their times, the timeline and the disk space."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from tapo.alerts import Alerts
from tests.common import FakeRegistry, check, raw_anchors

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from numpy.typing import NDArray


def check_recording_media(scratch: Path) -> None:
    """B-frame passthrough must retain native quality and zero-origin seeking."""
    print("\nNative recording media")
    import hashlib
    from fractions import Fraction
    from types import SimpleNamespace

    import av
    import numpy as np
    from av.video.stream import VideoStream

    from tapo.recording import VideoRecorder
    from tapo.recordings_store import RecordingStore

    def encoded_source(path, bframes):
        with av.open(str(path), "w") as media:
            stream = media.add_stream("libx264", rate=25)
            stream.width, stream.height, stream.pix_fmt = 1920, 1080, "yuv420p"
            stream.options = {"preset": "ultrafast", "g": "25", "bf": str(bframes), "scenecut": "0"}
            image = np.full((1080, 1920, 3), 110, dtype=np.uint8)
            for index in range(75):
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts, frame.time_base = index, Fraction(1, 25)
                for packet in stream.encode(frame):
                    media.mux(packet)
            for packet in stream.encode(None):
                media.mux(packet)

    source = scratch / "native-bframes.mp4"
    encoded_source(source, 3)

    class PacketSource:
        def __init__(self):
            self.sink: Callable[[av.Packet, VideoStream, float, int], None] | None = None
            self.attached = threading.Event()
            self.capture = SimpleNamespace(stopped=threading.Event(),
                snapshot=lambda: {"state": "live", "generation": 1, "frame_age": 0})

        def acquire(self, camera_id, lane, *,
                    packet_sink: Callable[[av.Packet, VideoStream, float, int], None] | None = None):
            self.sink = packet_sink
            self.attached.set()
            return self.capture

        def is_current(self, capture):
            return capture is self.capture

        def release(self, capture, *, packet_sink=None):
            self.sink = None

    camera = {"id": "native-muted", "collect": False, "beep": False,
              "alerts": {"motion": False, "person": False, "pet": False}}
    config = {"cameras": [camera], "recording": True,
              "recording_reserve_gb": 0, "recording_max_gb": 0.1}
    store = RecordingStore(config, directory=scratch / "native-output", database=scratch / "native-output.db")
    packets = PacketSource()
    recorder = VideoRecorder(config, packets, store)
    try:
        recorder.start()
        if not packets.attached.wait(5):
            raise AssertionError("native packet reader did not attach")
        sink = packets.sink
        assert sink is not None, "attached packet reader must supply its sink"
        recorder.motion(camera, time.time())
        original = []
        with av.open(str(source)) as media:
            stream = media.streams.video[0]
            for packet in media.demux(stream):
                if not packet.size:
                    continue
                original.append(hashlib.sha256(bytes(packet)).digest())
                sink(packet, stream, time.time(), 1)
            recorder.stop()
        clips = store.clips(camera["id"], 0, time.time() + 60)
        check("muted JPEG-opted-out cameras still produce native motion video",
              len(clips) == 1 and clips[0]["codec"] == "h264")
        if not clips:
            return
        with store.lease(clips[0]["id"]) as path:
            with av.open(str(path)) as media:
                stream = media.streams.video[0]
                remuxed = [packet for packet in media.demux(stream) if packet.size]
                assert remuxed, "recorded native clip must contain encoded packets"
                check("native recording preserves encoded frame payloads and resolution",
                      [hashlib.sha256(bytes(packet)).digest() for packet in remuxed] == original
                      and (stream.codec_context.width, stream.codec_context.height) == (1920, 1080))
                ends = []
                for packet in remuxed:
                    assert packet.pts is not None and packet.duration is not None and packet.time_base is not None, \
                        "recorded native packets must carry presentation clocks"
                    ends.append(float((packet.pts + packet.duration) * packet.time_base))
                check("B-frame recording metadata matches the actual presentation end",
                      abs(max(ends) - clips[0]["duration"]) < 0.001)
            with av.open(str(path)) as media:
                first = None
                count = 0
                for frame in media.decode(video=0):
                    if first is None:
                        assert frame.pts is not None and frame.time_base is not None, \
                            "decoded native frames must carry presentation clocks"
                        first = float(frame.pts * frame.time_base)
                    count += 1
                check("B-frame video seeks from zero without dropping decoded frames",
                      first is not None and abs(first) < 0.001 and count == 75)
    finally:
        recorder.stop()
        store.close()
    # Static native footage must record in Always without a motion trigger.
    always_camera = {**camera, "id": "native-always", "recording": "always"}
    always_config = {**config, "cameras": [always_camera]}
    store = RecordingStore(always_config, directory=scratch / "always-output",
                           database=scratch / "always-output.db")
    packets = PacketSource()
    recorder = VideoRecorder(always_config, packets, store)
    try:
        recorder.start()
        if not packets.attached.wait(5):
            raise AssertionError("Always packet reader did not attach")
        sink = packets.sink
        assert sink is not None, "attached Always packet reader must supply its sink"
        with av.open(str(source)) as media:
            stream = media.streams.video[0]
            for packet in media.demux(stream):
                if packet.size:
                    sink(packet, stream, time.time(), 1)
            recorder.stop()
        clips = store.clips(always_camera["id"], 0, time.time() + 60)
        snapshot = store.timeline_data(always_camera["id"], 0, time.time() + 60)
        check("Always records a static scene without inventing a motion event",
              len(clips) == 1 and snapshot["events"] == []
              and [(s["kind"], s["classified"]) for s in snapshot["segments"]] == [("none", True)])
        if clips:
            with store.lease(clips[0]["id"]) as path:
                with av.open(str(path)) as media:
                    hashes = [hashlib.sha256(bytes(p)).digest() for p in media.demux(video=0) if p.size]
                with av.open(str(path)) as media:
                    frames = list(media.decode(video=0))
            check("Always preserves accepted native B-frame packets through shutdown",
                  hashes == original and len(frames) == 75
                  and all((f.width, f.height) == (1920, 1080) for f in frames))
    finally:
        recorder.stop()
        store.close()

    source = scratch / "native-malformed-clock.mp4"
    encoded_source(source, 0)
    store = RecordingStore(config, directory=scratch / "clock-output", database=scratch / "clock-output.db")
    packets = PacketSource()
    recorder = VideoRecorder(config, packets, store)
    try:
        recorder.start()
        if not packets.attached.wait(5):
            raise AssertionError("native packet reader did not attach")
        sink = packets.sink
        assert sink is not None, "attached packet reader must supply its sink"
        recorder.motion(camera, time.time())
        original, began = [], time.time()
        with av.open(str(source)) as media:
            stream = media.streams.video[0]
            for index, packet in enumerate(p for p in media.demux(stream) if p.size):
                original.append(hashlib.sha256(bytes(packet)).digest())
                if index == 10:
                    assert packet.time_base is not None, "encoded source packet must carry a time base"
                    packet.pts = packet.dts = round(Fraction(5, 25) / packet.time_base)
                sink(packet, stream, began + index / 25, 1)      # arriving as a camera sends them
            recorder.stop()
        clips = store.clips(camera["id"], 0, time.time() + 60)
        hashes, count, origins, valid_dts = [], 0, [], True
        for clip in clips:
            with store.lease(clip["id"]) as path:
                with av.open(str(path)) as media:
                    stream = media.streams.video[0]
                    valid_dts &= stream.average_rate == 25
                    previous = None
                    for packet in media.demux(stream):
                        if not packet.size:
                            continue
                        hashes.append(hashlib.sha256(bytes(packet)).digest())
                        assert packet.dts is not None, "remuxed packets must carry decoding timestamps"
                        valid_dts &= previous is None or packet.dts > previous
                        previous = packet.dts
                with av.open(str(path)) as media:
                    frames = 0
                    for frame in media.decode(video=0):
                        if not frames:
                            assert frame.pts is not None and frame.time_base is not None, \
                                "decoded repaired frames must carry presentation clocks"
                            origins.append(float(frame.pts * frame.time_base))
                        frames += 1
                    count += frames
                    valid_dts &= abs(clip["duration"] - frames / 25) < 0.001
        check("malformed camera clocks resume at a fresh keyframe without changing coded video",
              hashes == original[:10] + original[25:] and count == 60)
        check("repaired native-rate video retains monotonic DTS and exact seek/duration",
              valid_dts and origins == [0.0, 0.0])
    finally:
        recorder.stop()
        store.close()


def check_recording_clock(scratch: Path) -> None:
    """Clips keep real time whatever frame rate and timestamps a camera claims."""
    print("\nRecording clock")
    from fractions import Fraction
    from types import SimpleNamespace

    from tapo import recording
    from tapo.recordings_store import RecordingStore

    config = {"recording": True, "recording_reserve_gb": 0,
              "cameras": [{"id": "clock", "recording": "motion"}]}
    began = 1_790_000_000.0

    def feed(frames, advertised):
        """Each frame is (captured, stamped, arrived) seconds; returns the recorder and its labels."""
        worker = recording.VideoRecorder(config, SimpleNamespace(), SimpleNamespace()).cameras["clock"]
        source = SimpleNamespace(rate=Fraction(advertised), frame_seconds=1 / advertised, reordered=False)
        labels = []
        for index, (captured, stamped, arrived) in enumerate(frames):
            stamp = round(stamped * 90000)
            packet = SimpleNamespace(pts=stamp, dts=stamp, time_base=Fraction(1, 90000), duration=0,
                                     is_corrupt=False, is_keyframe=index % 30 == 0, size=1)
            sample = recording._Sample(packet, source, began + arrived, arrived)  # type: ignore[arg-type]
            worker._process(sample, 0.0, 0)
            labels.append((sample.wall - began - captured, packet.pts * packet.time_base, worker.epoch is not None))
        return worker, labels

    def grouped(fps, seconds, late=lambda when: 0.02):
        """As these cameras stamp: every other group of eight frames 0.35 s ahead."""
        return [(index / fps, index / fps + (0.35 if index // 8 % 2 else 0.0),
                 index / fps + late(index / fps)) for index in range(int(fps * seconds))]

    for fps, advertised in ((16.66, 25), (14.95, 15), (14.318, 14)):
        worker, labels = feed(grouped(fps, 1800), advertised)
        check(f"half an hour at {fps} fps, advertised as {advertised}, keeps real time",
              worker.clock is not None and all(abs(error) < 0.75 for error, _, _ in labels[-200:]),
              f"off by {labels[-1][0]:.1f} s")
        steps = [float(b[1] - a[1]) * fps for a, b in zip(labels[-400:], labels[-399:], strict=False)]
        check(f"frames at {fps} fps are spaced evenly although the stamps jump",
              min(steps) > 0.8 and max(steps) < 1.2, f"{min(steps):.2f} to {max(steps):.2f} frame times")

    burst = grouped(15, 120, late=lambda when: max(0.02, 2.0 - when))
    check("video a camera had stored before the connection does not make every later label late",
          abs(feed(burst, 15)[1][-1][0]) < 0.5)
    slow = [(n / 15, n / 15 * 0.9995, n / 15 + 0.02) for n in range(15 * 3600)]
    worker, labels = feed(slow, 15)
    check("a well-behaved but slow camera clock is followed without repair",
          worker.clock is None and abs(labels[-1][0]) < 0.25, f"off by {labels[-1][0]:.2f} s")
    stuck = [(n / 15, min(n / 15, 20.0), n / 15 + 0.02) for n in range(15 * 600)]
    worker, labels = feed(stuck, 15)
    recorded = sum(kept for _, _, kept in labels) / len(labels)
    check("a camera whose stamps stop altogether is timed by arrival instead",
          abs(labels[-1][0]) < 0.5 and recorded > 0.95, f"off by {labels[-1][0]:.1f} s, {recorded:.0%} kept")
    outage = [frame for frame in grouped(15, 300) if not 100 <= frame[0] < 160]
    worker, labels = feed(outage, 15)
    check("a minute the camera did not send stays a gap in the times",
          worker.clock is not None and not worker.clock.by_arrival and abs(labels[-1][0]) < 0.5)

    store = RecordingStore(config, directory=scratch / "clock-labels", database=scratch / "clock-labels.db")
    try:
        clip = store.begin("clock", "Clock", began + 2, "h264", 1, 1, annotated=True)
        writer = store.open_writer(clip["id"])
        writer.write(b"media")
        writer.close()
        store.finish(clip["id"], began + 60, 60.0, start=began)
        saved = store.clips("clock", began - 1, began + 100)
        check("a clip opened with a late label is saved with the corrected one",
              [(row["start"], row["end"]) for row in saved] == [(began, began + 60)])
    finally:
        store.close()


def check_recording_storage(scratch: Path) -> None:
    """Hard video allowance, FIFO across cameras, leases and filesystem failures."""
    print("\nRecording storage")
    from types import SimpleNamespace
    from unittest.mock import patch

    import tapo.recordings_store as recording_module
    from tapo.recordings_store import QuotaExceeded, RecordingStore

    directory = scratch / "video-budget"
    store = RecordingStore({"recording_max_gb": 4096 / 1e9, "recording_reserve_gb": 0},
                           directory=directory, database=scratch / "video-budget.db")
    writers = []
    try:
        def completed(camera, start, size):
            clip = store.begin(camera, camera, start, "h264", 1920, 1080)
            with store.open_writer(clip["id"]) as writer:
                writer.write(b"x" * size)
            store.finish(clip["id"], start + 5, 5)
            return clip

        oldest = completed("a", 100, 800)
        next_oldest = completed("b", 200, 800)
        active = store.begin("c", "c", 300, "h264", 1920, 1080)
        writer = store.open_writer(active["id"])
        writers.append(writer)
        writer.write(b"x" * 800)
        with store.lease(oldest["id"]):
            store.set_limits(1700 / 1e9, 0)
            check("shared video FIFO skips leased and active clips across cameras",
                  store.get(oldest["id"]) is not None and store.get(next_oldest["id"]) is None
                  and Path(active["path"]).is_file() and store.status()["used_bytes"] == 1600)
            writer.seek(0)
            writer.write(b"y" * 50)
            check("overwriting video bytes does not charge them twice", store.status()["used_bytes"] == 1600)
            writer.seek(1200)
            try:
                writer.write(b"z" * 100)
                rejected = False
            except QuotaExceeded:
                rejected = True
            check("protected video cannot grow beyond the shared allowance",
                  rejected and Path(active["path"]).stat().st_size == 800)
        writer.write(b"z" * 100)
        check("releasing a playback lease permits oldest footage deletion",
              store.get(oldest["id"]) is None and store.status()["used_bytes"] == 1300)
        writer.write(b"z" * 400)
        try:
            writer.write(b"!")
            rejected = False
        except QuotaExceeded:
            rejected = True
        check("video growth succeeds at the exact quota but not one byte beyond",
              rejected and store.status()["used_bytes"] == 1700
              and Path(active["path"]).stat().st_size == 1700)
        writer.close()
        store.finish(active["id"], 305, 5)
        store.set_limits(4096 / 1e9, 0)
        newer = completed("a", 400, 500)
        pending = store.begin("d", "d", 500, "h264", 1920, 1080)
        pending_writer = store.open_writer(pending["id"])
        writers.append(pending_writer)
        unlink = store._unlink_locked

        def locked(clip_id, compatible=False):
            if clip_id == active["id"] and not compatible:
                raise PermissionError("fixture lock")
            unlink(clip_id, compatible)

        with patch.object(store, "_unlink_locked", side_effect=locked):
            store.set_limits(600 / 1e9, 0)
            try:
                pending_writer.write(b"!")
                rejected = False
            except QuotaExceeded:
                rejected = True
            check("failed video unlink remains charged and blocks unauthorized growth",
                  rejected and store.get(active["id"]) is not None
                  and store.get(newer["id"]) is None and store.status()["used_bytes"] == 1700
                  and bool(store.status()["errors"]))
        store.enforce()
        check("later video retention retries failed deletion before releasing bytes",
              store.status()["used_bytes"] == 0 and not Path(active["path"]).exists())
        store.set_limits(4096 / 1e9, 1000 / 1e9)
        free = [1100]
        with patch.object(recording_module.shutil, "disk_usage",
                          side_effect=lambda _: SimpleNamespace(free=free[0])):
            pending_writer.write(b"v" * 100)
            free[0] -= 100
            try:
                pending_writer.write(b"!")
                rejected = False
            except QuotaExceeded:
                rejected = True
            check("video writes respect the free-disk reserve at the byte boundary",
                  rejected and Path(pending["path"]).stat().st_size == 100)
        pending_writer.close()
        store.abort(pending["id"])
        store.set_limits(4096 / 1e9, 0)
        orphan = directory / ("f" * 32 + ".mp4")
        orphan.write_bytes(b"unknown video" * 10)
        unrelated = directory / "user-video.mp4"
        unrelated.write_bytes(b"keep")
        store.enforce()
        check("unindexed UUID video is charged without deleting unrelated files",
              store.status()["orphan_bytes"] == orphan.stat().st_size
              and store.status()["used_bytes"] == orphan.stat().st_size and unrelated.read_bytes() == b"keep")
        from datetime import UTC, datetime
        midnight = datetime(2026, 3, 8, 4, 59, 58, tzinfo=UTC).timestamp()
        completed("civil", midnight, 100)
        check("recorded dates include both browser-local days across midnight",
              store.days("civil", timezone="America/New_York") == ["2026-03-07", "2026-03-08"]
              and store.days("civil", timezone="UTC") == ["2026-03-08"])
        last = completed("a", 600, 100)
        with store.lease(last["id"]) as leased:
            store.close()
            check("an open playback lease remains readable through store shutdown",
                  leased.read_bytes() == b"x" * 100)
    finally:
        for writer in writers:
            writer.close()
        store.close()


def check_recording_timeline(scratch: Path) -> None:
    """Saved coverage, sampled labels and legacy footage have distinct semantics."""
    print("\nRecording modes and timeline classification")
    from copy import deepcopy
    from unittest.mock import patch

    from tapo.config import normalize_config, recording_mode
    from tapo.recordings_store import RecordingStore
    from tapo.web.recordings import RecordingsAPI
    legacy = [{"id": "missing"}, {"id": "on", "recording": True},
              {"id": "off", "recording": False}, {"id": "always", "recording": "always"}]
    normalized = normalize_config({"cameras": deepcopy(legacy)})
    check("legacy camera booleans migrate without enabling or losing old opt-outs",
          [recording_mode(camera) for camera in normalized["cameras"]]
          == ["motion", "motion", "off", "always"])
    root = scratch / "timeline-modes"
    database = scratch / "timeline-modes.db"
    config = {"recording": True, "recording_reserve_gb": 0, "recording_max_gb": 1,
              "review_enabled": False, "cameras": [
                  {"id": "fixture", "recording": "always", "beep": False,
                   "alerts": {"motion": False, "person": False, "pet": False}}]}
    store = RecordingStore(config, directory=root, database=database)
    base = time.time() - 600
    try:
        def saved(start, end, annotated=True, camera="fixture"):
            clip = store.begin(camera, camera, start, "h264", 16, 16, annotated=annotated)
            with store.open_writer(clip["id"]) as writer:
                writer.write(b"indexed-media-fixture")
            store.finish(clip["id"], end, end - start)
            return clip["id"]
        first = saved(base, base + 10)
        second = saved(base + 10, base + 20)
        third = saved(base + 25, base + 35)
        saved(base + 40, base + 50, annotated=False)
        store.record_events("fixture", [
            {"kind": "motion", "start": base + 2, "end": base + 33},
            {"kind": "person", "start": base + 4, "end": base + 12},
            {"kind": "pet", "start": base + 6, "end": base + 8},
            {"kind": "person", "start": base + 42, "end": base + 48}])
        data = store.timeline_data("fixture", base, base + 60)
        def spans(snapshot):
            return [(round(s["start"] - base, 4), round(s["end"] - base, 4),
                     s["kind"], s["classified"]) for s in snapshot["segments"]]
        expected = [(0, 2, "none", True), (2, 4, "motion", True),
                    (4, 6, "person", True), (6, 8, "pet", True),
                    (8, 12, "person", True), (12, 20, "motion", True),
                    (25, 33, "motion", True), (33, 35, "none", True),
                    (40, 50, "none", False)]
        check("timeline resolves pet over person over motion and leaves quiet/gaps/legacy honest",
              spans(data) == expected, str(spans(data)))
        event_spans = [(round(e["start"] - base, 4), round(e["end"] - base, 4),
                        e["kind"], e["clips"]) for e in data["events"]]
        check("real events span rotated clips but never unsaved gaps",
              event_spans == [(2, 4, "motion", [first]), (4, 6, "person", [first]),
                              (6, 8, "pet", [first]), (8, 12, "person", [first, second]),
                              (12, 20, "motion", [second]), (25, 33, "motion", [third])])
        clipped = store.timeline_data("fixture", base + 7, base + 27)
        check("timeline query bounds clip labels without changing video metadata",
              spans(clipped) == [(7, 8, "pet", True), (8, 12, "person", True),
                                 (12, 20, "motion", True), (25, 27, "motion", True)]
              and clipped["clips"][0]["start"] == base)
        # A bridge arriving late must merge all the overlapping intervals of its kind.
        saved(base + 100, base + 120, camera="late")
        for start, end in ((108, 110), (100, 104), (103, 109), (110, 112), (102, 103)):
            store.record_events("late", [{"kind": "motion", "start": base + start, "end": base + end}])
        late = store.timeline_data("late", base + 100, base + 120)
        check("out-of-order sampled observations coalesce into one genuine event",
              [(e["start"], e["end"], e["kind"]) for e in late["events"]]
              == [(base + 100, base + 112, "motion")])
        api = RecordingsAPI(store, config)
        try:
            _, _, body = api.timeline({"camera": ["fixture"], "start": [str(base)],
                                       "end": [str(base + 60)], "timezone": ["UTC"]})
            response = json.loads(body)
            config["recording"] = False
            check("global Off preserves footage/labels while reporting camera choices honestly",
                  api.settings()["enabled"] is False
                  and api.settings()["camera_modes"]["fixture"] == "always"
                  and api.settings()["camera_modes"]["late"] == "off"
                  and spans(response) == expected)
        finally:
            api.close()
        store.close()
        store = RecordingStore(config, directory=root, database=database)
        check("saved event colors survive ordinary database restart",
              spans(store.timeline_data("fixture", base, base + 60)) == expected)
        # Annotation-only history without footage expires independently of quota pressure.
        with patch("tapo.recordings_store.time.time", return_value=base + 1000):
            store.record_events("pending", [{"kind": "pet", "start": base + 999, "end": base + 1001}])
        with patch("tapo.recordings_store.time.time", return_value=base + 1100):
            store.enforce()
        check("pending annotations cannot create footage or survive indefinitely without it",
              store.timeline_data("pending", base, base + 1200)["segments"] == []
              and store.db.execute("SELECT 1 FROM recording_events WHERE camera='pending'").fetchone() is None)
        store.set_limits(1e-9, 0)
        check("retention removes obsolete coverage and its historical classifications",
              store.timeline_data("fixture", base, base + 60)["segments"] == []
              and store.db.execute("SELECT 1 FROM recording_events WHERE camera='fixture'").fetchone() is None)
    finally:
        store.close()


def check_recording_observations(scratch: Path) -> None:
    """Timeline classes come from inference confidence, not notification eligibility."""
    print("\nRecording detection annotations")
    from unittest.mock import patch

    import numpy as np

    import tapo.detect.runner as module
    from tapo.capture import Registry
    from tapo.recording import VideoRecorder
    from tapo.recordings_store import RecordingStore
    from tapo.viewer import Viewer
    camera = {"id": "labels", "recording": "always", "collect": False, "beep": False,
              "alerts": {"motion": False, "person": False, "pet": False,
                         "scores": {"person": 0.8, "dog": 0.6, "cat": 0.7}}}
    config = {"cameras": [camera], "recording": True, "review_enabled": False,
              "recording_max_gb": 1, "recording_reserve_gb": 0}
    store = RecordingStore(config, directory=scratch / "labels-media",
                           database=scratch / "labels.db")
    base = time.time() - 1
    rings = []
    policy = Alerts(config, ring=lambda volume: rings.append(volume))
    def annotate(cam, kind, start, end):
        store.record_events(cam["id"], [{"kind": kind, "start": start, "end": end}])
    publisher = Viewer.__new__(Viewer)
    publisher.recording_lock = threading.RLock()
    publisher.stopping = threading.Event()
    publisher.alerts = policy
    publisher.video_recorder = VideoRecorder(config, Registry(config), store)
    def observe(cam, found, when, validity):
        with patch.object(publisher.video_recorder, "observe", side_effect=annotate):
            publisher._record_objects(cam, found, when, validity)
    try:
        clip = store.begin("labels", "labels", base, "h264", 16, 16, annotated=True)
        with store.open_writer(clip["id"]) as writer:
            writer.write(b"indexed-media-fixture")
        store.finish(clip["id"], base + 10, 10)
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        registry = FakeRegistry({"labels": [(image, 1, 1000.0, 0),
                                            (image, 2, 1004.0, 0),
                                            (image, 3, 1007.0, 0)]})
        runner = module.DetectorRunner(config, registry, alerts=policy, observe=observe)
        class FixtureModel:
            name = "fixture"
            loaded = True
            error = ""
            input_size: tuple[int, int] = (416, 416)

            def load(self) -> bool:
                return self.loaded

            def run(self, tensor: NDArray[np.float32]) -> NDArray[np.float32]:
                return raw_anchors(self.input_size, [])

            def status(self) -> dict:
                return {"model": self.name, "loaded": self.loaded, "error": self.error}

        runner.model = FixtureModel()
        cases = [
            (1, 1000.0, [{"class": "person", "score": 0.75, "box": [10, 10, 80, 80]},
                         {"class": "dog", "score": 0.5, "box": [100, 100, 40, 40]},
                         {"class": "cat", "score": 0.9, "box": [200, 100, 40, 40]}]),
            (5, 1004.0, [{"class": "person", "score": 0.9, "box": [10, 10, 80, 80]}]),
            (8, 1007.0, [{"class": "dog", "score": 0.8, "box": [100, 100, 40, 40]}]),
        ]
        for when, mono, found in cases:
            with patch.object(module, "preprocess", return_value=(None, 1.0)), \
                    patch.object(module, "decode", return_value=found), \
                    patch.object(module.time, "time", return_value=base + when), \
                    patch.object(module.time, "monotonic", return_value=mono):
                runner._look(camera)
        events = store.timeline_data("labels", base, base + 10)["events"]
        check("cat/dog/person timeline labels honor thresholds even with Review and all alerts off",
              [(round(e["start"] - base, 4), round(e["end"] - base, 4), e["kind"])
               for e in events] == [(1, 3, "pet"), (5, 7, "person"), (8, 10, "pet")]
              and rings == [] and runner.store is None)
    finally:
        store.close()
