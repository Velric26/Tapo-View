"""What counts as movement, and the events it opens."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

from tapo.alerts import Alerts
from tapo.collector import Collector
from tapo.config import records
from tapo.detect.runner import DetectorRunner
from tapo.imaging import classify_scene
from tapo.motion import changed_frame, motion_blob, small_frame, thumbnail_jpeg
from tapo.store import Store
from tests.common import FakeRegistry, check, patch_globals, raw_anchors, stored

if TYPE_CHECKING:


    from tapo.detect.model import DetectionModel
    from tapo.detect.runner import PredictionStore

def check_motion() -> None:
    print("\nMotion and lighting")
    import numpy as np
    calm = np.full((360, 640, 3), 100, dtype=np.uint8)
    subject = calm.copy()
    subject[160:200, 300:320] = 220                     # a small, high-contrast subject
    exposure = np.full_like(calm, 103)                  # the whole frame a touch brighter

    coverage, box = motion_blob(small_frame(subject), small_frame(calm))
    check("a small subject is motion", coverage > 0.0 and box is not None, f"coverage={coverage}")
    check("an exposure drift is not motion", motion_blob(small_frame(exposure), small_frame(calm))[0] == 0.0)
    check("identical frames are not motion", motion_blob(small_frame(calm), small_frame(calm))[0] == 0.0)
    check("a moved subject counts as changed",
          changed_frame(small_frame(subject), small_frame(calm)) is True)
    check("an unchanged frame does not", changed_frame(small_frame(calm), small_frame(calm)) is False)
    check("neutral grey at noon is called ir",
          classify_scene(calm, day_hours=(0, 24))[0] == "ir")
    check("a thumbnail encodes", bool(thumbnail_jpeg(small_frame(calm))))


def check_day_window(scratch: Path) -> None:
    """Day or lamplight is decided by the clock, also across midnight."""
    print("\nDay window")
    import numpy as np

    hour = time.localtime().tm_hour
    # A window that ends before it starts, and encloses the current hour: the night
    # side of midnight. Swapping the ends instead of wrapping turns this into lights.
    wrapping = ((hour - 1) % 24, (hour - 2) % 24)
    coloured = np.full((60, 80, 3), 0, dtype=np.uint8)
    coloured[..., 2] = 200                                  # saturated: not IR
    check("a day window that crosses midnight still contains the hour it covers",
          classify_scene(coloured, wrapping)[0] == "day",
          f"window {wrapping}, hour {hour}, got {classify_scene(coloured, wrapping)[0]}")
    check("and a window that does not cross midnight is unchanged",
          classify_scene(coloured, (hour, (hour + 1) % 24))[0] == "day",
          f"hour {hour}")

    # Patched paths, because a Collector owns a Store and that Store would otherwise
    # be the live one - the harness promise this file makes at the top.
    restore_collector = patch_globals(EVENTS_DB=scratch / "day.db", EVENTS_DIR=scratch / "day-events")
    configured = None
    try:
        configured = Collector({"review_enabled": True, "cameras": [], "collect": False, "detect": False, "day_hours": [3, 4],
                                "store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0},
                               FakeRegistry({}))
        check("the collector uses the configured day window, not only the default",
              tuple(configured.day_hours) == (3, 4), str(configured.day_hours))
        assert configured.store is not None, "review-enabled collector must own a store"
    finally:
        try:
            if configured is not None and configured.store is not None:
                configured.store.close()
        finally:
            restore_collector()


def check_collector_floor(scratch: Path) -> None:
    """A camera's own motion floor decides what opens an event on that camera.

    The floor exists because one camera can watch a street. This drives the real
    trigger path with a blob of a known size: the same 4% of the frame must open
    an event on a camera using the global floor and be counted and ignored on one
    that asked for a stricter one.
    """
    print("\nCollection floors")
    import numpy as np
    restore = patch_globals(EVENTS_DIR=scratch / "floor-events", EVENTS_DB=scratch / "floor-events.db",
                            LOG_PATH=scratch / "floor.log")
    collector = None
    try:
        def frames_for(percent: float):
            # 160x90 is a quarter scale of the picture, and motion_blob wants one
            # blob of at least 40 pixels, so a square of the right area painted at
            # four times the size lands as a blob of roughly that share.
            side = int(round((percent / 100.0 * 160 * 90) ** 0.5)) * 4
            baseline = np.zeros((360, 640, 3), dtype=np.uint8)
            moved = baseline.copy()
            moved[20:20 + side, 20:20 + side] = 255
            return [(baseline, 0, time.time(), 0), (moved, 1, time.time(), 0)]

        cameras = [{"id": "plain"}, {"id": "street", "min_motion": 8}]
        registry = FakeRegistry({camera["id"]: frames_for(4.0) for camera in cameras})
        collector = Collector({"review_enabled": True, "cameras": cameras, "collect_min_motion": 1.5, "collect_fps": 3,
                               "store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0},
                              registry)
        check("a camera without its own floor keeps the global one",
              collector._floor_for({"id": "plain"}) == 0.015)
        check("a camera with one gets it", collector._floor_for({"id": "street", "min_motion": 8}) == 0.08)
        check("and a floor that is not a number falls back to the global",
              collector._floor_for({"id": "typo", "min_motion": "eight"}) == 0.015)

        for _ in range(2):                          # one frame to establish, one to compare
            for camera in cameras:
                collector._tick(camera)

        plain = collector.state["plain"]["event"]
        check("4% of the frame opens an event under the global floor", plain is not None)
        check("and the event records the motion that opened it",
              plain is not None and 0.02 <= plain["motion"] <= 0.06,
              str(plain and round(plain["motion"], 4)))
        check("the same 4% opens nothing on the stricter camera",
              collector.state["street"]["event"] is None)
        check("and is counted as motion that was seen and ignored",
              collector.state["street"]["small_motion"] == 1,
              str(collector.state["street"]["small_motion"]))
        check("the floor each camera is using is reported",
              collector.status()["cameras"]["plain"]["min_motion"] == 1.5
              and collector.status()["cameras"]["street"]["min_motion"] == 8.0)

        # An open event raises the detector's cadence for that camera only, which
        # is the measured fix for the live detector missing most person events.
        runner = DetectorRunner({"cameras": [], "detect_fps": 1.0, "detect_event_fps": 3.0},
                                FakeRegistry({}), busy=collector.busy)
        check("a camera with an event open is marked busy", collector.busy("plain") is True)
        check("and one without is not", collector.busy("street") is False)
        check("a busy camera is looked at three times as often",
              abs(runner._gap_for("plain") - 1 / 3) < 1e-9, str(runner._gap_for("plain")))
        check("an idle one keeps the timer's rate",
              abs(runner._gap_for("street") - 1.0) < 1e-9, str(runner._gap_for("street")))
        check("motion raises the rate, it cannot become the only reason to look",
              DetectorRunner({"cameras": [], "detect_fps": 0.5, "detect_event_fps": 0.1},
                             FakeRegistry({})).event_fps == 0.5)
    finally:
        if collector is not None:
            stored(collector).close()
        restore()


def check_collector_context(scratch: Path) -> None:
    """Lead-in context is the frames just before the trigger, and nothing older.

    One card in the store began 2 h 18 m before its own pictures: the collector had
    not ticked in between, so the frame still sitting in its ring was written as
    context and the event was filed under a time nothing in it happened. The time is
    what the review queue sorts on, so a ring that old is dropped rather than kept.
    """
    print("\nLead-in context")
    import numpy as np
    restore = patch_globals(EVENTS_DIR=scratch / "context-events",
                            EVENTS_DB=scratch / "context-events.db",
                            LOG_PATH=scratch / "context.log")
    collector = None
    try:
        def camera_with(frames):
            camera = {"id": "plain"}
            built = Collector({"review_enabled": True, "cameras": [camera], "collect_min_motion": 1.5, "collect_fps": 3,
                               "store_max_gb": 20, "store_max_age_days": 14,
                               "store_reserve_gb": 0},
                              FakeRegistry({"plain": frames}))
            return camera, built

        def pair(second_offset=0):
            baseline = np.zeros((360, 640, 3), dtype=np.uint8)
            moved = baseline.copy()
            moved[20:20 + 96, 20:20 + 96] = 255
            other = moved.copy()
            other[200:200 + 32, 200:200 + 32] = 255
            return [(baseline, 0, time.time(), 0),
                    ((other if second_offset else moved), 1, time.time(), 0)]

        # The ordinary case: two ticks a moment apart, and the event is led in by
        # the frame that came before the trigger.
        camera, collector = camera_with(pair())
        collector._tick(camera)
        before = time.time()
        collector._tick(camera)
        event = collector.state["plain"]["event"]
        check("an event opens on motion", event is not None)
        check("and is led in by the frame before the trigger",
              event is not None and event["frames"] == 2 and event["started"] <= before,
              str(event and (event["frames"], round(before - event["started"], 2))))
        stored(collector).close()

        # The stalled case: the tick before this one was ten minutes ago, so what is
        # in the ring is not context and must not become the event's start time.
        camera, collector = camera_with(pair(second_offset=1))
        collector._tick(camera)
        collector.state["plain"]["last_tick"] = time.time() - 600
        before = time.time()
        collector._tick(camera)
        stalled = collector.state["plain"]["event"]
        check("a tick after a long gap still opens the event", stalled is not None)
        check("and does not lead in with a frame from the gap",
              stalled is not None and stalled["frames"] == 1,
              str(stalled and stalled["frames"]))
        check("nor file it under the time the gap began",
              stalled is not None and abs(stalled["started"] - before) < 2.0,
              str(stalled and round(before - stalled["started"], 1)))
        # A deliberately slow collect_fps is a normal interval, not an interruption:
        # the guard has to know the configured rate or it throws the lead-in away on
        # every tick.
        slow_camera = {"id": "slow"}
        collector = Collector({"review_enabled": True, "cameras": [slow_camera], "collect_min_motion": 1.5,
                               "collect_fps": 0.5, "store_max_gb": 20, "store_max_age_days": 14,
                               "store_reserve_gb": 0}, FakeRegistry({"slow": pair(second_offset=1)}))
        collector._tick(slow_camera)
        collector.state["slow"]["last_tick"] = time.time() - 3.0     # one interval at 0.5 fps
        before = time.time()
        collector._tick(slow_camera)
        slowed = collector.state["slow"]["event"]
        check("a normal interval at a slow collect_fps keeps the lead-in",
              slowed is not None and slowed["frames"] == 2,
              str(slowed and slowed["frames"]))
        stored(collector).close()
    finally:
        if collector is not None:
            stored(collector).close()
        restore()


def check_unrecorded_camera(scratch: Path) -> None:
    """A camera can be watched without being recorded.

    `"collect": false` in one camera's entry is what a test source needs: the
    collector writes none of its events, frames, audit windows or predictions,
    while the live view keeps working - because looking is not recording, and
    the boxes come from the look. It is still watched for *movement*, because a
    motion alert is raised by an event opening and a camera that keeps no events
    could otherwise never raise one: its motion switch would be a promise
    nothing could keep. Before this, keeping one camera out of the review queue
    meant either stopping collection for every camera or deleting the camera.
    """
    print("\nA camera that is watched but not recorded")
    from types import SimpleNamespace

    import numpy as np
    restore = patch_globals(EVENTS_DIR=scratch / "silent-events",
                            EVENTS_DB=scratch / "silent-events.db",
                            LOG_PATH=scratch / "silent.log")
    collector = None
    try:
        check("a camera with no collect key is recorded", records({"id": "plain"}) is True)
        check("one that opts out is not", records({"id": "test", "collect": False}) is False)
        check("and an empty value means the default rather than off",
              records({"id": "test", "collect": ""}) is True)

        cameras = [{"id": "kept"}, {"id": "test", "collect": False}]
        collector = Collector({"review_enabled": True, "cameras": cameras, "collect_fps": 3, "store_max_gb": 20,
                               "store_max_age_days": 14, "store_reserve_gb": 0},
                              FakeRegistry({}))
        check("the collector records nothing for the opted-out camera",
              [camera["id"] for camera in collector.cameras] == ["kept"],
              str([camera["id"] for camera in collector.cameras]))
        check("but still watches it for movement",
              [camera["id"] for camera in collector.watched] == ["test"],
              str([camera["id"] for camera in collector.watched]))
        check("so the status page can say which cameras are being watched but not kept",
              collector.status()["cameras"]["test"]["recording"] is False
              and collector.status()["cameras"]["kept"]["recording"] is True,
              str(collector.status()["cameras"]))

        # The point of watching it: movement raises the alert. What it must never do
        # is write - the whole reason this camera was excluded.
        rang: list[tuple] = []

        class _Alerts:
            enabled = True

            def settings(self, camera):
                return camera["alerts"]

            def motion(self, camera, at=None):
                rang.append((camera["id"], at))
                return True

        def frames_for(bright: bool):
            baseline = np.zeros((360, 640, 3), dtype=np.uint8)
            moved = baseline.copy()
            moved[20:20 + 96, 20:20 + 96] = 255
            lit = np.full((360, 640, 3), 200, dtype=np.uint8)
            return [(baseline, 0, time.time(), 0),
                    (lit if bright else moved, 1, time.time(), 0)]

        motion_only = Collector({"cameras": [{"id": "test", "collect": False,
                                              "alerts": {"motion": True}}],
                                 "review_enabled": True, "collect_min_motion": 1.5, "collect_fps": 3,
                                 "store_max_gb": 20, "store_max_age_days": 14,
                                 "store_reserve_gb": 0},
                                FakeRegistry({"test": frames_for(False)}),
                                alerts=_Alerts())
        camera = motion_only.cameras[0] if motion_only.cameras else motion_only.watched[0]
        motion_only._tick(camera)
        motion_only._tick(camera)
        check("movement on an unrecorded camera rings its motion alert",
              [entry[0] for entry in rang] == ["test"], str(rang))
        check("and writes no event, no frame and no audit window",
              stored(motion_only).totals()["events"] == 0
              and stored(motion_only).totals()["frames"] == 0,
              str(stored(motion_only).totals()))
        check("and the status page counts it as a camera it is watching",
              motion_only.status()["cameras"]["test"]["events"] == 0,
              str(motion_only.status()["cameras"]["test"]))
        stored(motion_only).close()

        # A light switching is not a subject, on this path too.
        rang.clear()
        lit_only = Collector({"cameras": [{"id": "test", "collect": False,
                                             "alerts": {"motion": True}}],
                              "review_enabled": True, "collect_min_motion": 1.5, "collect_fps": 3,
                              "store_max_gb": 20, "store_max_age_days": 14,
                              "store_reserve_gb": 0},
                             FakeRegistry({"test": frames_for(True)}),
                             alerts=_Alerts())
        lit_only._tick(lit_only.watched[0])
        lit_only._tick(lit_only.watched[0])
        check("a lighting change rings nothing on an unrecorded camera either",
              rang == [], str(rang))
        stored(lit_only).close()

        # The other place a camera is written down: a look becomes a prediction row.
        # The look has to keep happening - the live overlay and the alerts read it -
        # and nothing may be stored.
        class _StubModel:
            name = "stub"
            loaded = True
            error = ""
            input_size = (416, 416)

            def run(self, tensor):
                return raw_anchors((416, 416), [(10 * (416 // 8) + 10, (40.0, 20.0), 0.9)])

            def status(self):
                return {"model": self.name, "loaded": True, "error": "", "inferences": 1,
                        "milliseconds_per_inference": 0.0, "path": ""}

        frame = np.full((360, 640, 3), 40, dtype=np.uint8)
        written: list[str] = []
        runner = DetectorRunner({"review_enabled": True, "cameras": cameras, "detect_fps": 1},
                                FakeRegistry({"kept": [(frame, 1, time.time(), 0)],
                                              "test": [(frame, 1, time.time(), 0)]}))
        runner.model = cast("DetectionModel", _StubModel())
        runner.store = cast("PredictionStore", SimpleNamespace(add_predictions=lambda camera, when, shape, boxes,
                                                          model="": written.append(camera),
                                       record_observation=lambda *args, **kwargs: None))
        for camera in cameras:
            runner._look(camera)
        check("its look still happens, so the overlay keeps its boxes",
              runner.status()["cameras"]["test"]["boxes"] == 1,
              str(runner.status()["cameras"]["test"]))
        check("and none of its looks are written down", written == ["kept"], str(written))
    finally:
        if collector is not None:
            stored(collector).close()
        restore()


def check_collector_demand(scratch: Path) -> None:
    """Idle cameras do no image work; policy resumes with fresh motion context."""
    print("\nDemand-driven camera motion")
    from collections import Counter
    from types import SimpleNamespace

    import numpy as np

    from tapo.collector import Collector

    restore = patch_globals(EVENTS_DIR=scratch / "demand-events",
                            EVENTS_DB=scratch / "demand-events.db",
                            LOG_PATH=scratch / "demand.log")
    collectors = []
    try:
        still = np.zeros((360, 640, 3), dtype=np.uint8)
        moved = still.copy()
        moved[20:116, 20:116] = 255

        def frames():
            return [(still, 0, time.monotonic(), 0),
                    (moved, 1, time.monotonic(), 0)]

        class LeasedRegistry(FakeRegistry):
            def __init__(self, by_camera):
                super().__init__(by_camera)
                self.acquired = Counter()
                self.released = Counter()
                # A different consumer already owns each camera's capture.
                self.references = {id(capture): 1 for capture in self.by_camera.values()}

            def acquire(self, camera_id, lane):
                capture = super().acquire(camera_id, lane)
                if capture is not None:
                    self.acquired[(camera_id, lane)] += 1
                    self.references[id(capture)] += 1
                return capture

            def release(self, capture):
                self.released[id(capture)] += 1
                self.references[id(capture)] -= 1

        cameras = [{"id": "off", "collect": False, "recording": "off"},
                   {"id": "motion", "collect": False, "recording": "motion"},
                   {"id": "always", "collect": False, "recording": "always"},
                   {"id": "notice", "collect": False, "recording": "off", "beep": False,
                    "alerts": {"motion": True}},
                   {"id": "quiet", "collect": False, "recording": "off", "beep": True,
                    "alerts": {"motion": False}}]
        config = {"cameras": cameras, "recording": True, "detect": False,
                  "collect_fps": 3, "collect_min_motion": 1.5}
        notifications, sounds, motion, spans = [], [], [], []
        alerts = Alerts(config, enabled=False, ring=sounds.append,
                        notify=lambda camera, kind, score, at: notifications.append(camera["id"]))
        recorder = SimpleNamespace(
            motion_active=lambda camera_id: False,
            motion=lambda camera, at: motion.append(camera["id"]),
            observe=lambda camera, kind, start, end: spans.append((camera["id"], kind, start, end)))
        registry = LeasedRegistry({camera["id"]: frames() for camera in cameras})
        collector = Collector(config, registry, alerts=alerts, recording=recorder, evidence=False)
        collectors.append(collector)
        for camera in cameras:
            collector._tick(camera)
        check("idle cameras acquire no lane, consume no frame and allocate no motion state",
              set(collector.state) == {"motion", "always"}
              and set(registry.acquired) == {("motion", "lo"), ("always", "lo")}
              and all(len(registry.by_camera[key].frames) == 2 for key in ("off", "notice", "quiet")))
        check("native recording does not invent motion on its first sample", not motion and not spans)
        for camera in cameras:
            collector._tick(camera)
        check("Recognition off retains motion recording and Always timeline movement",
              motion == ["motion", "always"]
              and [span[:2] for span in spans] == [("motion", "motion"), ("always", "motion")]
              and all(end > start for _, _, start, end in spans) and not notifications)

        config["recording"] = False
        collector.reconcile()
        collector.reconcile()
        check("disabling the last consumer drops only Collector leases and image context",
              not collector.lanes and all(count == 1 for count in registry.references.values())
              and all(state["prev"] is None and not state["ring"] and state["last_event"] is None
                      and state["seen_seq"] == -1 for state in collector.state.values()))
        check("idle status reflects actual work rather than saved motion preferences",
              collector.status()["motion_enabled"] is False)
        alerts.set_enabled(True)
        collector.reconcile()
        collector._tick(cameras[3])
        collector._tick(cameras[3])
        collector._tick(cameras[4])
        check("a muted bell still permits visual motion notices without JPEGs or video",
              notifications == ["notice"] and not sounds
              and ("notice", "lo") in collector.lanes and ("quiet", "lo") not in collector.lanes)
        alerts.set_enabled(False)
        collector.reconcile()
        check("pausing notification-only work releases its lane without touching other owners",
              not collector.lanes and all(count == 1 for count in registry.references.values()))

        config["recording"] = True
        for key in ("motion", "always"):
            registry.by_camera[key].frames[:] = [
                (moved, 1, time.monotonic(), 0), (still, 2, time.monotonic(), 0)]
        before = len(spans)
        for camera in cameras[1:3]:
            collector._tick(camera)
        check("resumed cameras accept reused sequences as new baselines, not stale motion",
              len(spans) == before and all(collector.state[key]["prev"] is not None
                                          for key in ("motion", "always")))
        for camera in cameras[1:3]:
            collector._tick(camera)
        check("fresh movement after resume reaches both native recording modes",
              len(spans) == before + 2)
        cameras[1]["recording"] = "off"
        collector.reconcile()
        check("one camera's policy change releases no other camera's Collector lease",
              ("motion", "lo") not in collector.lanes and ("always", "lo") in collector.lanes
              and registry.references[id(registry.by_camera["motion"])] == 1
              and registry.references[id(registry.by_camera["always"])] == 2)

        camera: dict = {"id": "evidence"}
        evidence_registry = LeasedRegistry({"evidence": frames()})
        evidence = Collector({"cameras": [camera], "review_enabled": True, "collect_fps": 3,
                              "collect_hd": "always", "collect_hd_fps": 0, "audit": True,
                              "store_max_gb": 20, "store_reserve_gb": 0},
                             evidence_registry)
        collectors.append(evidence)
        assert evidence.store is not None
        evidence._tick(camera)
        evidence.state["evidence"]["audit_next"] = time.time() - 1
        evidence._tick(camera)
        state = evidence.state["evidence"]
        event_id, audit_id = state["event"]["id"], state["audit"]["id"]
        evidence._lane(camera, "hi", hold=True)
        camera["collect"] = False
        evidence.reconcile()
        check("suspending evidence closes motion and audit rows without closing their shared store",
              (event_row := evidence.store.event(event_id)) is not None and event_row["ended"] is not None
              and (audit_row := evidence.store.event(audit_id)) is not None and audit_row["ended"] is not None
              and evidence.store.totals()["events"] == 2
              and state["event"] is None and state["audit"] is None
              and state["last_event"] is None and state["prev"] is None
              and not state["ring"] and not evidence.lanes
              and all(count == 1 for count in evidence_registry.references.values()))
        camera["collect"] = True
        evidence_registry.by_camera["evidence"].frames[:] = [
            (moved, 1, time.monotonic(), 0), (still, 2, time.monotonic(), 0)]
        evidence._tick(camera)
        check("resuming evidence starts fresh pre-roll without reopening a stale event",
              state["event"] is None and len(state["ring"]) == 1
              and evidence.store.totals()["events"] == 2)
        evidence._tick(camera)
        check("fresh evidence movement opens a distinct event after policy resume",
              state["event"] is not None and state["event"]["id"] != event_id
              and evidence.store.totals()["events"] == 3)
        evidence.config.update(collect=False, recording=True)
        evidence.recording = recorder
        evidence.reconcile()
        frames_before = evidence.store.totals()["frames"]
        spans_before = len(spans)
        evidence_registry.by_camera["evidence"].frames[:] = [(moved, 3, time.monotonic(), 0)]
        evidence._tick(camera)
        check("disabling JPEG collection preserves native motion but writes no more evidence",
              state["event"] is None and not state["ring"] and state["last_event"] is None
              and ("evidence", "lo") in evidence.lanes and ("evidence", "hi") not in evidence.lanes
              and evidence.store.totals()["frames"] == frames_before
              and len(spans) == spans_before + 1)
        evidence.config["recording"] = False
        evidence.reconcile()
        check("disabling the final global consumer clears retained image context",
              not evidence.lanes and state["prev"] is None and not state["ring"]
              and all(count == 1 for count in evidence_registry.references.values()))

        class PublicationGate:
            def __init__(self):
                self.lock = threading.RLock()
                self.attempted = threading.Event()

            def __enter__(self):
                self.attempted.set()
                return self.lock.__enter__()

            def __exit__(self, *args):
                return self.lock.__exit__(*args)

        gate = PublicationGate()
        pending_camera = {"id": "pending", "recording": "motion", "collect": False}
        pending_config = {"cameras": [pending_camera], "recording": True}
        pending_registry = LeasedRegistry({"pending": frames()})
        pending = Collector(pending_config, pending_registry, recording=recorder,
                            evidence=False, activity_lock=gate)
        collectors.append(pending)
        with gate.lock:
            worker = threading.Thread(target=pending._tick, args=(pending_camera,), daemon=True)
            worker.start()
            attempted = gate.attempted.wait(2)
            untouched = not pending_registry.acquired
            pending_config["recording"] = False
        worker.join(timeout=2)
        check("ticks wait for policy publication and observe the committed no-work state",
              attempted and untouched and not worker.is_alive()
              and not pending_registry.acquired and not pending.state)
    finally:
        for collector in collectors:
            collector.stop()
        restore()


def check_collector_audit(scratch: Path) -> None:
    """Audit windows: taken on a clock, kept apart from motion, and not mergeable.

    The point of an audit is that nothing selected it, so the check that matters
    is that one appears without any motion at all - and that a motion event right
    after it still opens its own row rather than being folded into the sample.
    """
    print("\nAudit windows")
    import numpy as np
    restore = patch_globals(EVENTS_DIR=scratch / "audit-events", EVENTS_DB=scratch / "audit-events.db",
                            LOG_PATH=scratch / "audit.log")
    collector = None
    try:
        still = np.full((360, 640, 3), 40, dtype=np.uint8)
        moved = still.copy()
        moved[120:220, 240:360] = 255                     # a blob well over the global floor
        registry = FakeRegistry({"plain": [(still, 0, time.time(), 0), (still, 1, time.time(), 0),
                                           (still, 2, time.time(), 0), (moved, 3, time.time(), 0),
                                           (moved, 4, time.time(), 0)]})
        camera = {"id": "plain"}
        collector = Collector({"review_enabled": True, "cameras": [camera], "collect_min_motion": 1.5, "collect_fps": 3,
                               "audit": True, "audit_min_minutes": 240, "audit_max_minutes": 480,
                               "audit_seconds": 3,
                               "store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0},
                              registry)
        check("audits are on by default and report their interval",
              collector.audit is True and collector.status()["audit"]["every_minutes"] == [240.0, 480.0])
        check("the first tick schedules rather than samples",
              collector._tick(camera) is None and collector.state["plain"]["audit_next"] > 0)

        state = collector.state["plain"]
        state["audit_next"] = time.time() - 1            # due now
        collector._tick(camera)                           # nothing moved: the sample still starts
        sample = state["audit"]
        check("a window opens with no motion at all", sample is not None)
        check("and is one sample", state["audit_samples"] == 1)
        check("and schedules the next one out of the way",
              state["audit_next"] - time.time() > 200 * 60, str((state["audit_next"] - time.time()) / 60))
        check("a sample keeps its first frame whatever the dedup thinks", sample["frames"] == 1,
              str(sample["frames"]))

        sample["until"] = 0                               # close it now
        collector._tick(camera)
        check("the sample closes and stops being the open one", state["audit"] is None)

        store = Store({"store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0})
        rows = [dict(r) for r in store.db.execute("SELECT id, kind, frames, hd_frames, motion FROM events")]
        check("it is stored as an audit, not as motion",
              len(rows) == 1 and rows[0]["kind"] == "audit", str(rows))
        check("with frames but no HD stills", rows[0]["frames"] >= 1 and rows[0]["hd_frames"] == 0,
              str(rows[0]))
        check("and the motion it saw recorded rather than thrown away", rows[0]["motion"] == 0.0,
              str(rows[0]["motion"]))
        check("the two reasons are separable in the store",
              len(store.list_events(kind="audit")) == 1 and store.list_events(kind="motion") == [])
        check("and counted apart in the summary",
              store.review_summary()["audit"] == {"total": 1, "reviewed": 0, "person": 0}
              and store.review_summary()["total"] == 1)
        store.close()

        collector._tick(camera)                           # the blob arrives: a motion event of its own
        event = state["event"]
        check("a motion trigger after a sample opens its own event", event is not None
              and event["kind"] == "motion", str(event and event["kind"]))
        check("and is not merged into the sample", event is not None and event["id"] != rows[0]["id"])
        check("the sample is not the previous event for deduplication",
              state["last_event"] is None or state["last_event"].get("kind") == "motion")
    finally:
        if collector is not None:
            stored(collector).close()
        restore()
