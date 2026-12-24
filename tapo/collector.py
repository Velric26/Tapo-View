"""Turns a monitored lane into reviewable events, with repetition suppressed twice over."""

from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from collections import deque

from tapo.capture import FrameRegistry, FrameSource
from tapo.config import EVENTS_DIR, recording_mode, records, resolved_min_motion
from tapo.console import log
from tapo.constants import (
    AUDIT_MAX_MINUTES,
    AUDIT_MIN_MINUTES,
    AUDIT_SECONDS,
    COLLECT_FPS,
    COLLECT_HD_FPS,
    COLLECT_POST_SECONDS,
    COLLECT_PRE_SECONDS,
    CONTEXT_MAX_AGE,
    DAY_HOURS,
    DEDUP_MERGE_SECONDS,
    EVIDENCE_HD_QUALITY,
    EVIDENCE_LO_QUALITY,
    MOTION_SCENE_LUMA,
    MOTION_SCENE_SPAN,
    MOTION_SIZE,
)
from tapo.imaging import classify_scene
from tapo.motion import changed_frame, motion_blob, small_frame, thumbnail_jpeg
from tapo.store import Store


class Collector[CaptureT: FrameSource](threading.Thread):
    """Turns a monitored lane into reviewable events.

    Motion is per-pixel with a blob floor, so a distant animal registers while a
    slow exposure shift does not. Two kinds of repetition are then suppressed
    before anything reaches a review queue: a frame that looks like the frame
    already kept for that camera, and an event whose picture matches the event
    just before it on the same camera - that last one is what stops a still scene
    from being queued over and over as "something happened".
    """

    def __init__(self, config: dict, registry: FrameRegistry[CaptureT], alerts=None, *,
                 recording=None, evidence: bool = True, activity_lock=None):
        super().__init__(name="collector", daemon=True)
        self.registry = registry
        self.alerts = alerts          # rings the PC when a new event opens, if asked
        self.recording = recording
        self.config = config
        self.activity_lock = activity_lock if activity_lock is not None else threading.RLock()
        self.evidence = evidence and bool(config.get("review_enabled", False))
        configured = list(config.get("cameras", []))
        self.cameras = [camera for camera in configured if self._evidence_for(camera)]
        # Native video annotations and enabled motion notifications are independent
        # consumers. Keep the camera list, but acquire/decode only while one needs it.
        self.watched = [camera for camera in configured if not self._evidence_for(camera)]
        self.monitored = tuple(self.cameras + self.watched)
        if self.watched:
            log("collector: JPEG evidence off for "
                + ", ".join(str(camera.get("id")) for camera in self.watched))
        self.fps = max(0.5, float(config.get("collect_fps", COLLECT_FPS) or COLLECT_FPS))
        self.pre = max(0.0, float(config.get("collect_pre_seconds", COLLECT_PRE_SECONDS) or 0))
        self.gap = max(1.0, float(config.get("collect_post_seconds", COLLECT_POST_SECONDS)))
        self.audit = bool(config.get("audit", True))
        self.audit_seconds = max(0.5, float(config.get("audit_seconds", AUDIT_SECONDS) or AUDIT_SECONDS))
        self.audit_min = max(60.0, float(config.get("audit_min_minutes", AUDIT_MIN_MINUTES) or 0) * 60.0)
        self.audit_max = max(self.audit_min, float(config.get("audit_max_minutes", AUDIT_MAX_MINUTES) or 0) * 60.0)
        # The documented window, which nothing read: every event was classified
        # against the default regardless of what the config said.
        day_start, day_end = config.get("day_hours") or DAY_HOURS
        self.day_hours: tuple[int, int] = (day_start, day_end)
        self.hd_mode = str(config.get("collect_hd", "on_event") or "off")
        self.hd_fps = max(0.0, float(config.get("collect_hd_fps", COLLECT_HD_FPS) or 0))
        self.hd_width = int(config.get("collect_hd_width", 1920) or 0)
        self.store = Store(config) if self.evidence else None
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.lanes: dict[tuple[str, str], CaptureT] = {}
        self.state: dict[str, dict] = {}

    # -- lanes -------------------------------------------------------------- #

    def _lane(self, camera: dict, lane: str, hold: bool) -> CaptureT | None:
        camera_id = str(camera["id"])
        key = (camera_id, lane)
        with self.lock:
            held = self.lanes.get(key)
        if held is not None and not held.stopped.is_set() and self.registry.is_current(held):
            return held
        if held is not None:
            self.registry.release(held)             # retired by a rescan, or its reader died
            with self.lock:
                self.lanes.pop(key, None)
        if not hold:
            return None
        capture = self.registry.acquire(camera_id, lane)
        if capture is not None:
            with self.lock:
                self.lanes[key] = capture
            log(f"collector {camera_id}: holding {capture.label}")
        return capture

    def _release(self, camera_id: str, lane: str) -> None:
        with self.lock:
            capture = self.lanes.pop((camera_id, lane), None)
        if capture is not None:
            self.registry.release(capture)

    # -- loop --------------------------------------------------------------- #

    def run(self) -> None:
        if self.store is not None:
            recovered = self.store.recover_abandoned()
            if recovered:
                log(f"store: recovered {recovered} interrupted event(s)")
            self.store.enforce()
            log(f"collecting on: {len(self.cameras)} camera(s) at {self.fps:.0f} fps, "
                f"hd={self.hd_mode}, budget {self.store.max_bytes / 1e9:.0f} GB")
        if self.watched:
            log(f"collector: also watching {len(self.watched)} camera(s) "
                "without JPEG review evidence")
        tick = 1.0 / self.fps
        while not self.stopped.is_set():
            for camera in self.monitored:
                try:
                    self._tick(camera)
                except Exception as exc:            # one camera must not stop the rest
                    log(f"collector {camera.get('id')}: {exc!r}")
            if self.stopped.wait(tick):
                break
        for camera in self.monitored:
            now = time.time()
            self._close(str(camera["id"]), now)
            self._close_audit(str(camera["id"]), now)

    def _floor_for(self, camera: dict) -> float:
        """Read the current effective floor; runtime saves take effect next tick."""
        return resolved_min_motion(self.config, camera) / 100.0

    def _evidence_for(self, camera: dict) -> bool:
        return (self.evidence and bool(self.config.get("collect", True))
                and bool(self.config.get("review_enabled", False)) and records(camera))

    def _demand(self, camera: dict) -> tuple[bool, bool, bool]:
        """Current consumers, not saved preferences for an inactive master."""
        evidence = self._evidence_for(camera)
        native = (self.recording is not None and bool(self.config.get("recording", False))
                  and recording_mode(camera) != "off")
        notices = (self.alerts is not None and self.alerts.enabled
                   and bool(self.alerts.settings(camera)["motion"]))
        return evidence, native, notices

    def _sync_camera(self, camera: dict) -> bool:
        """Retire only our leases; leave a shared evidence store alive while idle."""
        camera_id = str(camera["id"])
        evidence, native, notices = self._demand(camera)
        needed = evidence or native or notices
        state = self.state.get(camera_id)
        if state is not None:
            if not evidence:
                now = time.time()
                self._close(camera_id, now)
                self._close_audit(camera_id, now)
                state["ring"].clear()
                state["last_event"] = None
                state["audit_next"] = 0.0
            if not needed:
                state["prev"] = None
                state["seen_seq"] = -1
                state["last_tick"] = 0.0
        if not evidence:
            self._release(camera_id, "hi")
        if not needed:
            self._release(camera_id, "lo")
        return needed

    def reconcile(self) -> None:
        """Apply policy under the same publication barrier as ticks and callers."""
        with self.activity_lock:
            for camera in self.monitored:
                self._sync_camera(camera)

    def _tick(self, camera: dict) -> None:
        with self.activity_lock:
            if not self.stopped.is_set() and self._sync_camera(camera):
                self._tick_camera(camera)

    def _tick_camera(self, camera: dict) -> None:
        camera_id = str(camera["id"])
        state = self.state.get(camera_id)
        if state is None:
            state = self.state[camera_id] = {
                "seen_seq": -1, "prev": None, "last_tick": 0.0,
                "ring": deque(maxlen=max(1, int(self.pre * self.fps))),
                "event": None, "last_event": None,
                "next_hd": 0.0, "events": 0, "repeats": 0, "hd_repeats": 0, "write_errors": 0,
                "small_motion": 0, "scene_changes": 0,
                "last_event_at": 0.0, "blocked_logged": False,
                "min_motion": self._floor_for(camera),
                "audit": None, "audit_next": 0.0, "audit_samples": 0,
            }
        state["min_motion"] = self._floor_for(camera)
        low = self._lane(camera, "lo", hold=True)
        if low is None:
            return
        frame = low.latest()
        if frame is None:
            return
        image, seq, frame_time, _generation = frame
        if seq == state["seen_seq"]:
            return                                  # the camera has not produced a new frame
        state["seen_seq"] = seq
        small = small_frame(image)
        previous = state["prev"]
        state["prev"] = small
        fraction, box = motion_blob(small, previous) if previous is not None else (0.0, None)
        now = time.time()
        # A gap this long means the tick before was too long ago for what is in the
        # ring to be context: the stream stalled, or the machine slept through it. An
        # event led in by a frame from minutes ago is filed under the wrong time, and
        # the time is what the review queue sorts on. The configured rate is in the
        # threshold because a deliberately slow `collect_fps` is a normal interval,
        # not an interruption.
        gap_limit = max(CONTEXT_MAX_AGE, 3.0 / self.fps)
        if state["last_tick"] and now - state["last_tick"] > gap_limit:
            state["ring"].clear()
        state["last_tick"] = now
        # Whether this tick was a lighting change is decided before anything else,
        # because both routes out of here need to know: an unrecorded camera alerts
        # on movement but not on a light switching, and a recorded one neither stores
        # an event nor rings.
        luma_shift = abs(float(small.mean()) - float(previous.mean())) if previous is not None else 0.0
        span = (box[2] * box[3]) / float(MOTION_SIZE[0] * MOTION_SIZE[1]) if box else 0.0
        lighting = span >= MOTION_SCENE_SPAN and luma_shift >= MOTION_SCENE_LUMA
        recording = self.recording
        if (recording is not None and self.config.get("recording", False)
                and recording_mode(camera) != "off" and not lighting and fraction > 0.0
                and (fraction >= state["min_motion"] or recording.motion_active(camera_id))):
            recording.motion(camera, now)           # independent of bells and review opt-outs
            captured = now - max(0.0, time.monotonic() - frame_time)
            recording.observe(camera, "motion", captured,
                              captured + min(2.5, max(0.25, 2.0 / self.fps)))
        if not self._evidence_for(camera):
            # No JPEG event, frame, thumbnail or audit window is written here.
            # Native video has already received motion independently of alerts.
            if lighting:
                state["scene_changes"] += 1
            elif fraction > 0.0 and fraction >= state["min_motion"]:
                if self.alerts is not None:
                    self.alerts.motion(camera, now)
                state["last_event_at"] = now
            elif fraction > 0.0:
                state["small_motion"] += 1
            return
        state["ring"].append((now, image, small))       # context for whatever comes next
        # Taken on the clock, before anything decides whether this tick was motion or
        # a lighting change: an audit that skipped those ticks would be sampled by
        # the very rules it exists to check.
        self._audit(camera, state, image, small, fraction, box, now)
        event = state["event"]
        if lighting:
            # The change spans the frame *and* its brightness moved: a light
            # switched, an IR-cut step, the camera moved. Not a subject.
            #
            # Calibrated against real footage. Requiring 85% of the *pixels* to
            # change was wrong: a room light alters scattered patches (measured
            # 36-77% of pixels) across the whole picture, so it slipped through and
            # made cards from nothing. A subject, by contrast, is a compact region
            # (a walk-through measured 4% of the frame's area) and does not move
            # the overall brightness much. Both conditions are needed: a light
            # alone reaches 60-229 grey levels, while a person's motion stays near
            # 1-3.
            #
            # A light also switches *inside* real events - someone walks in and
            # reaches for the switch - so an open event keeps running through this
            # and the transition is stored as one of its frames.
            state["scene_changes"] += 1
            if event is not None:
                event["quiet_until"] = now + self.gap
                self._keep(camera, state, event, "lo", image, small, now)
                self._keep_hd(camera, state, event, now)
            return
        if fraction > 0.0 and (fraction >= state["min_motion"] or event is not None):
            self._active(camera, state, image, small, fraction, box, now)
        elif fraction > 0.0:
            state["small_motion"] += 1                  # real, but not worth a card on its own
        elif event is not None and now >= event["quiet_until"]:
            self._close(camera_id, now)
            return
        # The HD lane needs a second or two to come up, and the motion that opened
        # the event may be over by then. So it is fed on every tick while an event
        # is open, not only on the ticks that saw motion.
        if state["event"] is not None:
            self._keep_hd(camera, state, state["event"], now)

    # -- events ------------------------------------------------------------- #

    def _active(self, camera: dict, state: dict, image, small, fraction: float,
                box: tuple | None, now: float) -> None:
        event = state["event"]
        if event is None:
            event = self._open(camera, state, image, small, now)
            if event is None:
                return
        event["quiet_until"] = now + self.gap
        if fraction > event["motion"]:
            event["motion"], event["box"] = fraction, box
            event["peak_small"] = small                     # the most-changed picture represents it
        self._keep(camera, state, event, "lo", image, small, now)

    def _new_event(self, camera: dict, state: dict, image, small, now: float,
                   kind: str = "motion") -> dict:
        """The row, the folder and the counters for one piece of evidence."""
        camera_id = str(camera["id"])
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        directory = EVENTS_DIR / camera_id / time.strftime("%Y%m%d", time.localtime(now)) / stamp
        suffix = 1
        while directory.exists():                    # two events inside the same second
            suffix += 1
            directory = directory.with_name(f"{stamp}-{suffix}")
        directory.mkdir(parents=True, exist_ok=True)
        light, _stats = classify_scene(image, self.day_hours)
        return {"id": f"{camera_id}-{stamp}" if suffix == 1 else f"{camera_id}-{stamp}-{suffix}",
                "camera": camera_id, "name": str(camera.get("name", "")),
                "model": str(camera.get("model", "")), "state": light, "started": now,
                "ended": None, "motion": 0.0, "box": None, "peak_small": small,
                "directory": directory, "frames": 0, "hd_frames": 0, "bytes": 0, "merged": 0,
                "kept_lo": None, "kept_hi": None,
                "review": "unreviewed", "labels": None, "quiet_until": now + self.gap,
                "kind": kind}

    def _open(self, camera: dict, state: dict, image, small, now: float) -> dict | None:
        """Start a motion event, or extend the previous one when it is the same picture."""
        store = self.store
        if store is None:
            return None
        previous = state["last_event"]
        if (previous is not None and previous["peak_small"] is not None
                and now - previous["ended"] <= DEDUP_MERGE_SECONDS
                and not changed_frame(small, previous["peak_small"])):
            elapsed = now - previous["ended"]
            row = self._event_row(previous)
            row["ended"] = None
            row["merged"] += 1
            if previous["directory"].is_dir() and store.begin_event(row, reopen=True):
                previous["ended"] = None
                previous["merged"] += 1
                for key in ("frames", "hd_frames", "bytes"):
                    previous[key] = row[key]
                state["event"] = previous
                log(f"collector {camera['id']}: nothing new since the event "
                    f"{elapsed:.0f}s ago - extending it instead of queueing a "
                    f"second look at the same scene")
                return previous
            state["last_event"] = None              # retention removed it; never recreate it
        if not store.can_write():
            if not state["blocked_logged"]:
                state["blocked_logged"] = True
                log(f"collector {camera['id']}: not storing - {store.blocked}")
            return None

        camera_id = str(camera["id"])
        event = self._new_event(camera, state, image, small, now)
        if state["ring"]:
            event["started"] = state["ring"][0][0]   # persist its real start before its frames
        if not store.begin_event(self._event_row(event)):
            return None
        state["event"] = event
        # The frames from before the trigger are the reason an event is reviewable
        # at all: what a person or a cat was doing when motion was first noticed.
        for ring_at, ring_image, ring_small in state["ring"]:
            self._keep(camera, state, event, "lo", ring_image, ring_small, ring_at)
            if event.get("write_stopped"):
                state["ring"].clear()
                return None
        state["ring"].clear()
        state["last_event_at"] = now
        log(f"collector {camera_id}: event {event['id']} started "
            f"({event['frames']} frame(s) of lead-in)")
        if self.alerts is not None:
            # Only here, on a fresh event: the branch above extends the previous
            # event when the picture has not changed, and the same scene seen twice
            # is not something to ring about.
            self.alerts.motion(camera, now)
        return event

    def _audit(self, camera: dict, state: dict, image, small, fraction: float,
               box: tuple | None, now: float) -> None:
        """A short window taken on a clock, whatever the scene is doing.

        This is the only evidence that can show what collection *missed*, so it is
        selected by time rather than by the picture. It runs even while an event is
        open, where it costs a duplicate window and keeps the sampling free of the
        thing being measured. The motion it happens to contain is still recorded:
        that number is what says whether the gate should have fired by itself.
        """
        store = self.store
        if not self.audit or store is None:
            return
        camera_id = str(camera["id"])
        sample = state["audit"]
        if sample is None:
            if not state["audit_next"]:              # first tick: stagger the cameras apart
                state["audit_next"] = now + random.uniform(0.0, self.audit_min)
            if now < state["audit_next"]:
                return
            if not store.can_write():
                state["audit_next"] = now + min(600.0, self.audit_min)   # budget full: look again soon
                return
            sample = self._new_event(camera, state, image, small, now, kind="audit")
            if not store.begin_event(self._event_row(sample)):
                return
            state["audit"] = sample
            sample["until"] = now + self.audit_seconds
            state["audit_samples"] += 1
            state["audit_next"] = now + random.uniform(self.audit_min, self.audit_max)
            log(f"collector {camera_id}: audit {sample['id']} - a {self.audit_seconds:.1f}s window "
                f"taken on the clock, next one in {(state['audit_next'] - now) / 60:.0f} min")
        if fraction > sample["motion"]:
            sample["motion"], sample["box"], sample["peak_small"] = fraction, box, small
        self._keep(camera, state, sample, "lo", image, small, now)
        if now >= sample["until"]:
            self._close_audit(camera_id, now)

    def _close_audit(self, camera_id: str, now: float) -> None:
        """Finish only the audit window, without touching the motion event."""
        state = self.state.get(camera_id)
        if state is None or state["audit"] is None:
            return
        sample = state["audit"]
        state["audit"] = None
        self._finish_audit(camera_id, state, sample, now)

    def _finish_audit(self, camera_id: str, state: dict, sample: dict, now: float) -> None:
        """Close a sample.

        Deliberately not `_close`: an audit is not "the previous event", so a motion
        trigger straight after one must still open its own event rather than being
        merged into a window that was taken for a different reason.
        """
        store = self.store
        if store is None:
            raise RuntimeError("cannot close audit evidence without its store")
        sample["ended"] = now
        self._write(sample)
        log(f"collector {camera_id}: audit {sample['id']} closed, {sample['frames']} frame(s), "
            f"{sample['bytes'] / 1e6:.2f} MB, motion during it {sample['motion'] * 100:.2f}%")
        removed = store.enforce()
        if removed:
            log(f"store: {removed} event(s) pruned to stay inside the budget")

    def _close(self, camera_id: str, now: float) -> None:
        state = self.state.get(camera_id)
        if state is None or state["event"] is None:
            return
        store = self.store
        if store is None:
            raise RuntimeError("cannot close event evidence without its store")
        event = state["event"]
        state["event"] = None
        event["ended"] = now
        self._write(event)
        state["last_event"] = event
        state["events"] += 1
        state["last_event_at"] = now
        if self.hd_mode != "always":
            self._release(camera_id, "hi")
        log(f"collector {camera_id}: event {event['id']} closed after "
            f"{now - event['started']:.1f}s, {event['frames']} lo + {event['hd_frames']} hd "
            f"frame(s), {event['bytes'] / 1e6:.2f} MB"
            + (f", {event['merged']} repeat(s) absorbed" if event["merged"] else ""))
        removed = store.enforce()
        if removed:
            log(f"store: {removed} event(s) pruned to stay inside the budget")

    def _event_row(self, event: dict) -> dict:
        """Build the persisted row for both activation and the final update."""
        return {
            "id": event["id"], "camera": event["camera"], "name": event["name"],
            "model": event["model"], "state": event["state"], "started": event["started"],
            "ended": event["ended"], "motion": round(event["motion"], 6),
            "box": json.dumps(event["box"]) if event["box"] else None,
            "thumbnail": thumbnail_jpeg(event.get("peak_small")),
            "directory": str(event["directory"]), "frames": event["frames"],
            "hd_frames": event["hd_frames"], "bytes": event["bytes"], "merged": event["merged"],
            "review": event.get("review", "unreviewed"), "labels": event["labels"],
            "kind": event.get("kind") or "motion",
        }

    def _write(self, event: dict) -> None:
        store = self.store
        if store is None:
            raise RuntimeError("cannot write evidence without its store")
        store.record_event(self._event_row(event))

    # -- frames ------------------------------------------------------------- #

    def _stop_writes(self, camera: dict, state: dict, event: dict, now: float) -> None:
        """End a full/failed window once; never merge it back into an active writer."""
        event["write_stopped"] = True
        if event.get("kind") == "audit":
            self._close_audit(str(camera["id"]), now)
        else:
            self._close(str(camera["id"]), now)
            state["last_event"] = None


    def _keep(self, camera: dict, state: dict, event: dict, lane: str, image, small,
              now: float, quality: int = EVIDENCE_LO_QUALITY) -> bool:
        """Store one frame unless it shows nothing the frame already kept did not show."""
        import cv2
        store = self.store
        if store is None:
            return False
        if event.get("write_stopped"):
            return False
        key = "kept_lo" if lane == "lo" else "kept_hi"
        previous = event[key]
        if previous is not None and not changed_frame(small, previous):
            state["repeats" if lane == "lo" else "hd_repeats"] += 1
            return False                             # nothing new to look at
        directory = event["directory"]
        index = event["frames"] + event["hd_frames"]
        path = directory / f"{lane}-{time.strftime('%H%M%S', time.localtime(now))}-{index:03d}.jpg"
        while path.exists():                         # pruning can leave a sparse filename sequence
            index += 1
            path = directory / f"{lane}-{time.strftime('%H%M%S', time.localtime(now))}-{index:03d}.jpg"
        ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            state["write_errors"] += 1
            return False
        try:
            size = store.write_frame(event["id"], lane, now, path, buffer.tobytes())
        except (OSError, sqlite3.Error) as exc:
            state["write_errors"] += 1
            log(f"collector {camera['id']}: cannot write {path.name}: {exc}")
            self._stop_writes(camera, state, event, now)
            return False
        if size is None:
            log(f"collector {camera['id']}: stopping JPEG window - {store.blocked}")
            self._stop_writes(camera, state, event, now)
            return False
        event[key] = small
        if lane == "lo":
            event["frames"] += 1
        else:
            event["hd_frames"] += 1
        event["bytes"] += size
        return True

    def _keep_hd(self, camera: dict, state: dict, event: dict, now: float) -> None:
        """A sharper look at the same moment, while the event is open."""
        import cv2
        if event.get("write_stopped") or self.hd_mode == "off" or self.hd_fps <= 0.0:
            return
        high = self._lane(camera, "hi", hold=True)
        if high is None or now < state["next_hd"]:
            return
        frame = high.latest()
        if frame is None:
            return
        image, _seq, frame_time, _generation = frame
        if time.monotonic() - frame_time > 2.0:
            return                                   # not a fresh HD picture yet
        state["next_hd"] = now + 1.0 / self.hd_fps
        if self.hd_width and image.shape[1] > self.hd_width:
            height = max(1, round(image.shape[0] * self.hd_width / image.shape[1]))
            image = cv2.resize(image, (self.hd_width, height), interpolation=cv2.INTER_AREA)
        signature = small_frame(image)
        self._keep(camera, state, event, "hi", image, signature, now, quality=EVIDENCE_HD_QUALITY)

    # -- reporting ---------------------------------------------------------- #

    def busy(self, camera_id: str) -> bool:
        """Whether this camera has an event open right now.

        The detector asks before each look: an event is exactly the window in which
        a second's delay costs an alert. Read without the lock on purpose - it is a
        single flag, and a stale True costs one extra inference.
        """
        state = self.state.get(str(camera_id))
        return bool(state and state.get("event") is not None)

    def status(self) -> dict:
        live = {}
        for camera in self.monitored:
            state = self.state.get(str(camera["id"]), {})
            event = state.get("event")
            live[str(camera["id"])] = {
                "events": state.get("events", 0),
                "recording": self._evidence_for(camera),
                "motion_enabled": any(self._demand(camera)),
                "open": event["id"] if event else "",
                "repeats_skipped": state.get("repeats", 0),
                "hd_repeats_skipped": state.get("hd_repeats", 0),
                "small_motion_ignored": state.get("small_motion", 0),
                "min_motion": round(self._floor_for(camera) * 100, 2),
                "audit_samples": state.get("audit_samples", 0),
                "audit_open": bool(state.get("audit")),
                "audit_next": (time.strftime("%Y-%m-%dT%H:%M:%S",
                                             time.localtime(state["audit_next"]))
                               if state.get("audit_next") else ""),
                "scene_changes": state.get("scene_changes", 0),
                "write_errors": state.get("write_errors", 0),
                "last_event_at": (time.strftime("%Y-%m-%dT%H:%M:%S",
                                                time.localtime(state["last_event_at"]))
                                  if state.get("last_event_at") else ""),
            }
        storage = None
        if self.store is not None:
            storage = {**self.store.totals(),
                       "max_gb": round(self.store.max_bytes / 1e9, 2),
                       "max_age_days": round(self.store.max_age / 86400, 1),
                       "free_gb": round(self.store.free_bytes() / 1e9, 1),
                       "pruned": self.store.pruned, "blocked": self.store.blocked}
        evidence_enabled = self.evidence and bool(self.config.get("collect", True))
        return {"enabled": evidence_enabled,
                "motion_enabled": any(camera["motion_enabled"] for camera in live.values()),
                "fps": self.fps, "hd": self.hd_mode,
                "pre_seconds": self.pre, "post_seconds": self.gap,
                "audit": {"enabled": evidence_enabled and self.audit, "seconds": self.audit_seconds,
                          "every_minutes": [round(self.audit_min / 60, 1), round(self.audit_max / 60, 1)]},
                "cameras": live,
                "store": storage}

    def stop(self) -> None:
        self.stopped.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join()                            # finish ticks before releasing lanes or closing the DB
        with self.lock:
            lanes = list(self.lanes.values())
            self.lanes.clear()
        for capture in lanes:
            self.registry.release(capture)
        for camera in self.monitored:               # index whatever was still open
            now = time.time()
            self._close(str(camera["id"]), now)
            self._close_audit(str(camera["id"]), now)
        if self.store is not None:
            self.store.close()
        log("collector stopped")
