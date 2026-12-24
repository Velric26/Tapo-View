"""Local inference on a timer, with faster whole-frame and HD event looks.

Regular sampling remains independent of motion so quiet/still subjects are not
excluded. The runner shares camera lanes with collection, routes confirmed alerts
through the alert policy, and publishes recording classifications independently
of notification eligibility. Optional Review storage keeps predictions and
coverage observations; inference never overwrites human labels.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Protocol

from tapo.capture import FrameRegistry, FrameSource
from tapo.config import image_recognition_needed, records
from tapo.console import log
from tapo.detect.model import DEFAULT_MODEL, MODELS_DIR, DetectionModel, Detector
from tapo.detect.yolox import (
    SCORE_FLOOR,
    WATCHED,
    decode,
    normalise_box,
    preprocess,
    summarise,
)

if TYPE_CHECKING:
    from pathlib import Path


class PredictionStore(Protocol):
    """Prediction persistence and pruning used by the detector thread."""

    def enforce(self) -> int: ...

    def add_predictions(self, camera: str, when: float, shape: tuple[int, ...],
                        boxes: list[dict], model: str = "") -> int: ...

    def record_observation(self, camera: str, when: float, model: str = "",
                           interval: float = 1.0) -> None: ...


SAMPLE_GAP = 1.0                # seconds between inferences per camera by default
EVENT_FPS = 3.0                 # while that camera has an event open
ZOOM_FPS = 1.0                  # closer looks per second while an event is open
ENFORCE_GAP = 600.0             # how often an owner-less store is brought back in budget


def _drop_overlaps(found: list[dict], threshold: float = 0.5) -> list[dict]:
    """One box per object, for things seen in two quadrants at once.

    A dog on a quadrant boundary is detected twice, a few pixels apart. Overlap is
    measured on the smaller box so a large box does not swallow a small one beside
    it, and the better score wins.
    """
    kept: list[dict] = []
    for item in sorted(found, key=lambda entry: -entry["score"]):
        x, y, width, height = item["box"]
        area = max(1e-6, width * height)
        for other in kept:
            ox, oy, owidth, oheight = other["box"]
            left, top = max(x, ox), max(y, oy)
            right, bottom = min(x + width, ox + owidth), min(y + height, oy + oheight)
            if right <= left or bottom <= top:
                continue
            overlap = (right - left) * (bottom - top) / min(area, max(1e-6, owidth * oheight))
            if overlap >= threshold:
                break
        else:
            kept.append(item)
    return kept


class DetectorRunner[CaptureT: FrameSource](threading.Thread):
    """Runs the model over each camera's substream at a fixed rate."""

    def __init__(self, config: dict, registry: FrameRegistry[CaptureT],
                 alerts=None, busy=None, observe=None, *, activity_lock=None):
        super().__init__(name="detector", daemon=True)
        self.registry = registry
        self.review_enabled = bool(config.get("review_enabled", False))
        self.alerts = alerts                    # rings the PC for confirmed people and pets
        self.observe = observe                  # native-video annotations, independent of alert policy
        # Asked whether a camera has an event open: while one does, the detector
        # looks sooner. Motion raises the rate, it never becomes the only reason to
        # look - the timer keeps running at its own rate whatever happens.
        self.busy = busy or (lambda camera_id: False)
        self.cameras = list(config.get("cameras", []))
        self.config = config
        self.fps = max(0.05, float(config.get("detect_fps", SAMPLE_GAP) or SAMPLE_GAP))
        self.event_fps = max(self.fps, float(config.get("detect_event_fps", EVENT_FPS) or EVENT_FPS))
        self.zoom_fps = max(0.0, float(config.get("detect_zoom_fps", ZOOM_FPS) or 0.0))
        self.model_name = str(config.get("detect_model", "") or DEFAULT_MODEL)
        self.provider = config.get("detect_provider", "auto")
        self.device_id = config.get("detect_gpu_device", 0)
        # The model while a camera has an event open. A more precise one is worth its
        # cost exactly there - that is when a missed moment is a missed alert - and
        # the idle model stays whatever it was, because at one look a second per
        # camera the cheap one is already doing the job. Naming the same model, or
        # naming none, is exactly the behaviour without this setting.
        self.event_model_name = str(config.get("detect_event_model", "") or self.model_name)
        self.models: dict[Path, DetectionModel] = {}
        self.model: DetectionModel = self._shared_detector(self.model_name)
        self.event_model: DetectionModel = self._shared_detector(self.event_model_name)
        # Per-camera models, for the two looks that want different things. A camera
        # may name its own in `detect_model` (the whole-frame look) and another in
        # `event_model` (the close look, and the whole-frame look while an event is
        # open). The two exist because a subject a few percent of the frame - a dog
        # across a yard, a visitor far from the camera - is found by looking at
        # a quadrant of the HD picture and not by looking harder at the whole one:
        # measured on one camera, 16 of 16 dog events were found in quadrants against
        # 7 of 16 on the whole frame, and the cheap model found 12 of 16 there at a
        # thirty-fifth of the cost. So the expensive model belongs on the close look
        # and not on every look. Naming nothing keeps the behaviour these settings
        # had before, camera by camera.
        self.camera_models: dict[str, dict[str, DetectionModel]] = {}
        for camera in self.cameras:
            camera_id = str(camera.get("id", ""))
            chosen: dict[str, DetectionModel] = {}
            for key in ("detect_model", "event_model"):
                name = str(camera.get(key, "") or "").strip()
                if name:
                    chosen[key] = self._shared_detector(name)
            if chosen:
                self.camera_models[camera_id] = chosen
        self.store: PredictionStore | None = None  # set by the server
        self.owns_store = False                 # when nobody else prunes, this thread does
        self.stopped = threading.Event()
        self.lock = threading.RLock()
        # Publication and demand changes share this barrier, never held during GPU
        # calls. Server writers take it before recording/config locks so callbacks
        # can finish before a disabling acknowledgement without lock inversion.
        self.activity_lock = activity_lock or threading.RLock()
        self.wake = threading.Event()
        self.activity: dict[str, tuple[bool, int]] = {
            str(camera["id"]): (image_recognition_needed(config, camera), 0)
            for camera in self.cameras}
        self.model_health: dict[int, bool] = {}
        self.ready = False
        self.lanes: dict[tuple[str, str], CaptureT] = {}
        self.state: dict[str, dict] = {}
        self.started_at = 0.0                   # set in run(): the duty and rate baseline
        self.busy_seconds = 0.0
        self.warned_at = 0.0

    def _shared_detector(self, name: str) -> DetectionModel:
        """Reuse one session for a model file, including aliased override paths."""
        path = (MODELS_DIR / name).resolve()
        detector = self.models.get(path)
        if detector is None:
            detector = Detector(name, provider=self.provider, device_id=self.device_id)
            self.models[path] = detector
        return detector

    def _detector_for(self, camera_id: str, close: bool = False) -> DetectionModel:
        """Which model looks at this camera right now, and for which of the two looks.

        A camera's own `detect_model` is its whole-frame look, whatever else is
        going on. Its own `event_model` is the close look - the one on an HD quadrant
        - and its whole-frame look while an event is open. The close look falls back
        to the shared event model rather than to the camera's whole-frame one: that
        is the far camera's case, cheap on the whole picture and precise up close. A
        camera that names neither keeps the behaviour these settings always had.
        """
        active = self.busy(camera_id)
        with self.lock:
            chosen = self.camera_models.get(camera_id) or {}
            own_event = chosen.get("event_model")
            if close:
                if own_event is not None:
                    return own_event
                # Nobody named a close-look model: use the shared event model.
                return self.event_model if active else self.model
            own_whole = chosen.get("detect_model")
            if own_whole is not None:
                return own_whole
            if own_event is not None:
                return own_event if active else self.model
            return self.event_model if active else self.model


    def _state(self, camera_id: str) -> dict:
        """Everything the reporting reads, so a pass that runs first cannot leave it
        half-built: the closer look can happen before the first ordinary one."""
        with self.lock:
            state = self.state.get(camera_id)
            if state is None:
                state = {
                    "frames": 0, "boxes": 0, "last": 0.0, "last_seen": {}, "last_top": None,
                    "errors": 0, "last_boxes": [], "last_boxes_at": 0.0, "last_zoom": None,
                    "zoom_frames": 0, "zoom_boxes": 0}
                self.state[camera_id] = state
            return state

    def reconcile(self) -> None:
        """Apply current demand atomically with lease and publication ownership."""
        with self.activity_lock:
            changed = False
            for camera in self.cameras:
                camera_id = str(camera["id"])
                needed = image_recognition_needed(self.config, camera)
                active, generation = self.activity[camera_id]
                if needed == active:
                    continue
                changed = True
                with self.lock:
                    self.activity[camera_id] = (needed, generation + 1)
                    state = self._state(camera_id)
                    state.update(last=0.0, last_zoom=None, last_seen={}, last_top=None,
                                 last_boxes=[], last_boxes_at=0.0)
                if not needed:
                    self._release(camera_id, "lo")
                    self._release(camera_id, "hi")
                    if self.alerts is not None:
                        self.alerts.clear_camera(camera_id)
            if changed:
                self.wake.set()

    def _eligible(self, camera_id: str, generation: int) -> bool:
        return not self.stopped.is_set() and self.activity.get(camera_id) == (True, generation)

    def camera_activity(self, camera_id: str) -> bool:
        """Loaded effective whole-frame model, without waiting on an in-flight GPU."""
        detector = self._detector_for(camera_id)
        with self.lock:
            active, _generation = self.activity.get(camera_id, (False, 0))
            return bool(active and self.ready and not self.stopped.is_set()
                        and self.is_alive() and self.model_health.get(id(detector), False))

    # -- lanes -------------------------------------------------------------- #

    def _lane(self, camera: dict, lane: str = "lo") -> CaptureT | None:
        """A detector lease, acquired only while this camera has current demand."""
        with self.activity_lock:
            camera_id = str(camera["id"])
            active, generation = self.activity.get(camera_id, (False, 0))
            if not active or not self._eligible(camera_id, generation):
                return None
            key = (camera_id, lane)
            held = self.lanes.get(key)
            if held is not None and not held.stopped.is_set() and self.registry.is_current(held):
                return held
            if held is not None:
                self.registry.release(held)
                self.lanes.pop(key, None)
            capture = self.registry.acquire(camera_id, lane)
            if capture is not None:
                self.lanes[key] = capture
            return capture

    def _release(self, camera_id: str, lane: str) -> None:
        with self.activity_lock:
            capture = self.lanes.pop((camera_id, lane), None)
            if capture is not None:
                self.registry.release(capture)

    # -- loop --------------------------------------------------------------- #

    def _gap_for(self, camera_id: str) -> float:
        """How long to wait before looking at this camera again.

        Sooner while it has an event open: that is when a missed moment costs a
        missed alert. The idle rate is untouched, so a quiet camera is still looked
        at on the timer - motion raises the cadence, it does not become the reason
        to look.
        """
        return (1.0 / self.event_fps) if self.busy(camera_id) else (1.0 / self.fps)

    def _zoom_fps_for(self, camera_id: str) -> float:
        """How many closer looks a second this camera gets while an event is open.

        A camera's own `zoom_fps` wins; the shared `detect_zoom_fps` is the
        fallback. It is per camera because the close look is the expensive one -
        four inferences on a full-resolution frame - and what it buys depends on
        the camera: the far one needs many cheap passes to catch a dog crossing in
        a second, the near one finds its subject in the ordinary look. A rate the
        one thread cannot keep is worse than a lower one, because the cadence
        quietly becomes whatever fits.
        """
        for camera in self.cameras:
            if str(camera.get("id", "")) != camera_id:
                continue
            try:
                return max(0.0, float(camera.get("zoom_fps", self.zoom_fps)))
            except (TypeError, ValueError):
                log(f"detector {camera_id}: zoom_fps {camera.get('zoom_fps')!r} is not a"
                    f" number, using {self.zoom_fps:g}")
                return self.zoom_fps
        return self.zoom_fps

    def run(self) -> None:
        if not self.model.load():
            return                              # the reason is in model.error and the log
        with self.lock:
            self.model_health[id(self.model)] = True
            self.started_at = time.monotonic()
        if self.event_model is not self.model:
            if self.event_model.load():
                with self.lock:
                    self.model_health[id(self.event_model)] = True
                log(f"detector: events are looked at with {self.event_model.name}"
                    f" ({self.event_model.status()['milliseconds_per_inference']} ms an inference"
                    f" so far), idle looks with {self.model.name}")
            else:
                # A model that will not load must not take detection down with it: the
                # idle model keeps working and the reason is in status and the log.
                log(f"detector: {self.event_model.name} will not load ({self.event_model.error});"
                    f" using {self.model.name} for events too")
                with self.lock:
                    self.event_model = self.model
        with self.lock:
            selections = {camera_id: dict(chosen)
                          for camera_id, chosen in self.camera_models.items()}
        for camera_id, chosen in selections.items():
            for key, detector in list(chosen.items()):
                if detector.load():
                    with self.lock:
                        self.model_health[id(detector)] = True
                    continue
                # Loading is outside the reporting lock; publish a complete
                # camera selection only after its fallbacks are known.
                log(f"detector: {camera_id} asks for {key} {detector.name}, which will not"
                    f" load ({detector.error}); using the shared model instead")
                del chosen[key]
            with self.lock:
                if chosen:
                    self.camera_models[camera_id] = dict(chosen)
                else:
                    self.camera_models.pop(camera_id, None)
        for camera_id, chosen in selections.items():
            if not chosen:
                continue
            parts = ([f"{chosen['detect_model'].name} on the whole frame"]
                     if "detect_model" in chosen else [])
            if "event_model" in chosen:
                parts.append(f"{chosen['event_model'].name} up close")
            log(f"detector: {camera_id} is looked at with " + " and ".join(parts))
        with self.lock:
            self.ready = True
        next_look: dict[str, float] = {}
        next_zoom: dict[str, float] = {}
        scheduled_generation: dict[str, int] = {}
        last_enforced = time.monotonic()
        log(f"detector: watching {len(self.cameras)} camera(s) at {self.fps:.1f} fps "
            f"({self.event_fps:.1f} while an event is open, {self.zoom_fps:.1f} of those "
            f"in quadrants), model {self.model.name}")
        while not self.stopped.is_set():
            started = time.monotonic()
            self.wake.clear()
            self.reconcile()
            if (self.owns_store and self.store is not None
                    and started - last_enforced >= ENFORCE_GAP):
                last_enforced = started
                try:
                    self.store.enforce()
                except Exception as error:      # a full disk must not stop the looking
                    log(f"detector: enforce failed: {error!r}")
            soonest = 1.0 / self.fps
            for camera in self.cameras:
                if self.stopped.is_set():
                    break
                camera_id = str(camera["id"])
                with self.activity_lock:
                    active, generation = self.activity[camera_id]
                if not active:
                    next_look.pop(camera_id, None)
                    next_zoom.pop(camera_id, None)
                    continue
                if scheduled_generation.get(camera_id) != generation:
                    scheduled_generation[camera_id] = generation
                    next_look.pop(camera_id, None)
                    next_zoom.pop(camera_id, None)
                now = time.monotonic()
                due = next_look.get(camera_id, 0.0)
                if now < due:
                    soonest = min(soonest, due - now)
                else:
                    gap = self._gap_for(camera_id)
                    next_look[camera_id] = now + gap
                    soonest = min(soonest, gap)
                    try:
                        self._look(camera)
                    except Exception as error:  # one camera must not stop the others
                        log(f"detector {camera.get('id')}: {error!r}")
                zoom_fps = self._zoom_fps_for(camera_id)
                if zoom_fps <= 0:
                    continue
                if not self.busy(camera_id):
                    self._release(camera_id, "hi")     # the closer look was for the event
                    next_zoom.pop(camera_id, None)
                    continue
                if now < next_zoom.get(camera_id, 0.0):
                    soonest = min(soonest, next_zoom[camera_id] - now)
                    continue
                zoom_gap = 1.0 / zoom_fps
                next_zoom[camera_id] = now + zoom_gap
                soonest = min(soonest, zoom_gap)
                try:
                    self._zoom_look(camera, time.time())
                except Exception as error:
                    log(f"detector {camera.get('id')} close look: {error!r}")
            # Measured before the wait, or the idle sleep would be counted as work
            # and the duty would sit at 100% forever - which is a warning nobody can
            # act on, on every run, for ever.
            worked = time.monotonic() - started
            self.wake.wait(max(0.01, soonest))
            if self.stopped.is_set():
                break
            with self.lock:
                self.busy_seconds += worked
            self._warn_if_behind()
        with self.activity_lock:
            for capture in list(self.lanes.values()):
                self.registry.release(capture)
            self.lanes.clear()
        log("detector stopped")

    def _observe_recording(self, camera: dict, found: list[dict], frame_time: float,
                           interval: float) -> None:
        if self.observe is None or not found:
            return
        captured = time.time() - max(0.0, time.monotonic() - frame_time)
        valid_for = min(6.0, max(0.5, interval * 2.0))
        try:
            self.observe(camera, found, captured, valid_for)
        except Exception as error:
            # Annotation failure must not suppress live inference or existing alerts.
            log(f"recording observations for {camera.get('id')} failed ({type(error).__name__})")

    def _zoom_look(self, camera: dict, now: float) -> None:
        """A closer look at the HD picture, in four quadrants, while an event is open.

        The model input is fixed at 416 pixels square, so what decides whether a dog
        is findable is how much of the *field* is squeezed into it. The whole frame
        gives a distant dog single-figure pixels; a quadrant gives it twice the
        linear detail for the same input, which on this site's judged events took dog
        recall from 20 of 74 to 30 of 74 at the same threshold, with no false dogs
        invented on the 62 events judged empty.

        Only during an event, and only ever watched classes: it exists to find small
        people and animals, and the timer pass already records everything else.
        """
        camera_id = str(camera["id"])
        with self.activity_lock:
            active, generation = self.activity.get(camera_id, (False, 0))
            if not active or not self._eligible(camera_id, generation):
                return
            capture = self._lane(camera, "hi")
            if capture is None:
                return
            frame = capture.full_frame()
            if frame is None:
                return
            image, seq, _frame_time, _generation = frame
            with self.lock:
                state = self._state(camera_id)
                if seq == state.get("last_zoom"):
                    return
                state["last_zoom"] = seq
        height, width = image.shape[:2]
        mid_height, mid_width = height // 2, width // 2
        detector = self._detector_for(camera_id, close=True)
        size = detector.input_size
        found: list[dict] = []
        successful = 0
        errors = 0
        for row in (0, 1):
            bottom = mid_height if row == 0 else height
            for column in (0, 1):
                right = mid_width if column == 0 else width
                quadrant = image[row * mid_height:bottom, column * mid_width:right]
                if quadrant.size == 0:
                    continue
                with self.activity_lock:
                    if not self._eligible(camera_id, generation):
                        return
                    tensor, ratio = preprocess(quadrant, size)
                output = detector.run(tensor)
                with self.activity_lock:
                    with self.lock:
                        self.model_health[id(detector)] = output is not None
                    if not self._eligible(camera_id, generation):
                        return
                if output is None:
                    errors += 1
                    continue
                decoded = decode(output, ratio, size)
                successful += 1
                for item in decoded:
                    if item["class"] not in WATCHED:
                        continue
                    x, y, box_width, box_height = item["box"]
                    # a quadrant's fractions become the whole frame's, or the box
                    # would be drawn and stored in the wrong place
                    # A quadrant is half the frame, so a quadrant-local pixel is at
                    # x/width + column/2 - the local term is not scaled up. Doubling it
                    # put every closer-look box at twice its distance from the corner and
                    # twice its size, in the overlay, the stored rows and the alert policy's
                    # comparison against the timer pass.
                    found.append({"class": item["class"], "score": item["score"],
                                  "box": [(x + column * mid_width) / width,
                                          (y + row * mid_height) / height,
                                          box_width / width, box_height / height]})
        found = _drop_overlaps(found)
        with self.activity_lock:
            if not self._eligible(camera_id, generation):
                return
            with self.lock:
                state["errors"] += errors
                state["zoom_frames"] += 1
                state["zoom_boxes"] += len(found)
                if found:
                    state["last_boxes"] = found[:12]
                    state["last_boxes_at"] = now
            if self.store is not None and successful == 4:
                zoom_fps = self._zoom_fps_for(camera_id)
                self.store.record_observation(camera_id, now, model=detector.name,
                                              interval=1.0 / zoom_fps if zoom_fps > 0 else 1.0)
            zoom_fps = self._zoom_fps_for(camera_id)
            self._observe_recording(camera, found, _frame_time,
                                    1.0 / zoom_fps if zoom_fps > 0 else self._gap_for(camera_id))
            if not found:
                return
            if self.alerts is not None:
                self.alerts.predictions(camera, found, now)
            if self.review_enabled and self.store is not None and records(camera):
                self.store.add_predictions(camera_id, now, image.shape, found, model=detector.name)

    def _look(self, camera: dict) -> None:
        camera_id = str(camera["id"])
        with self.activity_lock:
            active, generation = self.activity.get(camera_id, (False, 0))
            if not active or not self._eligible(camera_id, generation):
                return
            state = self._state(camera_id)
            capture = self._lane(camera)
            if capture is None:
                return
            frame = capture.latest()
            if frame is None:
                return
            image, seq, _frame_time, _generation = frame
            with self.lock:
                if seq == state["last"]:
                    return                          # nothing new to look at
                state["last"] = seq
            detector = self._detector_for(camera_id)
            size = detector.input_size
            now = time.time()
            tensor, ratio = preprocess(image, size)
        output = detector.run(tensor)
        with self.activity_lock:
            with self.lock:
                self.model_health[id(detector)] = output is not None
            if not self._eligible(camera_id, generation):
                return
            if output is None:
                with self.lock:
                    state["errors"] += 1
                return
        found = decode(output, ratio, size)
        # Boxes as fractions of the frame, computed once: the store keeps them that
        # way, and so does the alert policy, which compares a box with the last
        # sighting of the same class to tell one object from two.
        normalised = [{"class": item["class"], "score": item["score"],
                       "box": normalise_box(item["box"], image.shape)} for item in found]
        last_seen = summarise(found)
        # Watched boxes and their timestamp are published together, never halfway
        # through a look. An empty look also replaces the previous overlay.
        last_boxes = [item for item in normalised
                      if item["class"] in WATCHED and item["score"] >= SCORE_FLOOR][:12]
        last_top = ({"class": found[0]["class"], "score": found[0]["score"]}
                    if found else None)
        with self.activity_lock:
            if not self._eligible(camera_id, generation):
                return
            with self.lock:
                state["frames"] += 1
                state["boxes"] += len(found)
                state["last_seen"] = last_seen
                state["last_boxes"] = last_boxes
                state["last_boxes_at"] = now
                state["last_top"] = last_top
            if self.store is not None:
                self.store.record_observation(camera_id, now, model=detector.name,
                                              interval=self._gap_for(camera_id))
            self._observe_recording(camera, normalised, _frame_time, self._gap_for(camera_id))
            if self.alerts is not None:
                # Saved notification preferences remain the alert policy's decision.
                self.alerts.predictions(camera, normalised, now)
            if self.review_enabled and self.store is not None and normalised and records(camera):
                self.store.add_predictions(camera_id, now, image.shape, normalised,
                                           model=detector.name)

    # -- reporting ---------------------------------------------------------- #

    def _warn_if_behind(self) -> None:
        """Say so, once a minute, when looking is using nearly the whole second.

        Past this the pass cannot keep the gaps it was asked for, and the honest
        reading of a lower rate is "the model is too big for these cadences" rather
        than "nothing happened".
        """
        elapsed = time.monotonic() - self.started_at
        if elapsed < 60 or self.busy_seconds / elapsed <= 0.85:
            return
        if time.monotonic() - self.warned_at < 60:
            return
        self.warned_at = time.monotonic()
        log(f"detector: looking is using {self.busy_seconds / elapsed:.0%} of the time"
            f" ({self.model.name} idle, {self.event_model.name} during events) - the"
            f" cadences cannot all be kept. Lower detect_fps, detect_event_fps or"
            f" detect_zoom_fps, or use a smaller model.")

    def status(self) -> dict:
        with self.lock:
            elapsed = (time.monotonic() - self.started_at) if self.started_at else 0.0
            model, event_model = self.model, self.event_model
            models = tuple(self.models.values())
            snapshot = {
                "enabled": True, "fps": self.fps, "event_fps": self.event_fps,
                "zoom_fps": self.zoom_fps,
                "duty": round(self.busy_seconds / elapsed, 3) if elapsed else 0.0,
                "camera_models": {
                    camera_id: {key: detector.name for key, detector in chosen.items()}
                    for camera_id, chosen in self.camera_models.items()},
                "cameras": {
                    camera_id: {
                        "frames": values["frames"], "boxes": values["boxes"],
                        "errors": values["errors"], "last_seen": dict(values["last_seen"]),
                        "last_top": dict(values["last_top"]) if values["last_top"] else None,
                        "last_boxes": [{**item, "box": list(item["box"])}
                                       for item in values["last_boxes"]],
                        "last_boxes_at": values["last_boxes_at"],
                        "zoom_frames": values["zoom_frames"], "zoom_boxes": values["zoom_boxes"],
                        "looks_per_second": (round(values["frames"] / elapsed, 2)
                                             if elapsed else 0.0)}
                    for camera_id, values in self.state.items()}}
        # Model reporting and camera callbacks stay outside the runner lock.
        snapshot["model"] = model.status()
        snapshot["event_model"] = event_model.status()
        snapshot["models"] = {detector.name: detector.status() for detector in models}
        snapshot["camera_zoom_fps"] = {
            str(camera.get("id", "")): self._zoom_fps_for(str(camera.get("id", "")))
            for camera in self.cameras}
        return snapshot

    def stop(self) -> None:
        with self.activity_lock:
            self.stopped.set()
            self.wake.set()
