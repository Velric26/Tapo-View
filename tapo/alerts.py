"""Local alerts: what rings this PC, decided here and nowhere else.

The cameras' own event services are switched off (`camera_events: false`) because
they were unreliable, so nothing camera-side feeds this. Every alert comes from
one of two local sources:

- **motion**: the collector opening a *new* event on that camera. A repeat merged
  into the previous event is the same scene seen twice, so it does not ring.
- **person / pet**: the detector's own predictions, at or above the camera's
  score threshold, on more than one frame.

Per camera, three toggles decide what may ring - motion, person, pet - and the
bell is a master mute on top of them. A muted camera still badges its tile, and
that distinction is deliberate: muting means "do not make a noise", not "do not
tell me".

Two things keep it quiet: a person or pet must appear on more than one frame, and a
camera rings at most once per cooldown.
"""

import threading
import time
from typing import TypedDict

from tapo.console import log, pc_beep

CONFIRM_FRAMES = 2          # frames above the score that turn a sighting into an encounter
CONFIRM_WINDOW = 6.0        # seconds those frames have to fall inside
COOLDOWN = 60.0             # at most one ring per camera per this many seconds

# A sighting only counts towards confirmation when it is plausibly the *same*
# object as the last one. At one frame a second a walking person moves a good
# fraction of the frame, so a strict overlap test would never confirm anything -
# but a jump across most of the picture between consecutive frames is two
# different things, not one. That is the case this rejects, and it is why two
# unrelated boxes can no longer add up to an encounter.
TELEPORT_FRACTION = 0.4     # of the frame's diagonal, between one frame and the next

DEFAULT_SCORES = {"person": 0.60, "dog": 0.40, "cat": 0.40}   # per detector class
# The scores are per class, because a dog two gardens away and a cat on the step do
# not deserve the same benefit of the doubt. The toggles stay person/pet: one switch
# for the two animals is what the tiles have always shown.
SCORES = ("person", "dog", "cat")
DEFAULT_VOLUME = 0.6        # how loud the beep is, of the sound card's own level
PERSON_CLASSES = ("person",)
PET_CLASSES = ("dog", "cat")
KINDS = ("motion", "person", "pet")


def _apply_pet(scores: dict, given: dict) -> None:
    """`pet` was one threshold for dog and cat; it still sets both unless they are named.

    The classes were separated so a camera can hold a different confidence for a dog
    than for a cat. Every threshold written before that says `pet`, and must keep
    meaning what it meant.
    """
    if not isinstance(given, dict) or given.get("pet") in (None, ""):
        return
    for kind in PET_CLASSES:
        if given.get(kind) in (None, ""):
            scores[kind] = _number(given["pet"], scores[kind])


def _number(value, fallback: float) -> float:
    """A 0-1 setting, with anything unreadable falling back rather than failing."""
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return fallback


def _same_object(previous, current) -> bool:
    """Whether two boxes could be the same thing one frame apart.

    Distance between centres only, measured against the frame's diagonal so the
    answer does not depend on the picture's size: a strict overlap test is too
    strict at one frame a second, when a walking person has moved a good fraction
    of the frame, and no test at all lets two unrelated boxes confirm each other.
    """
    if not previous or not current:
        return True                                   # nothing to compare: not a disagreement
    px, py, pw, ph = (float(value) for value in previous)
    cx, cy, cw, ch = (float(value) for value in current)
    dx = (cx + cw / 2) - (px + pw / 2)
    dy = (cy + ch / 2) - (py + ph / 2)
    frame_diagonal = 2.0 ** 0.5                    # boxes are fractions, so the frame is 1x1
    return (dx * dx + dy * dy) ** 0.5 <= TELEPORT_FRACTION * frame_diagonal


class AlertTrack(TypedDict):
    at: float
    box: list[float] | tuple[float, ...] | None
    frames: int


class Alerts:
    """The one place that decides whether this PC makes a noise."""

    def __init__(self, config: dict, ring=None, notify=None, clock=None, listen=None, *,
                 enabled: bool = True):
        self.config = config
        # The ring takes a volume: Windows' plain beep has none, so the tone is
        # ours to scale and this is where the setting reaches it.
        self.ring = ring or (lambda volume: pc_beep(volume=volume))
        self.notify = notify or (lambda camera, kind, score, at: None)
        # What plays the camera's own microphone while it rings. A separate callable
        # rather than more of the policy: this decides nothing, it only listens to
        # the camera that already rang.
        self.listen = listen or (lambda camera, kind, score, when: None)
        self.clock = clock or time.time
        self.lock = threading.Lock()
        # Held through callbacks and sound dispatch: pausing waits for all output,
        # not merely for the policy's precheck or cooldown claim.
        self.dispatch_lock = threading.RLock()
        self.enabled = enabled
        self.revision = 0
        self.motion_since: float | None = None
        self.seen: dict[str, dict[str, AlertTrack]] = {}    # camera -> kind -> confirmed track
        self.last: dict[str, float] = {}                    # camera -> last ring
        self.counts: dict[str, dict[str, int]] = {}         # camera -> kind -> count
        self.history: list[dict] = []                       # for the tile badge

    def set_enabled(self, enabled: bool) -> None:
        with self.dispatch_lock:
            if enabled != self.enabled:
                self.revision += 1
                if enabled:
                    self.motion_since = self.clock()
            self.enabled = enabled
            if not enabled:
                with self.lock:
                    self.seen.clear()
                    self.history.clear()

    def clear_camera(self, camera_id: str) -> None:
        """Forget tentative confirmation, retaining this camera's alert history."""
        with self.lock:
            self.seen.pop(camera_id, None)

    # -- settings ----------------------------------------------------------- #

    @staticmethod
    def defaults() -> dict:
        return {"motion": False, "person": True, "pet": True, "scores": dict(DEFAULT_SCORES),
                "volume": DEFAULT_VOLUME}

    def settings(self, camera: dict) -> dict:
        """The camera's toggles and thresholds over the defaults.

        Read from the camera dict every time rather than captured at startup, so a
        change lands on the next frame instead of the next restart. A camera may
        hold its own confidence per class, because a dog two gardens away and a
        person at the door do not deserve the same benefit of the doubt.
        """
        settings = self.defaults()
        global_scores = self.config.get("alert_scores")
        if not isinstance(global_scores, dict):
            global_scores = {}
        settings["scores"] = {kind: _number(global_scores.get(kind), DEFAULT_SCORES[kind])
                              for kind in SCORES}
        _apply_pet(settings["scores"], global_scores)
        settings["volume"] = _number(self.config.get("alert_volume"), DEFAULT_VOLUME)
        given = camera.get("alerts")
        if isinstance(given, dict):
            for key in KINDS:
                if key in given:
                    settings[key] = bool(given[key])
            if given.get("volume") not in (None, ""):
                settings["volume"] = _number(given["volume"], settings["volume"])
            scores = given.get("scores")
            if not isinstance(scores, dict):
                scores = {}
            legacy = given.get("score")               # the single threshold this used to be
            for kind in SCORES:
                value = scores.get(kind, legacy)
                if value not in (None, ""):
                    settings["scores"][kind] = _number(value, settings["scores"][kind])
            _apply_pet(settings["scores"], scores)     # this camera's own pet value
        settings["muted"] = not camera.get("beep", True)
        return settings

    # -- the two sources ---------------------------------------------------- #

    def motion(self, camera: dict, at: float | None = None) -> bool:
        revision = self.revision
        with self.dispatch_lock:
            if not self.enabled or revision != self.revision:
                return False
            return self._motion(camera, at)

    def _motion(self, camera: dict, at: float | None = None) -> bool:
        """A new event opened on this camera."""
        when = self.clock() if at is None else at
        # Collection keeps recording while paused. Its event may finish saving
        # after resume, but a trigger from the disabled generation must not ring.
        if self.motion_since is not None and when < self.motion_since:
            return False
        if not self.settings(camera)["motion"]:
            return False
        if not self._claim(str(camera.get("id")), when):
            return False
        self._fire(camera, "motion", 0.0, when)
        return True

    def predictions(self, camera: dict, found: list[dict], at: float | None = None) -> list[str]:
        revision = self.revision
        with self.dispatch_lock:
            if not self.enabled or revision != self.revision:
                return []
            return self._predictions(camera, found, at)

    def _predictions(self, camera: dict, found: list[dict], at: float | None = None) -> list[str]:
        """What the detector saw, ringing only what is confirmed and switched on.

        A sighting counts towards confirmation only when it follows the previous
        one closely enough in both time and place to be the same object. A missing
        frame, a gap longer than the window, or a jump across the picture all start
        the count again, so two unrelated things cannot add up to an encounter and
        neither can a stale box from before an outage.

        Returns the kinds that rang, so a caller (and a check) can see the decision
        rather than having to listen for it.
        """
        when = self.clock() if at is None else at
        settings = self.settings(camera)
        if not found:
            return []
        best: dict[str, dict] = {}
        thresholds = settings["scores"]
        for item in found:
            name = item.get("class")
            kind = "person" if name in PERSON_CLASSES else "pet" if name in PET_CLASSES else None
            if kind is None or not settings.get(kind):
                continue
            # The switch is per kind - one pet toggle for two animals - but the
            # confidence is per class: a dog and a cat are not equally likely to be
            # seen at the same score, and a camera may hold a different number for
            # each. `pet` is the fallback for a class with no value of its own.
            threshold = thresholds.get(name, thresholds.get(kind, 1.0))
            score = float(item.get("score") or 0.0)
            if score >= threshold and score > best.get(kind, {}).get("score", 0.0):
                best[kind] = {"score": score, "box": item.get("box")}
        if not best:
            return []

        camera_id = str(camera.get("id"))
        confirmed = []
        with self.lock:
            tracks = self.seen.setdefault(camera_id, {})
            for kind, sighting in sorted(best.items(), key=lambda pair: -pair[1]["score"]):
                track: AlertTrack | None = tracks.get(kind)
                if track is None or when - track["at"] > CONFIRM_WINDOW or not _same_object(
                        track.get("box"), sighting.get("box")):
                    track = {"at": when, "box": sighting.get("box"), "frames": 1}
                else:
                    track = {"at": when, "box": sighting.get("box"), "frames": track["frames"] + 1}
                tracks[kind] = track
                if track["frames"] >= CONFIRM_FRAMES:
                    confirmed.append((kind, sighting["score"]))
        for kind, score in confirmed:                 # strongest first, and one ring at most
            if self._claim(camera_id, when):
                with self.lock:
                    self.seen[camera_id].pop(kind, None)   # the next ring needs a fresh encounter
                self._fire(camera, kind, score, when)
                return [kind]
        return []

    # -- ringing ------------------------------------------------------------ #

    def _claim(self, camera_id: str, when: float) -> bool:
        """Whoever claims the cooldown may ring; everyone else stays quiet."""
        with self.lock:
            if when - self.last.get(camera_id, 0.0) < COOLDOWN:
                return False
            self.last[camera_id] = when
            return True

    def _fire(self, camera: dict, kind: str, score: float, when: float) -> None:
        camera_id = str(camera.get("id"))
        settings = self.settings(camera)
        muted = settings["muted"]
        with self.lock:
            counts = self.counts.setdefault(camera_id, {})
            counts[kind] = counts.get(kind, 0) + 1
            self.history.append({"id": camera_id, "kind": kind, "score": round(score, 3),
                                 "time": when, "host": camera.get("host", "")})
            del self.history[:-50]
        self.notify(camera, kind, score, when)        # the tile badge, for every alert
        if not muted:
            self.ring(settings["volume"])             # muted means no noise, not no news
            try:
                self.listen(camera, kind, score, when)
            except Exception as exc:                  # a failed listen cannot un-ring
                log(f"listening to {camera_id} after an alert failed: {exc}")
        log(f"alert {camera.get('host') or camera_id}: {kind}"
            + (f" at {score:.2f}" if score else "")
            + (f", volume {settings['volume']:.2f}" if not muted else " (muted: badged, not sounded)"))

    # -- reporting ---------------------------------------------------------- #

    def recent(self, seconds: float = 20.0) -> list[dict]:
        """Alerts young enough to badge a tile with."""
        cutoff = self.clock() - seconds
        with self.lock:
            return [entry for entry in self.history if entry["time"] >= cutoff]

    def status(self) -> dict:
        with self.lock:
            return {"counts": {camera_id: dict(kinds) for camera_id, kinds in self.counts.items()},
                    "rings": sum(sum(kinds.values()) for kinds in self.counts.values()),
                    "confirm_frames": CONFIRM_FRAMES, "cooldown_seconds": COOLDOWN}
