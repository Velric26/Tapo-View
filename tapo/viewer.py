"""The running viewer: cameras, recording, recognition and alerts, whoever is looking.

It knows nothing about HTTP; `tapo.web.server` puts it on a port. Everything that runs is
started, changed and stopped here.

Locks are always taken in this order: stop, activity, recording, config. `stop_lock` makes
changes wait for each other and for shutdown. The other three guard what callbacks from
worker threads read, so a worker is never joined while one of them is held.
"""

import os
import threading
import time
from collections.abc import Callable

from tapo import APP, BUILD_ID, VERSION, settings
from tapo.activity import Detections, merged
from tapo.alerts import Alerts
from tapo.audio import AudioRegistry
from tapo.capture import Registry
from tapo.collector import Collector
from tapo.config import (
    EVENTS_DB,
    display_settings,
    image_recognition_needed,
    recording_mode,
    resolved_min_motion,
    save_config,
    tile_log_settings,
)
from tapo.console import log
from tapo.constants import MONITOR_LANE
from tapo.detect.runner import DetectorRunner
from tapo.events_watch import EventWatcher
from tapo.listen import AlertListener
from tapo.monitor import Monitor
from tapo.onvif import rescan
from tapo.ptz import (
    ptz_move,
    ptz_shutdown,
    ptz_start,
    ptz_stop,
    ptz_supported,
    ptz_wait,
)
from tapo.recording import VideoRecorder
from tapo.recordings_store import RecordingStore
from tapo.store import Store
from tapo.web.recordings import RecordingsAPI
from tapo.web.review import Review


class UnknownCamera(Exception):
    """A request named a camera that is not configured."""


class Stopping(RuntimeError):
    def __init__(self) -> None:
        super().__init__("viewer is stopping")


class Viewer:
    def __init__(self, config: dict) -> None:
        import cv2

        # Camera workers already run concurrently. Avoid multiplying each
        # resize across all CPU cores; leave headroom for other applications.
        cv2.setNumThreads(1)
        self.config = config
        self.stop_lock = threading.Lock()
        self.activity_lock = threading.RLock()
        self.recording_lock = threading.RLock()
        self.config_lock = threading.RLock()
        self.review_lock = threading.RLock()
        self.stopping = threading.Event()
        self.registry = Registry(config)
        self.audio = AudioRegistry(config)
        ptz_start(config.get("cameras", []))
        self.revisions: dict[str, int] = {}     # per camera; bumped when its address changes
        self.pictures: dict[str, float] = {}    # each picture on a page: when it was last sent something
        self.detections = Detections()
        self.review: Review | None = None       # its own database connection, created on demand
        # OS-monotonic microseconds also order responses across service restarts.
        self.recognition_revision = time.monotonic_ns() // 1000
        self.view_only_draining = False
        self.video_store: RecordingStore | None = None
        self.video_api: RecordingsAPI | None = None
        self.video_recorder: VideoRecorder | None = None
        self.collector: Collector | None = None
        self.detector: DetectorRunner | None = None
        self.detector_store: Store | None = None
        self.watchers: list[EventWatcher] = []
        # The master controls runtime output, never the cameras' saved preferences.
        recognition = bool(config.get("detect", False))
        self.listener = AlertListener(config, self.audio, enabled=recognition)
        self.alerts = Alerts(config, notify=self._note_alert, listen=self.listener.alerted, enabled=recognition)
        if config.get("recording", False):
            self._start_recorder()
        # A background consumer needs its lane to run with no window open, so
        # monitoring holds it for the life of the process instead of idling out.
        self.monitor = Monitor(config, self.registry) if config.get("monitoring") else None
        if self.monitor is not None:
            self.monitor.start()
        if config.get("collect") or config.get("recording"):
            self._start_collector()
        if recognition:
            self._start_recognition()

    # -- what is running ---------------------------------------------------- #

    def status(self) -> dict:
        """Everything the page polls."""
        audio = self.audio.status()
        with self.activity_lock, self.config_lock:
            recognition = self.recognition_state()
            detector = self.detector if recognition["enabled"] else None
            cameras = self.registry.status()
            for entry in cameras:
                camera = self._camera(entry["id"])
                entry.update(self.camera_operation(camera), **self._policy(camera), revision=self.revisions.get(entry["id"], 0),
                             ptz=ptz_supported(camera),
                             audio=audio.get(entry["id"], {"state": "idle", "error": "", "clients": 0}))
            collecting = self.collector.status() if self.collector is not None else {"enabled": False}
        return {"app": APP.lower(), "version": VERSION, "build": BUILD_ID, "pid": os.getpid(), "cameras": cameras,
                "recognition": recognition, "alerts": self.alerts.status(),
                "listening": self.listener.status(),
                "monitoring": (self.monitor.status() if self.monitor is not None
                               else {"enabled": False, "lane": MONITOR_LANE, "cameras": {}}),
                "collecting": collecting,
                "recordings": self.recording_status(),
                # A model's status lock can be held throughout GPU inference, so it is
                # asked outside config_lock: disabling must still acknowledge.
                "detector": detector.status() if detector is not None else {"enabled": False},
                "review": self.review_counts(),
                "pictures": {ticket: round(time.monotonic() - sent, 1) for ticket, sent in self.pictures.copy().items()},
                "detections": self.detections.since(tile_log_settings(self.config)["seconds"] + 15)}

    def recognition_state(self) -> dict:
        # Settings readers already hold config_lock. Never take stop_lock here:
        # transitions take stop_lock before config_lock and join outside config_lock.
        with self.config_lock:
            detector = self.detector
            return {"enabled": bool(self.config.get("detect", False)),
                    "revision": self.recognition_revision,
                    "running": bool(detector is not None and detector.is_alive()
                                    and not self.stopping.is_set()),
                    "view_only": bool(
                        not any(self.config.get(key, False) for key in ("detect", "recording", "collect"))
                        and not self.view_only_draining and not self.stopping.is_set()
                        and detector is None and not self.watchers
                        and self.collector is None and self.video_recorder is None)}

    def camera_operation(self, camera: dict) -> dict:
        """Effective armed/loaded policy; callers hold config_lock."""
        detector = self.detector
        return {
            "operation_revision": self.recognition_revision,
            "recording_active": bool(self.config.get("recording", False)
                                     and recording_mode(camera) != "off"),
            "image_recognition_active": bool(
                self.config.get("detect", False) and image_recognition_needed(self.config, camera)
                and not self.stopping.is_set() and detector is not None
                and detector.camera_activity(str(camera["id"])))}

    def _policy(self, camera: dict) -> dict:
        """A camera's settings, with everything it inherits filled in."""
        mode, enabled = recording_mode(camera), bool(self.config.get("recording", False))
        return {"min_motion": resolved_min_motion(self.config, camera), "beep": bool(camera.get("beep", True)),
                "alerts": self.alerts.settings(camera), "recording": mode,
                "recording_enabled": enabled, "effective_recording": mode if enabled else "off"}

    def camera_settings(self, camera_id: str) -> dict:
        with self.activity_lock, self.config_lock:
            camera = self._camera(camera_id)
            return {**self.camera_operation(camera), **self._policy(camera), "id": camera["id"],
                    "name": camera.get("name") or camera.get("host", camera["id"]),
                    "recognition": self.recognition_state()}

    def _camera(self, camera_id: str) -> dict:
        camera = self.registry.cameras.get(camera_id)
        if camera is None:
            raise UnknownCamera(camera_id)
        return camera

    # -- changing it -------------------------------------------------------- #

    def _save(self, changes: dict) -> None:
        """To disk first, so that a failed save leaves the running settings as they were."""
        save_config({**self.config, **changes})
        self.config.update(changes)

    def _revise(self) -> None:
        self.recognition_revision = max(self.recognition_revision + 1, time.monotonic_ns() // 1000)

    def _check_running(self) -> None:
        if self.stopping.is_set():
            raise Stopping

    def configure_recognition(self, payload: dict) -> dict:
        if set(payload) != {"enabled"} or not isinstance(payload["enabled"], bool):
            raise ValueError("send only enabled: true or false")
        enabled = payload["enabled"]
        with self.stop_lock:
            self._check_running()
            with self.activity_lock, self.config_lock:
                if enabled == bool(self.config.get("detect", False)):
                    return self.recognition_state()
                self._save({"detect": enabled})
                self._revise()
                if not enabled and self.detector is not None:
                    self.detector.stop()
            if enabled:
                self._start_recognition()
            else:
                self._pause_recognition()
            return self.recognition_state()

    def configure_view_only(self, payload: dict) -> dict:
        """Save one safe preset, then retire every output producer before answering."""
        if payload:
            raise ValueError("send only an empty object")
        with self.stop_lock:
            self._check_running()
            with self.activity_lock, self.recording_lock, self.config_lock:
                changes = {"detect": False, "recording": False, "collect": False}
                if any(self.config.get(key, False) for key in changes):
                    self._save(changes)
                    self._revise()
                # Even an already-saved preset must retire leftover producers.
                # Status cannot claim completion while their stores/lanes drain.
                self.view_only_draining = True
                if self.detector is not None:
                    self.detector.stop()
            self._pause_recognition()
            self._stop_recording_producers()
            with self.config_lock:
                self.view_only_draining = False
                return self.recognition_state()

    def configure_camera(self, camera_id: str, payload: dict) -> dict:
        """Save a partial change to one camera, then apply it to what is running."""
        settings.check_camera(payload)
        with self.stop_lock:
            with self.activity_lock, self.recording_lock, self.config_lock:
                self._check_running()
                if not self.config.get("detect", False) and set(payload) & settings.NOTIFICATIONS:
                    raise ValueError("notification settings cannot change while recognition is off")
                camera = self._camera(camera_id)
                replacement = settings.changed_camera(camera, payload)
                before = self._policy(camera)
                save_config({**self.config, "cameras": [
                    replacement if str(entry["id"]) == camera_id else entry
                    for entry in self.config.get("cameras", [])]})
                camera.update(replacement)      # keep the dict that every live consumer holds
                if self._policy(camera) != before:
                    self._revise()
                recorder = self.video_recorder if "recording" in payload else None
                if self.detector is not None:
                    self.detector.reconcile()
            if recorder is not None:
                recorder.configure_camera(camera)
            if payload.get("beep") is False:
                self.listener.cancel(camera_id)
            self._reconcile_motion_monitor()
            return self.camera_settings(camera_id)

    def configure_recordings(self, payload: dict) -> None:
        """Apply the recording master switch and one shared disk allowance."""
        changes = settings.recording_changes(payload)
        with self.stop_lock:
            retired = None
            with self.activity_lock, self.recording_lock, self.config_lock:
                self._check_running()
                was_enabled = bool(self.config.get("recording", False))
                self._save(changes)
                enabled = bool(self.config.get("recording", False))
                if enabled != was_enabled:
                    self._revise()
                self.recordings_api().store.set_limits(float(self.config.get("recording_max_gb", 100)),
                                                       float(self.config.get("recording_reserve_gb", 5)))
                if not enabled:
                    retired, self.video_recorder = self.video_recorder, None
                elif self.video_recorder is None:
                    self._start_recorder()
                    if self.collector is None:
                        self._start_collector()
                if self.collector is not None:
                    self.collector.recording = self.video_recorder
                if self.detector is not None:
                    if self.collector is not None:
                        self.detector.busy = self.collector.busy
                    self.detector.reconcile()
            if retired is not None:
                retired.stop()
            self._reconcile_motion_monitor()

    def configure_display(self, payload: dict) -> dict:
        changes = settings.display_changes(payload)
        with self.config_lock:
            self._save(changes)
            return display_settings(self.config)

    def configure_layout(self, payload: dict) -> dict:
        with self.config_lock:
            self._save(settings.layout_changes(self.config.get("cameras", []), payload))
            order = [camera["id"] for camera in self.config["cameras"]]
            log("layout saved: " + ", ".join(map(str, order)))
            return {"ok": True, "order": order}

    def move_camera(self, camera_id: str, payload: dict) -> dict:
        """Continuous move while the button is held; {x:0,y:0} stops."""
        camera = self._camera(camera_id)
        try:
            x, y = (max(-1.0, min(1.0, float(payload.get(axis, 0.0)))) for axis in ("x", "y"))
        except (TypeError, ValueError):
            raise ValueError('body must be JSON like {"x": 0.5, "y": 0}') from None
        ok = ptz_stop(camera) if x == 0 and y == 0 else ptz_move(camera, x, y)
        return {"ok": bool(ok), "x": x, "y": y}

    def find_cameras(self) -> dict:
        """Scan the network again and re-point cameras that changed address.

        Only cameras that actually moved are disconnected; the ones already
        answering stay streaming, so this is invisible for healthy cameras.
        """
        with self.config_lock:
            before = {str(camera["id"]): dict(camera) for camera in self.config.get("cameras", [])}
        snapshot = {**self.config, "cameras": [dict(camera) for camera in before.values()]}
        report = rescan(snapshot)               # network work never holds the settings write lock
        learned = {str(camera["id"]): {
            key: camera[key] for key in ("host", "mac", "model", "serial", "firmware")
            if key in camera and camera[key] != before[str(camera["id"])].get(key)}
            for camera in snapshot["cameras"]}
        with self.config_lock:
            cameras = self.config.get("cameras", [])
            save_config({**self.config, "cameras": [
                {**camera, **learned.get(str(camera["id"]), {})} for camera in cameras]})
            for camera in cameras:
                camera.update(learned.get(str(camera["id"]), {}))
        for entry in report["moved"]:
            camera_id = str(entry["id"])
            self.registry.drop(camera_id)
            self.audio.drop(camera_id)
            self.revisions[camera_id] = self.revisions.get(camera_id, 0) + 1
        log(f"rescan: {len(report['present'])}/{len(before)} present, "
            f"moved {[entry['to'] for entry in report['moved']]}, "
            f"missing {[entry['id'] for entry in report['missing']]}")
        return {"ok": True, **report}

    # -- recording ---------------------------------------------------------- #

    def recordings_api(self) -> RecordingsAPI:
        with self.recording_lock:
            if self.video_api is None:
                self.video_store = RecordingStore(self.config)
                self.video_api = RecordingsAPI(self.video_store, self.config)
            return self.video_api

    def recording_status(self) -> dict:
        with self.recording_lock:
            if self.video_store is None:
                return {"enabled": False, "cameras": {}, "storage": None}
            return {"enabled": self.video_recorder is not None,
                    "cameras": self.video_recorder.status() if self.video_recorder else {},
                    "storage": self.video_store.status()}

    def _start_recorder(self) -> None:
        self.video_recorder = VideoRecorder(self.config, self.registry, self.recordings_api().store)
        self.video_recorder.start()

    def _start_collector(self) -> None:
        """The motion watcher. It also keeps JPEG evidence, but only while Review is on."""
        self.collector = Collector(
            self.config, self.registry, alerts=self.alerts, recording=self.video_recorder,
            evidence=bool(self.config.get("review_enabled", False) and self.config.get("collect")),
            activity_lock=self.activity_lock)
        self.collector.start()

    def _stop_recording_producers(self) -> None:
        """Detach under the publication barrier; drain without callback locks."""
        with self.activity_lock, self.recording_lock, self.config_lock:
            collector, self.collector = self.collector, None
            recorder, self.video_recorder = self.video_recorder, None
            if collector is not None:
                collector.recording = None
        try:
            if collector is not None:
                collector.stop()
        finally:
            if recorder is not None:
                recorder.stop()

    # -- recognition -------------------------------------------------------- #

    def _start_recognition(self) -> None:
        """Create fresh producers, retaining the existing model/GPU/cadence choices."""
        self.listener.set_enabled(True)
        self.alerts.set_enabled(True)
        self._reconcile_motion_monitor()
        with self.activity_lock, self.recording_lock, self.config_lock:
            detector = DetectorRunner(self.config, self.registry, alerts=self.alerts,
                                      busy=self.collector.busy if self.collector else None,
                                      observe=self._record_objects, activity_lock=self.activity_lock)
            if self.config.get("review_enabled", False):
                if self.collector is not None and self.collector.store is not None:
                    detector.store = self.collector.store
                else:
                    self.detector_store = Store(self.config)
                    detector.store = self.detector_store
                    detector.owns_store = True
            self.detector = detector
            detector.start()
            self.watchers = ([EventWatcher(camera, self)
                              for camera in self.config.get("cameras", [])]
                             if self.config.get("camera_events", True) else [])
            for watcher in self.watchers:
                watcher.start()

    def _pause_recognition(self) -> None:
        """Drain output first, then join producers before closing their owned store."""
        self.alerts.set_enabled(False)
        self.listener.set_enabled(False)
        with self.config_lock:
            detector, self.detector = self.detector, None
            watchers, self.watchers = self.watchers, []
        if detector is not None:
            detector.stop()
        for watcher in watchers:
            watcher.stop()
        if detector is not None:
            detector.join()
        for watcher in watchers:
            watcher.join()
        if self.detector_store is not None:
            self.detector_store.close()
            self.detector_store = None
        self._reconcile_motion_monitor()
        self.detections.clear()

    def _reconcile_motion_monitor(self) -> None:
        """Keep notification-only analysis demand-driven; lifecycle writers hold stop_lock."""
        retired = None
        with self.activity_lock, self.recording_lock, self.config_lock:
            if self.config.get("recording", False) or self.config.get("collect", False):
                if self.collector is not None:
                    self.collector.reconcile()
                return
            needed = (self.config.get("detect", False) and not self.stopping.is_set()
                      and any(self.alerts.settings(camera)["motion"]
                              for camera in self.config.get("cameras", [])))
            if needed and self.collector is None:
                self._start_collector()
            elif not needed:
                retired, self.collector = self.collector, None
            if self.collector is not None:
                self.collector.reconcile()
            if self.detector is not None:
                self.detector.busy = self.collector.busy if self.collector else (lambda camera_id: False)
        if retired is not None:
            retired.stop()

    def _record_objects(self, camera: dict, found: list[dict], when: float, valid_for: float) -> None:
        """Only current recognition can label video; motion recording stays independent."""
        with self.alerts.dispatch_lock:
            if not self.alerts.enabled or self.stopping.is_set():
                return
            with self.recording_lock:
                recorder = self.video_recorder
                if recorder is None:
                    return
                scores = self.alerts.settings(camera)["scores"]
                kinds = set()
                for item in found:
                    label = item["class"]
                    if label in scores and item["score"] >= scores[label]:
                        kinds.add("person" if label == "person" else "pet")
                for kind in kinds:
                    recorder.observe(camera, kind, when, when + valid_for)

    # -- alerts and activity ------------------------------------------------ #

    def _note_alert(self, camera: dict, kind: str, score: float, at: float) -> None:
        """A local alert happened: badge the tile, log it, and write it down.

        Called for every alert, muted or not - muting means the PC keeps quiet, not
        that the tile hides what it saw. Written to the store as well, because the
        alert economy (how often this rings, and how often it is wrong) can only be
        measured from what was actually rung.
        """
        with self.alerts.dispatch_lock:
            if not self.alerts.enabled or self.stopping.is_set():
                return
            self._note(camera, kind, score, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at)))
            if not self.config.get("review_enabled", False):
                return
            try:
                with self.review_lock:
                    if not self.stopping.is_set():
                        self.review_api().store.record_alert(str(camera.get("id")), kind, score, at)
            except Exception as error:                    # bookkeeping must never break an alert
                log(f"could not record an alert: {error!r}")

    def record_camera_event(self, camera: dict, event: dict, ring: Callable[[], None]) -> None:
        """Camera-side publication and its beep share the local alert pause barrier."""
        with self.alerts.dispatch_lock:
            if not self.alerts.enabled or self.stopping.is_set():
                return
            self._note(camera, event["kind"], event.get("score") or 0.0, event.get("at") or "")
            ring()

    def _note(self, camera: dict, kind: str, score: float, at: str) -> None:
        entry = self.detections.add(camera, kind, score, at)
        log(f"event {entry['host']}: {entry['kind']}")

    def recent_activity(self, hours: float = 24.0, limit: int = 30) -> list[dict]:
        """What the cameras saw lately, newest first, for the Live page's side panel.

        Recorded detections open as footage. Alerts from this run fill in for cameras
        that are not recording.
        """
        now = time.time()
        cameras = [str(camera["id"]) for camera in self.config.get("cameras", [])]
        with self.recording_lock:
            self._check_running()
            store = self.recordings_api().store
            found = [{"camera": camera_id, "kind": event["kind"], "start": event["start"],
                      "end": event["end"], "footage": True}
                     for camera_id in cameras
                     for event in store.timeline_data(camera_id, now - hours * 3600, now)["events"]]
        found += [{"camera": str(entry["id"]), "kind": entry["kind"], "start": entry["time"],
                   "end": entry["time"], "footage": False}
                  for entry in self.detections.since(hours * 3600) if str(entry["id"]) in cameras]
        return merged(found, limit)

    # -- review ------------------------------------------------------------- #

    def review_api(self) -> Review:
        """The review API, over its own database connection.

        Created on first use, so reviewing works whether or not collection is
        running, and so a viewer that is never opened never opens the database.
        """
        with self.review_lock:
            if not self.config.get("review_enabled", False):
                raise ValueError("Review is disabled")
            if self.review is None:
                self.review = Review(Store(self.config))
            return self.review

    def review_counts(self) -> dict:
        """How many events wait to be judged, for the link on the live page."""
        nothing = {"total": 0, "reviewed": 0, "unreviewed": 0, "judged": 0, "nothing": 0,
                   "cameras": [], "states": []}
        if not self.config.get("review_enabled", False):
            return {"enabled": False, **nothing}
        with self.review_lock:
            if self.stopping.is_set() or not EVENTS_DB.exists():
                return nothing
            return self.review_api().store.review_summary()

    # -- the end ------------------------------------------------------------ #

    def stop(self) -> None:
        """Stop everything once. Recordings are finished before anything can keep it waiting."""
        with self.stop_lock:
            if self.stopping.is_set():
                return
            self.stopping.set()
            cameras = self.config.get("cameras", [])
            ptz_shutdown(cameras)           # motors first, but waiting for them comes last
            self._pause_recognition()
            self._stop_recording_producers()
            with self.recording_lock:
                api, self.video_api = self.video_api, None
                store, self.video_store = self.video_store, None
            if api is not None:
                api.close()
            if store is not None:
                store.close()
            if self.monitor is not None:
                self.monitor.stop()
            self.registry.stop_all()
            self.listener.stop()
            self.audio.stop_all()
            with self.review_lock:
                if self.review is not None:
                    self.review.store.close()
                    self.review = None
            # A camera that lost power mid-move can keep this waiting for hours.
            ptz_wait(cameras)
