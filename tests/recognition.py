"""Switching recognition on and off, for one camera and for all."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from tapo import config as app_config
from tapo.alerts import Alerts
from tapo.detect.runner import DetectorRunner
from tapo.web.server import ViewerServer
from tests.common import (
    FakeCapture,
    check,
    get,
    patch_globals,
    raw_anchors,
    store_is_closed,
)

if TYPE_CHECKING:

    import numpy as np
    from numpy.typing import NDArray


def check_camera_recognition_demand() -> None:
    """Unused cameras release analysis leases and cannot publish late GPU results."""
    print("\nPer-camera image recognition demand")
    from unittest.mock import patch

    import numpy as np

    from tapo.config import image_recognition_needed

    for global_recording, bell, mode, expected in (
            (False, False, "off", False), (True, False, "off", False),
            (False, False, "always", False), (False, False, "motion", False),
            (True, False, "motion", True), (True, False, "always", True),
            (False, True, "off", True), (True, True, "off", True)):
        check(f"camera analysis demand respects bell={bell}, master={global_recording}, mode={mode}",
              image_recognition_needed({"recording": global_recording},
                                       {"beep": bell, "recording": mode}) is expected)

    class Registry:
        def __init__(self, sources: dict[tuple[str, str], FakeCapture]) -> None:
            self.sources = sources
            self.held: dict[tuple[str, str], FakeCapture] = {}
            self.acquired: list[tuple[str, str]] = []

        def acquire(self, camera_id: str, lane: str) -> FakeCapture | None:
            key = (camera_id, lane)
            self.acquired.append(key)
            source = self.sources.get(key)
            if source is not None:
                self.held[key] = source
            return source

        def release(self, capture: FakeCapture) -> None:
            for key, held in tuple(self.held.items()):
                if held is capture:
                    self.held.pop(key)

        def is_current(self, capture: FakeCapture) -> bool:
            return any(source is capture for source in self.sources.values())

    class Model:
        name = "demand-fixture"
        loaded = True
        error = ""
        input_size: tuple[int, int] = (416, 416)

        def __init__(self) -> None:
            self.calls = 0

        def load(self) -> bool:
            return self.loaded

        def run(self, tensor: NDArray[np.float32]) -> NDArray[np.float32]:
            self.calls += 1
            return raw_anchors(self.input_size, [(10 * (416 // 8) + 10, (40.0, 20.0), 0.95)])

        def status(self) -> dict:
            return {"model": self.name, "loaded": True, "error": "", "inferences": self.calls,
                    "milliseconds_per_inference": 0.0}

    class Evidence:
        def __init__(self) -> None:
            self.observations: list[str] = []
            self.predictions: list[str] = []

        def enforce(self) -> int:
            return 0

        def record_observation(self, camera: str, when: float, model: str = "",
                               interval: float = 1.0) -> None:
            self.observations.append(camera)

        def add_predictions(self, camera: str, when: float, shape: tuple[int, ...],
                            boxes: list[dict], model: str = "") -> int:
            self.predictions.append(camera)
            return len(boxes)

    low = np.full((360, 640, 3), 80, dtype=np.uint8)
    high = np.full((720, 1280, 3), 80, dtype=np.uint8)
    cameras = [{"id": "quiet", "beep": False, "recording": "off"},
               {"id": "recorded", "beep": False, "recording": "motion"},
               {"id": "audible", "beep": True, "recording": "off"}]
    sources = {(camera["id"], lane): FakeCapture([
        (high if lane == "hi" else low, sequence, time.monotonic(), 0)
        for sequence in (1, 2, 3, 4)]) for camera in cameras for lane in ("lo", "hi")}
    registry = Registry(sources)
    config = {"cameras": cameras, "recording": True, "review_enabled": True}
    observations: list[str] = []
    runner = DetectorRunner(config, registry, busy=lambda camera_id: True,
                            observe=lambda camera, found, when, interval: observations.append(camera["id"]))
    model = Model()
    runner.model = runner.event_model = model
    evidence = Evidence()
    runner.store = evidence
    runner._look(cameras[0])
    runner._zoom_look(cameras[0], time.time())
    check("bell Off plus recording Off does no acquisition, inference or evidence work",
          model.calls == 0 and registry.acquired == [] and evidence.observations == [])
    runner._look(cameras[1])
    runner._zoom_look(cameras[1], time.time())
    runner._look(cameras[2])
    check("recording demand and an unmuted bell each permit real decoded recognition",
          runner.status()["cameras"]["recorded"]["frames"] == 1
          and runner.status()["cameras"]["recorded"]["zoom_frames"] == 1
          and runner.status()["cameras"]["audible"]["last_boxes"][0]["class"] == "person")
    before = model.calls
    cameras[1]["recording"] = "off"
    runner.reconcile()
    runner._look(cameras[1])
    runner._zoom_look(cameras[1], time.time())
    check("ending recording demand releases only that camera's LO and HD analysis leases",
          ("recorded", "lo") not in registry.held and ("recorded", "hi") not in registry.held
          and ("audible", "lo") in registry.held and model.calls == before
          and runner.status()["cameras"]["recorded"]["last_boxes"] == [])
    cameras[1]["beep"] = True
    runner.reconcile()
    runner._look(cameras[1])
    check("unmuting resumes the camera with a fresh lease and preserves its counter history",
          ("recorded", "lo") in registry.held
          and runner.status()["cameras"]["recorded"]["frames"] == 2)
    cameras[1]["beep"] = False
    cameras[1]["recording"] = "always"
    runner.reconcile()
    runner._look(cameras[1])
    config["recording"] = False
    runner.reconcile()
    before = model.calls
    runner._look(cameras[1])
    runner._look(cameras[2])
    check("global recording Off pauses a muted camera but not an audible neighbor",
          ("recorded", "lo") not in registry.held and ("audible", "lo") in registry.held
          and model.calls == before + 1)
    cameras[0]["beep"] = True
    runner.reconcile()
    entered = threading.Event()
    release = threading.Event()
    failures: list[str] = []
    frozen_observations = list(evidence.observations)
    frozen_predictions = list(evidence.predictions)
    frozen_labels = list(observations)

    def blocked_gpu(tensor):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("camera GPU barrier was not released")
        return raw_anchors(model.input_size, [(10 * (416 // 8) + 10, (40.0, 20.0), 0.95)])

    def delayed_look():
        try:
            runner._look(cameras[0])
        except Exception as error:
            failures.append(str(error))

    with patch.object(model, "run", side_effect=blocked_gpu):
        worker = threading.Thread(target=delayed_look, daemon=True)
        worker.start()
        try:
            assert entered.wait(5), "recognition never entered the held inference"
            cameras[0]["beep"] = False
            runner.reconcile()
            check("a demand change does not wait on an already-started GPU call",
                  worker.is_alive() and ("quiet", "lo") not in registry.held)
        finally:
            release.set()
            worker.join(10)
    check("the retired GPU result cannot update counters, boxes, evidence or recording labels",
          not worker.is_alive() and failures == []
          and runner.status()["cameras"]["quiet"]["frames"] == 0
          and runner.status()["cameras"]["quiet"]["last_boxes"] == []
          and evidence.observations == frozen_observations
          and evidence.predictions == frozen_predictions and observations == frozen_labels)
    runner.stop()


def check_camera_operation_settings(scratch: Path) -> None:
    """Camera/master API writes reconcile effective state without cross-camera pauses."""
    print("\nCamera operation settings")
    from copy import deepcopy
    from unittest.mock import patch

    from tapo import viewer
    from tapo.detect.model import Detector

    if not Detector().path.is_file():
        print("note: installed model absent; skipping actual camera operation lifecycle")
        return
    restore = patch_globals(CONFIG_PATH=scratch / "camera-operation.json",
                            EVENTS_DB=scratch / "camera-operation-events.db",
                            EVENTS_DIR=scratch / "camera-operation-events",
                            LISTEN_DIR=scratch / "camera-operation-listen",
                            LOG_PATH=scratch / "camera-operation.log")
    cameras = [{"id": "unused", "name": "Unused", "host": "192.0.2.1",
                "beep": False, "recording": "off"},
               {"id": "wanted", "name": "Wanted", "host": "192.0.2.2",
                "beep": True, "recording": "off"}]
    config = {"cameras": cameras, "detect": True, "detect_provider": "cpu",
              "recording": True, "recording_max_gb": 1, "recording_reserve_gb": 0,
              "camera_events": False, "collect": False, "review_enabled": False}
    server = None
    with patch("tapo.capture.Registry.acquire", return_value=None):
        try:
            app_config.save_config(config)
            server = ViewerServer(config, ("127.0.0.1", 0))
            threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"

            def post(path, payload):
                request = urllib.request.Request(base + path, method="POST",
                    data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(request, timeout=15) as response:
                        return response.status, json.load(response)
                except urllib.error.HTTPError as error:
                    return error.code, json.loads(error.read() or b"{}")

            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not server.viewer.camera_operation(cameras[1])["image_recognition_active"]:
                time.sleep(0.01)
            initial = server.viewer.camera_operation(cameras[1])
            check("live camera state reports only demanded, loaded image recognition",
                  initial["image_recognition_active"] and not initial["recording_active"]
                  and not server.viewer.camera_operation(cameras[0])["image_recognition_active"])
            before = deepcopy(cameras[1])
            previous_revision = initial["operation_revision"]
            with patch.object(viewer, "save_config", side_effect=OSError("camera operation disk failure")):
                status, _ = post("/api/cameras/wanted/settings", {"beep": False})
            check("failed camera persistence cannot suspend recognition or alter its revision",
                  status == 500 and cameras[1] == before
                  and server.viewer.camera_operation(cameras[1]) == initial)
            status, muted = post("/api/cameras/wanted/settings", {"beep": False})
            check("bell mute acknowledges actual camera pause with a fresh operation revision",
                  status == 200 and not muted["image_recognition_active"]
                  and not muted["recording_active"] and muted["operation_revision"] > previous_revision)
            status, armed = post("/api/cameras/wanted/settings", {"recording": "motion"})
            check("enabling movement recording resumes a muted camera without requiring a motion event",
                  status == 200 and armed["recording_active"] and armed["image_recognition_active"])
            status, _ = post("/api/recordings/settings", {"enabled": False})
            disabled_master = server.viewer.camera_operation(cameras[1])
            check("the recording master overrides stored camera mode and image-analysis demand",
                  status == 200 and cameras[1]["recording"] == "motion"
                  and not disabled_master["recording_active"]
                  and not disabled_master["image_recognition_active"])
            status, _ = post("/api/cameras/wanted/settings", {"beep": True})
            check("an unmuted bell resumes image recognition even with recording master Off",
                  status == 200 and server.viewer.camera_operation(cameras[1])["image_recognition_active"]
                  and not server.viewer.camera_operation(cameras[1])["recording_active"])
            status, _ = post("/api/recordings/settings", {"enabled": True})
            neighbor_before = deepcopy(cameras[1])
            status, unused = post("/api/cameras/unused/settings", {"beep": True})
            check("one camera's activation leaves its neighbor and all saved model choices unchanged",
                  status == 200 and unused["image_recognition_active"]
                  and cameras[1] == neighbor_before and config["detect_provider"] == "cpu")
            status, _ = post("/api/recognition", {"enabled": False})
            paused = server.viewer.camera_operation(cameras[1])
            check("the global Recognition master forces IR Off while armed recording remains On",
                  status == 200 and paused["recording_active"] and not paused["image_recognition_active"])
        finally:
            try:
                if server is not None:
                    server.stop()
                    server.server_close()
            finally:
                restore()


def check_recognition_toggle(scratch: Path) -> None:
    """A saved master pauses workers/output, not camera notification choices."""
    print("\nRecognition master")
    from copy import deepcopy
    from unittest.mock import patch

    from tapo import viewer
    from tapo.detect.model import Detector

    if not Detector().path.is_file():
        print("note: installed model absent; skipping real recognition lifecycle checks")
        return
    restore = patch_globals(CONFIG_PATH=scratch / "recognition.json",
                            EVENTS_DB=scratch / "recognition-events.db",
                            EVENTS_DIR=scratch / "recognition-events",
                            LISTEN_DIR=scratch / "recognition-listen",
                            LOG_PATH=scratch / "recognition.log")
    camera = {"id": "recognition", "name": "Recognition fixture", "host": "192.0.2.1",
              "recording": "motion", "beep": True,
              "alerts": {"motion": True, "person": True, "pet": False, "volume": 0.35,
                         "scores": {"person": 0.8, "dog": 0.45, "cat": 0.55}}}
    config = {"cameras": [camera], "detect": True, "detect_provider": "cpu",
              "camera_events": False, "review_enabled": True, "collect": False,
              "recording": True, "recording_max_gb": 1, "recording_reserve_gb": 0,
              "store_reserve_gb": 0, "alert_listen": False}
    server = None
    release_dispatch = threading.Event()
    dispatch = pause_worker = None
    with patch("tapo.capture.Registry.acquire", return_value=None):
        try:
            app_config.save_config(config)
            saved_camera = deepcopy(json.loads(app_config.CONFIG_PATH.read_text())["cameras"][0])
            server = ViewerServer(config, ("127.0.0.1", 0))
            threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"

            def post(path, payload):
                request = urllib.request.Request(base + path, method="POST",
                    data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(request, timeout=15) as response:
                        return response.status, json.load(response)
                except urllib.error.HTTPError as error:
                    return error.code, json.loads(error.read() or b"{}")

            initial = json.loads(get(base + "/api/recognition")[1])
            original_detector = server.viewer.detector
            owned_store = server.viewer.detector_store
            recorder = server.viewer.video_recorder
            check("recognition starts enabled with an actual worker",
                  initial["enabled"] and initial["running"] and original_detector is not None)
            for invalid in ({}, {"enabled": "false"}, {"enabled": 0},
                            {"enabled": False, "extra": True}):
                status, _ = post("/api/recognition", invalid)
                check(f"invalid recognition payload {invalid} is rejected atomically",
                      status == 400 and server.viewer.detector is original_detector and config["detect"])
            before_failure = app_config.CONFIG_PATH.read_bytes()
            with patch.object(viewer, "save_config", side_effect=OSError("recognition disk failure")):
                status, _ = post("/api/recognition", {"enabled": False})
            check("failed master persistence leaves recognition and preferences untouched",
                  status == 500 and config["detect"] and server.viewer.alerts.enabled
                  and server.viewer.detector is original_detector
                  and app_config.CONFIG_PATH.read_bytes() == before_failure)
            status, paused = post("/api/recognition", {"enabled": False})
            assert original_detector is not None
            assert owned_store is not None
            check("Off waits for its worker and closes only its owned evidence store",
                  status == 200 and not paused["enabled"] and not paused["running"]
                  and server.viewer.detector is None and not original_detector.is_alive()
                  and store_is_closed(owned_store))
            assert recorder is not None
            check("Off leaves the native recording manager alive and its settings unchanged",
                  server.viewer.video_recorder is recorder and not recorder.stopped
                  and json.loads(app_config.CONFIG_PATH.read_text())["cameras"][0] == saved_camera)
            for payload in ({"person": False}, {"beep": False}, {"volume": 0.1},
                            {"scores": {"person": 0.2}}, {"recording": "off", "motion": False}):
                status, _ = post("/api/cameras/recognition/settings", payload)
                check(f"paused notification write {payload} cannot overwrite saved choices",
                      status == 400
                      and json.loads(app_config.CONFIG_PATH.read_text())["cameras"][0] == saved_camera)
            _, settings_body = get(base + "/api/cameras/recognition/settings")
            settings = json.loads(settings_body)
            check("paused settings still report the saved notification selections",
                  not settings["recognition"]["enabled"] and settings["beep"]
                  and settings["alerts"]["person"] and not settings["alerts"]["pet"]
                  and settings["alerts"]["volume"] == 0.35)
            status, _ = post("/api/cameras/recognition/settings",
                             {"min_motion": 2.5, "recording": "motion"})
            check("recording settings remain editable while recognition is paused",
                  status == 200 and camera["min_motion"] == 2.5
                  and camera["alerts"] == saved_camera["alerts"] and camera["beep"])
            notifications = []
            server.viewer.record_camera_event(camera, {"kind": "person"}, lambda: notifications.append("camera"))
            server.viewer._note_alert(camera, "person", 0.99, time.time())
            with patch.object(recorder, "observe", side_effect=lambda *args: notifications.append("label")):
                server.viewer._record_objects(camera, [{"class": "person", "score": 0.99}], time.time(), 1)
            check("late camera/local recognition callbacks cannot publish while Off",
                  notifications == [] and server.viewer.detections.since(60) == [])
            status, resumed = post("/api/recognition", {"enabled": True})
            fresh_detector = server.viewer.detector
            check("On creates a fresh worker with the original notification choices",
                  status == 200 and resumed["enabled"] and resumed["running"]
                  and fresh_detector is not None and fresh_detector is not original_detector
                  and server.viewer.alerts.settings(camera)["person"]
                  and not server.viewer.alerts.settings(camera)["pet"]
                  and server.viewer.alerts.settings(camera)["volume"] == 0.35)
            status, same = post("/api/recognition", {"enabled": True})
            check("an idempotent On request does not duplicate workers or advance revision",
                  status == 200 and same["revision"] == resumed["revision"]
                  and server.viewer.detector is fresh_detector)

            entered = threading.Event()
            saved_pause = threading.Event()
            pause_finished = threading.Event()
            pause_results = []

            def hold_tone(_volume):
                entered.set()
                if not release_dispatch.wait(10):
                    raise TimeoutError("recognition dispatch barrier was not released")

            server.viewer.alerts.ring = hold_tone
            dispatch = threading.Thread(target=server.viewer.alerts.motion, args=(camera,), daemon=True)
            dispatch.start()
            assert entered.wait(5), "motion notification never entered its actual dispatch"
            real_save = viewer.save_config

            def announce_save(candidate):
                real_save(candidate)
                saved_pause.set()

            def pause_request():
                pause_results.append(post("/api/recognition", {"enabled": False}))
                pause_finished.set()

            with patch.object(viewer, "save_config", side_effect=announce_save):
                pause_worker = threading.Thread(target=pause_request, daemon=True)
                pause_worker.start()
                assert saved_pause.wait(5), "pause never reached its persistence boundary"
                check("Off cannot acknowledge while an earlier notification is still dispatching",
                      not pause_finished.is_set())
                release_dispatch.set()
                dispatch.join(10)
                pause_worker.join(10)
            check("Off drains in-flight output before successful acknowledgement",
                  not dispatch.is_alive() and not pause_worker.is_alive()
                  and pause_results[0][0] == 200 and not pause_results[0][1]["running"])
            saved_off = app_config.load_config()
            assert not saved_off["detect"]
            server.stop()
            server.server_close()
            server = ViewerServer(saved_off, ("127.0.0.1", 0))
            threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            check("saved Off survives restart without creating a recognition worker",
                  server.viewer.detector is None and not server.viewer.recognition_state()["enabled"]
                  and saved_off["cameras"][0]["alerts"] == saved_camera["alerts"])
            check("an existing page cannot reject recognition state from a restarted service",
                  server.viewer.recognition_state()["revision"] > pause_results[0][1]["revision"])
            status, restored = post("/api/recognition", {"enabled": True})
            check("recognition and saved notifications resume after an Off restart",
                  status == 200 and restored["running"] and restored["enabled"]
                  and saved_off["cameras"][0]["beep"]
                  and saved_off["cameras"][0]["alerts"] == saved_camera["alerts"])
            # A shared Collector store must remain open when only recognition stops.
            server.stop()
            server.server_close()
            shared_config = {**saved_off, "detect": True, "collect": True, "recording": False}
            server = ViewerServer(shared_config, ("127.0.0.1", 0))
            threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
            assert server.viewer.collector is not None and server.viewer.collector.store is not None
            shared_store = server.viewer.collector.store
            server.viewer.configure_recognition({"enabled": False})
            check("recognition Off does not close collection's shared evidence store",
                  not store_is_closed(shared_store) and server.viewer.collector.is_alive())
        finally:
            release_dispatch.set()
            for worker in (dispatch, pause_worker):
                if worker is not None:
                    worker.join(10)
            try:
                if server is not None:
                    server.stop()
                    server.server_close()
            finally:
                restore()


def check_recognition_output_pause(scratch: Path) -> None:
    """Reversible pause cancels real PCM workers and invalidates tentative sightings."""
    print("\nRecognition output pause")
    import array
    from types import SimpleNamespace
    from unittest.mock import patch

    from tapo.listen import AlertListener, SoundOutput

    clock = [1000.0]
    camera = {"id": "pause", "beep": True,
              "alerts": {"motion": True, "person": True, "pet": False}}
    sounded = []
    policy = Alerts({}, ring=lambda volume: sounded.append(volume), clock=lambda: clock[0])
    person = [{"class": "person", "score": 0.99, "box": [0.1, 0.1, 0.2, 0.4]}]
    policy.predictions(camera, person)
    policy.set_enabled(False)
    clock[0] += 1
    policy.predictions(camera, person)
    policy.set_enabled(True)
    policy.predictions(camera, person)
    check("a partial confirmation cannot cross recognition pause/resume",
          sounded == [] and policy.settings(camera)["person"])
    clock[0] += 1
    policy.predictions(camera, person)
    check("fresh confirmation rings after resume without changing saved preferences",
          sounded == [0.6] and camera["alerts"]["person"] and not camera["alerts"]["pet"])
    clock[0] += 100
    policy.set_enabled(False)
    clock[0] += 1
    policy.set_enabled(True)
    check("a delayed motion trigger from before resume cannot ring afterward",
          not policy.motion(camera, at=clock[0] - 1) and sounded == [0.6])

    pcm = array.array("h", [1000] * 4000).tobytes()
    played = threading.Event()
    released = []
    source = SimpleNamespace(copy_read=lambda cursor, timeout=0.25: pcm,
                             stopped=threading.Event(), label="pause/audio")
    audio = SimpleNamespace(acquire=lambda camera_id: source,
                            release=lambda captured: released.append(captured),
                            is_current=lambda captured: captured is source)
    with patch("tapo.listen.LISTEN_DIR", scratch / "recognition-pcm"):
        listener = AlertListener({"alert_listen_seconds": 15}, audio,
                                 play=lambda path: played.set(), stop_play=lambda: None,
                                 output=SoundOutput())
        try:
            listener.alerted(camera, "person", 0.99, time.time())
            assert played.wait(5), "automatic PCM never started"
            listener.set_enabled(False)
            check("recognition pause cancels PCM, joins workers and releases its microphone",
                  listener.status()["playing"] == {} and released == [source]
                  and not listener._workers and not listener._files)
            played.clear()
            listener.set_enabled(True)
            listener.alerted(camera, "person", 0.99, time.time())
            assert played.wait(5), "automatic PCM did not resume"
            listener.set_enabled(False)
            check("automatic listening resumes with retained counters and no stale ownership",
                  listener.status()["listens"] == {"pause": 2}
                  and released == [source, source] and not listener._workers)
        finally:
            listener.stop()


def check_view_only(scratch: Path) -> None:
    """The saved preset drains every producer without deleting history/preferences."""
    print("\nView-only preset")
    from copy import deepcopy
    from unittest.mock import patch

    import av
    import numpy as np

    from tapo import viewer

    restore = patch_globals(CONFIG_PATH=scratch / "view-only.json",
                            EVENTS_DB=scratch / "view-only-events.db",
                            EVENTS_DIR=scratch / "view-only-events",
                            LISTEN_DIR=scratch / "view-only-listen",
                            LOG_PATH=scratch / "view-only.log")
    camera = {"id": "view-only", "name": "View-only fixture", "host": "192.0.2.1",
              "beep": True, "recording": "motion",
              "alerts": {"motion": True, "person": True, "pet": False, "volume": 0.35}}
    config = {"cameras": [camera], "detect": True, "detect_provider": "cpu",
              "recording": True, "recording_max_gb": 1, "recording_reserve_gb": 0,
              "collect": True, "review_enabled": True, "camera_events": False,
              "store_reserve_gb": 0, "alert_listen": False}
    server = None
    with patch("tapo.capture.Registry.acquire", return_value=None):
        try:
            app_config.save_config(config)
            saved_cameras = deepcopy(json.loads(app_config.CONFIG_PATH.read_text())["cameras"])
            server = ViewerServer(config, ("127.0.0.1", 0))
            threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"

            def post(path, payload):
                request = urllib.request.Request(base + path, method="POST",
                    data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(request, timeout=15) as response:
                        return response.status, json.load(response)
                except urllib.error.HTTPError as error:
                    return error.code, json.loads(error.read() or b"{}")

            detector, collector, recorder = server.viewer.detector, server.viewer.collector, server.viewer.video_recorder
            assert detector is not None and collector is not None and recorder is not None
            assert collector.store is not None
            evidence_store = collector.store
            evidence_store.record_event({
                "id": "view-only-history", "camera": camera["id"], "name": camera["name"],
                "model": "", "state": "day", "started": 100, "ended": 101, "motion": 0.2,
                "box": None, "thumbnail": None, "directory": str(scratch), "frames": 0,
                "hd_frames": 0, "bytes": 0, "merged": 0, "review": "reviewed",
                "labels": '["none"]', "kind": "motion"})
            video_store = server.viewer.recordings_api().store
            clip = video_store.begin(camera["id"], camera["name"], 100, "h264", 64, 64)
            with video_store.open_writer(clip["id"]) as writer:
                with av.open(writer, "w", format="mp4",
                             options={"movflags": "frag_keyframe+empty_moov+default_base_moof"}) as media:
                    stream = media.add_stream("libx264", rate=10)
                    stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
                    for number in range(10):
                        image = np.full((64, 64, 3), number * 10, dtype=np.uint8)
                        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                        for packet in stream.encode(frame):
                            media.mux(packet)
                    for packet in stream.encode(None):
                        media.mux(packet)
            video_store.finish(clip["id"], 101, 1)
            media_url = base + "/api/recordings/clip/" + clip["id"] + "/video?download=1"
            before_media = get(media_url)[1]
            before_file = app_config.CONFIG_PATH.read_bytes()
            for invalid in ({"enabled": False}, {"restore": True}):
                status, _ = post("/api/view-only", invalid)
                check(f"invalid view-only action {invalid} is rejected without partial changes",
                      status == 400 and config["detect"] and config["recording"] and config["collect"])
            with patch.object(viewer, "save_config", side_effect=OSError("view-only disk failure")):
                status, _ = post("/api/view-only", {})
            check("failed view-only persistence leaves all workers and saved choices intact",
                  status == 500 and server.viewer.detector is detector and server.viewer.collector is collector
                  and server.viewer.video_recorder is recorder and app_config.CONFIG_PATH.read_bytes() == before_file)
            status, state = post("/api/view-only", {})
            check("view-only acknowledgement waits for recording, inference and collection teardown",
                  status == 200 and state["view_only"] and not state["enabled"] and not state["running"]
                  and server.viewer.detector is None and server.viewer.collector is None
                  and server.viewer.video_recorder is None and not detector.is_alive()
                  and not collector.is_alive() and recorder.stopped and store_is_closed(evidence_store))
            saved = json.loads(app_config.CONFIG_PATH.read_text())
            check("view-only saves only the global feature choices and preserves camera preferences",
                  not saved["detect"] and not saved["recording"] and not saved["collect"]
                  and saved["review_enabled"] and saved["cameras"] == saved_cameras)
            status, after_media = get(media_url)
            events_status, events_body = get(base + "/api/events")
            check("view-only preserves saved native footage and reviewed evidence for playback",
                  status == 200 and after_media == before_media
                  and events_status == 200
                  and any(event["id"] == "view-only-history" for event in json.loads(events_body)["events"]))
            revision = state["revision"]
            status, repeated = post("/api/view-only", {})
            check("repeated view-only is idempotent and never restores prior recording settings",
                  status == 200 and repeated["view_only"] and repeated["revision"] == revision
                  and not config["recording"] and not config["collect"])
            server.stop()
            server.server_close()
            restarted = app_config.load_config()
            server = ViewerServer(restarted, ("127.0.0.1", 0))
            threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            check("view-only survives restart with no background recording or recognition workers",
                  server.viewer.recognition_state()["view_only"] and server.viewer.detector is None
                  and server.viewer.collector is None and server.viewer.video_recorder is None)
            status, recognition = post("/api/recognition", {"enabled": True})
            check("explicit recognition reactivation never restores recording or JPEG collection",
                  status == 200 and recognition["enabled"] and not recognition["view_only"]
                  and server.viewer.video_recorder is None and server.viewer.collector is not None
                  and not server.viewer.collector.evidence and server.viewer.collector.store is None)
            check("recognition reactivation restores saved motion notification monitoring without recording",
                  server.viewer.collector is not None and server.viewer.collector.is_alive()
                  and server.viewer.alerts.settings(restarted["cameras"][0])["motion"]
                  and not restarted["recording"] and not restarted["collect"])
            detector = server.viewer.detector
            status, _ = post("/api/cameras/view-only/settings", {"motion": False})
            check("turning the final motion notification off retires notification-only analysis",
                  status == 200 and server.viewer.collector is None and server.viewer.detector is detector)
            status, _ = post("/api/cameras/view-only/settings", {"motion": True})
            check("later motion notification opt-in resumes monitoring without recording or model restart",
                  status == 200 and server.viewer.collector is not None and server.viewer.collector.is_alive()
                  and server.viewer.collector.store is None and not server.viewer.collector.evidence
                  and server.viewer.detector is detector and server.viewer.video_recorder is None)
            status, _ = post("/api/recordings/settings", {"enabled": True})
            check("explicit recording reactivation uses a valid collector without restarting JPEG evidence",
                  status == 200 and server.viewer.video_recorder is not None and server.viewer.collector is not None
                  and not server.viewer.collector.evidence and server.viewer.collector.store is None
                  and not restarted["collect"])
            status, final = post("/api/view-only", {})
            check("view-only safely stops freshly reactivated producers a second time",
                  status == 200 and final["view_only"] and server.viewer.detector is None
                  and server.viewer.collector is None and server.viewer.video_recorder is None)
        finally:
            try:
                if server is not None:
                    server.stop()
                    server.server_close()
            finally:
                restore()
