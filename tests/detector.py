"""The model: what goes in, what comes out, and which one looks at what."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from tapo.detect.runner import DetectorRunner
from tapo.web.server import ViewerServer
from tests.common import (
    FakeCapture,
    FakeRegistry,
    check,
    free_port,
    get,
    patch_globals,
    raw_anchors,
    store_is_closed,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import NDArray

INPUT_SIZE = (416, 416)
CELL = 10 * (INPUT_SIZE[0] // 8) + 10       # the anchor ten cells across and ten down, at stride 8
PERSON = [(CELL, (40.0, 20.0), 0.9)]


class FakeModel:
    """Finds the same things in every picture, and counts the looks. None is a model that fails."""

    loaded = True
    error = ""
    input_size: tuple[int, int] = INPUT_SIZE

    def __init__(self, anchors: list[tuple] | None, name: str = "fake") -> None:
        self.anchors = anchors
        self.name = name
        self.calls = 0

    def load(self) -> bool:
        return True

    def run(self, tensor: NDArray[np.float32]):
        self.calls += 1
        return None if self.anchors is None else raw_anchors(INPUT_SIZE, self.anchors)

    def status(self) -> dict:
        return {"model": self.name, "loaded": True, "error": "", "inferences": self.calls,
                "milliseconds_per_inference": 0.0, "path": ""}


def check_boxes() -> None:
    """From picture to model input, and from raw output to boxes. A decode that is subtly
    wrong still returns boxes that look plausible."""
    print("\nBoxes")
    import numpy as np

    from tapo.detect.yolox import decode, normalise_box, preprocess, summarise

    image = np.full((480, 640, 3), 90, dtype=np.uint8)
    tensor, ratio = preprocess(image, INPUT_SIZE)

    check("preprocess letterboxes to the model input",
          tensor.shape == (1, 3, INPUT_SIZE[0], INPUT_SIZE[1]) and tensor.dtype == np.float32,
          str(tensor.shape))
    check("preprocess reports the scale the letters were boxed at", abs(ratio - 0.65) < 1e-6, str(ratio))
    check("the letterbox is padded with the trained grey",
          tuple(tensor[0, :, -1, -1]) == (114.0, 114.0, 114.0))
    check("the picture keeps its aspect ratio inside the box",
          float(tensor[0, 0, 10, 10]) == 90.0 and float(tensor[0, 0, 400, 10]) == 114.0)

    # One anchor with a known box. Grid cell (10, 10) at stride 8 is centre
    # (80, 80), and the raw sizes are in stride units, so a 40x20 pixel box is
    # log(40/8) by log(20/8) - it lands at (60, 70) in a 1:1 letterbox.
    found = decode(raw_anchors(INPUT_SIZE, [(CELL, (40.0, 20.0), 1.0)]), ratio=1.0, size=INPUT_SIZE)
    check("decode turns one anchor into one box", len(found) == 1, str(found))
    if found:
        x, y, w, h = found[0]["box"]
        check("and puts it where the anchor said",
              abs(x - 60) < 0.01 and abs(y - 70) < 0.01 and abs(w - 40) < 0.01 and abs(h - 20) < 0.01,
              f"{x:.1f},{y:.1f} {w:.1f}x{h:.1f}")
        check("naming the class the anchor scored", found[0]["class"] == "person", found[0]["class"])
        check("and reporting the objectness-times-class score", abs(found[0]["score"] - 1.0) < 1e-6)

    neighbour = CELL + 1                                        # overlapping, weaker
    kept = decode(raw_anchors(INPUT_SIZE, [(CELL, (40.0, 20.0), 1.0), (neighbour, (40.0, 20.0), 0.9)]),
                  ratio=1.0, size=INPUT_SIZE)
    check("NMS collapses two anchors on the same thing", len(kept) == 1, str(len(kept)))
    if kept:
        check("keeping the stronger of the two", abs(kept[0]["score"] - 1.0) < 1e-6, str(kept[0]["score"]))

    weak = decode(raw_anchors(INPUT_SIZE, [(CELL, (40.0, 20.0), 0.05)]), ratio=1.0, size=INPUT_SIZE)
    check("an anchor below the floor is dropped", weak == [], str(weak))

    # 25 anchors on a 5x5 lattice 80 px apart, each 64 px across: far enough
    # that NMS cannot merge them, so only the cap can bring the count down.
    spread = [(row * 10 * (INPUT_SIZE[0] // 8) + column * 10, (64.0, 64.0), 1.0)
              for row in range(5) for column in range(5)]
    capped = decode(raw_anchors(INPUT_SIZE, spread), ratio=1.0, size=INPUT_SIZE)
    check("a busy frame cannot flood the store", len(capped) == 20, str(len(capped)))
    check("and the ones kept are the strongest", all(item["score"] == 1.0 for item in capped))

    check("decode scales boxes back to the original picture",
          abs(decode(raw_anchors(INPUT_SIZE, [(CELL, (40.0, 20.0), 1.0)]), ratio=0.5,
                     size=INPUT_SIZE)[0]["box"][0] - 120) < 0.01)

    # The bigger exports want a 640 input rather than 416. The anchor grid is derived
    # from the size, so the same decode covers it - which is the whole reason a
    # bigger model can be tried without touching the inference contract.
    big_cell = 10 * (640 // 8) + 10
    big = decode(raw_anchors((640, 640), [(big_cell, (40.0, 20.0), 1.0)]), ratio=1.0, size=(640, 640))
    check("and the same anchor still lands in the same place",
          len(big) == 1 and abs(big[0]["box"][0] - 60) < 0.01 and abs(big[0]["box"][1] - 70) < 0.01,
          str(big))

    box = normalise_box((64.0, 36.0, 32.0, 18.0), (360, 640))
    check("a box normalises to fractions of the frame", box == [0.1, 0.1, 0.05, 0.05], str(box))
    check("a summary keeps the best score per watched class",
          summarise([{"class": "person", "score": 0.4}, {"class": "person", "score": 0.7},
                     {"class": "car", "score": 0.9}, {"class": "dog", "score": 0.3}])
          == {"person": 0.7, "dog": 0.3})
    check("and ignores classes nobody asked about",
          "car" not in summarise([{"class": "car", "score": 0.9}]))

    from tapo.detect.runner import _drop_overlaps
    overlapping = [{"class": "dog", "score": 0.7, "box": [0.10, 0.10, 0.20, 0.20]},
                   {"class": "dog", "score": 0.6, "box": [0.11, 0.11, 0.20, 0.20]},
                   {"class": "dog", "score": 0.5, "box": [0.60, 0.60, 0.10, 0.10]}]
    kept = _drop_overlaps(overlapping)
    check("a dog seen in two quadrants is one box, the better score",
          len(kept) == 2 and kept[0]["score"] == 0.7, str(kept))
    check("and a separate small box is not swallowed by the one beside it",
          any(abs(item["box"][0] - 0.60) < 1e-9 for item in kept), str(kept))
    check("boxes that do not overlap are all kept",
          len(_drop_overlaps([{"class": "person", "score": 0.9, "box": [0.0, 0.0, 0.1, 0.1]},
                              {"class": "person", "score": 0.8, "box": [0.5, 0.5, 0.1, 0.1]}])) == 2)


def check_model_file() -> None:
    """The installed model, if there is one."""
    print("\nModel file")
    import numpy as np

    from tapo.detect.model import Detector
    from tapo.detect.yolox import decode, preprocess

    image = np.full((480, 640, 3), 90, dtype=np.uint8)
    tensor, ratio = preprocess(image, INPUT_SIZE)

    model = Detector("yolox_nano.onnx")
    if not model.path.is_file():
        print(f"note: no model at {model.path}, skipping the inference check")
        check("a missing model is reported, not crashed on",
              model.load() is False and "no model" in model.error, model.error)
    else:
        if model.load():
            output = model.run(tensor)
            check("the installed model runs on a prepared frame", output is not None, model.error)
            if output is not None:
                check("and answers with one row per anchor",
                      output.shape == (1, 3549, 85), str(output.shape))
                flat = decode(output, ratio, INPUT_SIZE)
                check("whose decode is a list of boxes", isinstance(flat, list), str(type(flat)))
                check("with the boxes inside the frame",
                      all(item["box"][0] >= -1 and item["box"][1] >= -1 for item in flat))
            check("and the model reports how long it took",
                  model.status()["milliseconds_per_inference"] > 0,
                  str(model.status()["milliseconds_per_inference"]))
            check("the input size comes from the model's own graph, not a constant",
                  model.input_size == (416, 416), str(model.input_size))
            # The graphs take dynamic H/W, so a wrong size does not raise: it returns
            # anchors for the size it was given, and a caller that used a constant
            # would report zero detections rather than an error.
            mis_sized = model.run(np.zeros((1, 3, 640, 640), dtype=np.float32))
            check("a wrongly sized input is refused rather than silently answered",
                  mis_sized is None and "640" in model.error and "416" in model.error,
                  model.error)
        else:
            check("the installed model loads", False, model.error)


def check_looks() -> None:
    """What one look publishes: the ordinary one, and the close one in four quadrants."""
    print("\nLooks")
    import numpy as np

    runner = DetectorRunner({"cameras": [], "detect_fps": 2.0}, FakeRegistry({}))
    check("the runner reads its rate from the config", runner.fps == 2.0, str(runner.fps))
    check("and defaults to one a second",
          DetectorRunner({"cameras": []}, FakeRegistry({})).fps == 1.0)
    check("and reports itself as off until told otherwise",
          DetectorRunner({"cameras": []}, FakeRegistry({})).store is None)

    check("the closer look can be switched off", DetectorRunner({"cameras": []}, FakeRegistry({})).zoom_fps == 1.0
          and DetectorRunner({"cameras": [], "detect_zoom_fps": 0}, FakeRegistry({})).zoom_fps == 0.0)

    # What the live overlay reads: the last look's boxes, watched classes only. A
    # stubbed model returns crafted anchors, so the filter is tested rather than the
    # luck of the frame: a person, and far away a car.
    seen = [(CELL, (40.0, 20.0), 0.9), (CELL + 40, (30.0, 15.0), 0.8, 2)]
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    # seq 1, not 0: the runner starts at "nothing seen yet", and a first frame
    # numbered 0 would look like one it has already looked at.
    registry = FakeRegistry({"camA": [(frame, 1, time.time(), 0)]})
    watcher = DetectorRunner({"cameras": [{"id": "camA"}], "detect_fps": 1}, registry)
    watcher.model = FakeModel(seen)
    watcher._look(watcher.cameras[0])
    look = watcher.status()["cameras"]["camA"]
    check("the last look's boxes are published for the overlay",
          len(look["last_boxes"]) == 1 and look["last_boxes"][0]["class"] == "person",
          str(look["last_boxes"]))
    check("with the box as fractions of the picture, not pixels",
          # the anchor's 60, 70, 40, 20 in a picture shrunk to 0.65 of its size
          all(abs(value - pixels / 0.65 / side) < 0.001 for value, pixels, side in
              zip(look["last_boxes"][0]["box"], (60, 70, 40, 20), (640, 360, 640, 360), strict=True)),
          str(look["last_boxes"][0]["box"]))
    check("and a class nobody watches is left out of it",
          all(item["class"] in ("person", "dog", "cat") for item in look["last_boxes"]))
    check("the look carries its own time, so a stale box can be dropped",
          look["last_boxes_at"] > 0 and abs(look["last_boxes_at"] - time.time()) < 5,
          str(look["last_boxes_at"]))

    # The closer look: HD quadrants, whole-frame coordinates, one box per object.
    hd = np.full((720, 1280, 3), 40, dtype=np.uint8)
    quadrants = DetectorRunner({"cameras": [{"id": "camA"}], "zoom_fps": 1},
                               FakeRegistry({"camA": [(hd, 1, time.time(), 0)]}))
    # Near the middle of the model input, so the box sits past the midpoint of whatever
    # quadrant it is given: a doubled local term would push it out of its own quadrant.
    quadrant_model = FakeModel([(26 * (416 // 8) + 26, (8.0, 8.0), 0.95)])
    quadrants.model = quadrant_model
    quadrants._zoom_look(quadrants.cameras[0], time.time())
    found = quadrants.status()["cameras"]["camA"]
    check("a closer look runs the model once per quadrant", quadrant_model.calls == 4,
          str(quadrant_model.calls))
    boxes = found["last_boxes"]
    check("and publishes one box per quadrant", len(boxes) == 4, str(boxes))
    if boxes:
        xs = sorted({round(item["box"][0], 3) for item in boxes})
        ys = sorted({round(item["box"][1], 3) for item in boxes})
        check("each quadrant's box is offset by half the frame from the last",
              len(xs) == 2 and len(ys) == 2 and abs((xs[1] - xs[0]) - 0.5) < 0.005
              and abs((ys[1] - ys[0]) - 0.5) < 0.005, f"x {xs} y {ys}")
        check("and is half the size it was inside a quadrant",
              all(abs(item["box"][2] - 8 / 0.65 / 1280) < 0.001 for item in boxes),
              str(boxes[0]["box"]))
        check("all inside the picture",
              all(0.0 <= value <= 1.0 for item in boxes for value in item["box"]),
              str([item["box"] for item in boxes]))
        check("and each box stays inside the quadrant it was found in",
              all(0.5 * (index % 2) <= item["box"][0] <= 0.5 * (index % 2) + 0.5
                  and 0.5 * (index // 2) <= item["box"][1] <= 0.5 * (index // 2) + 0.5
                  for index, item in enumerate(boxes)),
              str([item["box"] for item in boxes]))
    check("the closer look is counted apart from the ordinary ones",
          found["zoom_frames"] == 1 and found["frames"] == 0, str(found.get("zoom_frames")))
    fresh = DetectorRunner({"cameras": [{"id": "camB"}], "detect_fps": 30},
                           FakeRegistry({"camB": [(frame, 1, time.time(), 0)]}))
    fresh.model = FakeModel(seen)
    fresh._look(fresh.cameras[0])
    check("a camera looked at for the first time reports a whole state",
          fresh.status()["cameras"]["camB"]["frames"] == 1,
          str(fresh.status()["cameras"].get("camB")))

    # Duty is the fraction of each second spent looking, and the only honest way to
    # read a cadence the model cannot keep. A loop with nothing to look at must
    # report near zero: measuring the work after the idle wait would report ~100%
    # here, and warn about a machine doing nothing.
    quiet = DetectorRunner({"cameras": [], "detect_fps": 20}, FakeRegistry({}))
    quiet.model = FakeModel(None)
    quiet.event_model = quiet.model
    quiet.start()
    time.sleep(2.0)
    duty = quiet.status()["duty"]
    quiet.stop()
    quiet.join(timeout=5)
    check("a detector with nothing to look at reports almost no duty",
          duty < 0.5, f"duty {duty}")


def check_model_choice() -> None:
    """Which model looks at which camera, and how often it looks closely."""
    print("\nChoice of model")
    import numpy as np
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    hd = np.full((720, 1280, 3), 40, dtype=np.uint8)

    # The model follows the phase: the cheap one on the timer, the precise one while a
    # camera has an event open. And every row says which model wrote it - a threshold
    # calibrated on one does not carry to the other, and a comparison across a change
    # is only possible if the rows can be told apart.
    class _PredictionStore:
        def __init__(self, written: list[str]) -> None:
            self.written = written

        def enforce(self) -> int:
            return 0

        def add_predictions(self, camera: str, when: float, shape: tuple[int, ...],
                            boxes: list[dict], model: str = "") -> int:
            self.written.append(model)
            return len(boxes)

        def record_observation(self, camera: str, when: float,
                               model: str = "", interval: float = 1.0) -> None:
            pass

    written: list[str] = []
    plain = DetectorRunner({"cameras": []}, FakeRegistry({}))
    check("one model named, one model held",
          plain.event_model is plain.model, f"{plain.model_name} / {plain.event_model_name}")
    idle_only = DetectorRunner({"cameras": [], "detect_model": "a.onnx",
                                "detect_event_model": "a.onnx"}, FakeRegistry({}))
    check("naming the same model twice is still one session",
          idle_only.event_model is idle_only.model)

    busy = {"camA": False}
    phased = DetectorRunner({"review_enabled": True, "cameras": [{"id": "camA"}], "detect_fps": 30,
                             "detect_model": "idle.onnx", "detect_event_model": "busy.onnx"},
                            FakeRegistry({"camA": [(frame, 1, time.time(), 0)]}),
                            busy=lambda camera_id: busy[camera_id])
    idle_model = FakeModel(PERSON, "idle.onnx")
    busy_model = FakeModel(PERSON, "busy.onnx")
    phased.model = idle_model
    phased.event_model = busy_model
    phased.store = _PredictionStore(written)
    phased._look(phased.cameras[0])
    check("an idle look is the idle model's", written == ["idle.onnx"], str(written))
    busy["camA"] = True
    phased.state["camA"]["last"] = -1              # a frame this look has not seen
    phased._look(phased.cameras[0])
    check("with an event open the same camera is looked at by the event model",
          written == ["idle.onnx", "busy.onnx"], str(written))
    check("and the event model is the one that ran",
          busy_model.calls == 1 and idle_model.calls == 1,
          f"idle {idle_model.calls}, event {busy_model.calls}")

    # A camera may name its own models, because the two looks want different things:
    # the close look on an HD quadrant is what finds a subject a few percent of the
    # frame, and a camera whose parked object is scored as a person wants the other
    # model on every look. Named models are what actually run, and the rows say so.
    class _TwoLaneRegistry:
        """Two lanes per camera: a substream for the ordinary look, an HD one to cut up."""

        def __init__(self, by_camera: Mapping[str | tuple[str, str], FakeCapture]) -> None:
            self.by_camera = by_camera

        def acquire(self, camera_id: str, lane: str) -> FakeCapture | None:
            return self.by_camera.get((camera_id, lane)) or self.by_camera.get(camera_id)

        def release(self, capture: FakeCapture) -> None:
            pass

        def is_current(self, capture: FakeCapture) -> bool:
            return True


    per_camera: list[str] = []
    registry = _TwoLaneRegistry({("camA", "lo"): FakeCapture([(frame, 1, time.time(), 0)]),
                                 ("camA", "hi"): FakeCapture([(hd, 1, time.time(), 0)])})
    own = DetectorRunner({"cameras": [{"id": "camA", "detect_model": "near.onnx",
                                       "event_model": "close.onnx"}],
                          "review_enabled": True, "detect_model": "shared.onnx", "detect_event_model": "busy.onnx"},
                         registry, busy=lambda camera_id: True)
    own.model = FakeModel(PERSON, "shared.onnx")
    own_busy_model = FakeModel(PERSON, "busy.onnx")
    near_model = FakeModel(PERSON, "near.onnx")
    close_model = FakeModel(PERSON, "close.onnx")
    own.event_model = own_busy_model
    own.camera_models["camA"]["detect_model"] = near_model
    own.camera_models["camA"]["event_model"] = close_model
    own.store = _PredictionStore(per_camera)
    own._look(own.cameras[0])
    check("a camera that names a model is looked at with it while an event is open",
          per_camera == ["near.onnx"], str(per_camera))
    check("and the shared event model did not run instead",
          own_busy_model.calls == 0 and near_model.calls == 1,
          f"shared {own_busy_model.calls}, own {near_model.calls}")
    own._zoom_look(own.cameras[0], time.time())
    check("its close look runs the model it named for that",
          close_model.calls == 4,
          str(close_model.calls))
    check("and the status page says which model each camera is on",
          own.status()["camera_models"]["camA"] == {"detect_model": "near.onnx",
                                                    "event_model": "close.onnx"},
          str(own.status().get("camera_models")))
    # A camera that only names the whole-frame one keeps the shared close look: that
    # is the far camera's case - cheap on the whole picture, precise on a quadrant.
    plain_look: list[str] = []
    far = DetectorRunner({"cameras": [{"id": "camA", "detect_model": "near.onnx"}],
                          "review_enabled": True, "detect_event_model": "busy.onnx"},
                         _TwoLaneRegistry({("camA", "lo"): FakeCapture([(frame, 1, time.time(), 0)]),
                                          ("camA", "hi"): FakeCapture([(hd, 1, time.time(), 0)])}),
                         busy=lambda camera_id: True)
    far.model = FakeModel(PERSON, "shared.onnx")
    far_busy_model = FakeModel(PERSON, "busy.onnx")
    far.event_model = far_busy_model
    far.camera_models["camA"]["detect_model"] = FakeModel(PERSON, "near.onnx")
    far.store = _PredictionStore(plain_look)
    far._look(far.cameras[0])
    far._zoom_look(far.cameras[0], time.time())
    check("naming only the whole-frame model leaves the close look on the shared one",
          plain_look == ["near.onnx", "busy.onnx"] and far_busy_model.calls == 4,
          f"rows {plain_look}, close-look calls {far_busy_model.calls}")

    # The close look is four inferences on a full-resolution frame, so its rate is
    # what decides what a camera can be given - and a camera that is far away wants
    # many cheap passes where a near one is content with a few. A camera's own
    # `zoom_fps` wins; where it is absent the shared rate stands, including a camera
    # that is switched off entirely.
    rates = DetectorRunner({"cameras": [{"id": "camA", "zoom_fps": 2.0},
                                        {"id": "camB"},
                                        {"id": "camC", "zoom_fps": 0},
                                        {"id": "camD", "zoom_fps": "fast"}],
                             "detect_zoom_fps": 0.5}, FakeRegistry({}))
    check("a camera's own close-look rate is the one it gets",
          rates._zoom_fps_for("camA") == 2.0, str(rates._zoom_fps_for("camA")))
    check("and a camera that names none keeps the shared rate",
          rates._zoom_fps_for("camB") == 0.5, str(rates._zoom_fps_for("camB")))
    check("a camera may still switch its close look off on its own",
          rates._zoom_fps_for("camC") == 0.0, str(rates._zoom_fps_for("camC")))
    check("an unreadable rate falls back rather than failing the loop",
          rates._zoom_fps_for("camD") == 0.5, str(rates._zoom_fps_for("camD")))
    check("and a camera the runner does not watch asks nothing of it",
          rates._zoom_fps_for("camZ") == 0.5, str(rates._zoom_fps_for("camZ")))
    check("the status page reports the rate each camera is actually running at",
          rates.status()["camera_zoom_fps"] == {"camA": 2.0, "camB": 0.5, "camC": 0.0, "camD": 0.5},
          str(rates.status().get("camera_zoom_fps")))

    check("the report carries both, so a running detector says what it is using",
          phased.status()["model"]["model"] == "idle.onnx"
          and phased.status()["event_model"]["model"] == "busy.onnx",
          str(phased.status()["model"]["model"]))


def check_detect_providers() -> None:
    """Provider failures must leave a usable CPU detector or an honest refusal.

    Only provider discovery and session construction are fault-injected. Every
    successful output below comes from the installed Nano graph on real ORT CPU,
    so this check needs neither GPU hardware nor synthetic inference answers.
    """
    print("\nDetector provider recovery")
    from unittest.mock import DEFAULT, patch

    import numpy as np

    from tapo.detect.model import Detector
    from tapo.detect.yolox import preprocess

    reference = Detector("yolox_nano.onnx", provider="cpu")
    if not reference.path.is_file():
        print(f"note: no model at {reference.path}, skipping provider inference checks")
        return

    if not check("the provider reference model loads on actual CPU",
                 reference.load(), reference.error):
        return
    import onnxruntime as ort

    tensor, _ = preprocess(np.full((480, 640, 3), 90, dtype=np.uint8), reference.input_size)
    expected = reference.run(tensor)
    if not check("the CPU reference produces a real finite Nano tensor",
                 expected is not None and expected.shape == (1, 3549, 85)
                 and bool(np.isfinite(expected).all())
                 and reference.status()["provider"] == "CPUExecutionProvider",
                 reference.error):
        return
    assert expected is not None
    real_factory = ort.InferenceSession

    def usable_cpu(model: Detector, output: NDArray[np.float32] | None) -> bool:
        state = model.status()
        return (output is not None and output.shape == expected.shape
                and bool(np.isfinite(output).all())
                and bool(np.allclose(output, expected, rtol=1e-5, atol=1e-6))
                and state["loaded"] and state["provider"] == "CPUExecutionProvider"
                and bool(state["fallback_reason"]) and not state["error"]
                and state["inferences"] == 1)

    def refused_gpu(model: Detector, output: NDArray[np.float32] | None) -> bool:
        state = model.status()
        return (output is None and not state["loaded"] and model.session is None
                and state["provider"] != "DmlExecutionProvider"
                and bool(state["error"]) and state["inferences"] == 0)

    with patch.object(ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
        automatic = Detector("yolox_nano.onnx", provider="auto")
        output = automatic.run(tensor)
        check("missing DirectML automatically recovers with real CPU output and a visible reason",
              usable_cpu(automatic, output), str(automatic.status()))
        strict = Detector("yolox_nano.onnx", provider="directml")
        check("missing DirectML refuses strict GPU inference without publishing a session",
              refused_gpu(strict, strict.run(tensor)), str(strict.status()))

    available = ["DmlExecutionProvider", "CPUExecutionProvider"]
    with patch.object(ort, "get_available_providers", return_value=available):
        # DEFAULT delegates the second attempt to the captured real factory.
        # Thus a successful recovery cannot be a mock's fabricated output.
        with patch.object(ort, "InferenceSession", wraps=real_factory,
                          side_effect=[RuntimeError("injected GPU initialization failure"), DEFAULT]):
            automatic = Detector("yolox_nano.onnx", provider="auto")
            output = automatic.run(tensor)
            check("failed GPU initialization automatically recovers with real CPU output",
                  usable_cpu(automatic, output), str(automatic.status()))
        with patch.object(ort, "InferenceSession",
                          side_effect=RuntimeError("injected GPU initialization failure")):
            strict = Detector("yolox_nano.onnx", provider="directml")
            check("failed GPU initialization is an honest strict-GPU refusal",
                  refused_gpu(strict, strict.run(tensor)), str(strict.status()))

        # ORT can silently construct a CPU session after an EP failure. A real
        # CPU session models that SDK outcome without needing a broken GPU.
        with patch.object(ort, "InferenceSession", return_value=reference.session):
            automatic = Detector("yolox_nano.onnx", provider="auto")
            output = automatic.run(tensor)
            check("an SDK CPU fallback is usable and reported as CPU, not successful GPU",
                  usable_cpu(automatic, output), str(automatic.status()))
            strict = Detector("yolox_nano.onnx", provider="directml")
            check("a silently CPU-backed SDK session cannot satisfy strict GPU inference",
                  refused_gpu(strict, strict.run(tensor)), str(strict.status()))

    # Hold the first factory call open while another consumer starts a lazy
    # inference. Both must finish on the single session the detector owns.
    shared = Detector("yolox_nano.onnx", provider="cpu")
    constructing = threading.Event()
    release = threading.Event()
    started = [threading.Event(), threading.Event()]
    outputs: list[NDArray[np.float32] | None] = [None, None]
    sessions: list[ort.InferenceSession | None] = [None, None]
    failures: list[str] = []

    def delayed_factory(*_args: object, **_kwargs: object) -> object:
        constructing.set()
        if not release.wait(10):
            raise TimeoutError("provider check did not release session initialization")
        return DEFAULT

    def consume(index: int) -> None:
        started[index].set()
        try:
            outputs[index] = shared.run(tensor)
            sessions[index] = shared.session
        except Exception as error:
            failures.append(str(error))

    workers = [threading.Thread(target=consume, args=(index,), daemon=True) for index in range(2)]
    with patch.object(ort, "get_available_providers", return_value=["CPUExecutionProvider"]), \
            patch.object(ort, "InferenceSession", wraps=real_factory,
                         side_effect=delayed_factory) as factory:
        workers[0].start()
        entered = constructing.wait(10)
        workers[1].start()
        second_started = started[1].wait(10)
        release.set()
        for worker in workers:
            worker.join(30)
        check("concurrent first consumers finish real inference without initialization deadlock",
              entered and second_started and not any(worker.is_alive() for worker in workers)
              and not failures
              and all(output is not None and output.shape == expected.shape
                      and bool(np.allclose(output, expected, rtol=1e-5, atol=1e-6))
                      for output in outputs),
              str(failures))
        check("concurrent first consumers share exactly one owned CPU session",
              factory.call_count == 1 and shared.session is not None
              and all(session is shared.session for session in sessions)
              and shared.status()["provider"] == "CPUExecutionProvider"
              and shared.status()["inferences"] == 2,
              str(shared.status()))


def check_detector_wiring(scratch: Path) -> None:
    """A server built with the detector on must come up and report it.

    The unit checks next door prove the model and the decode; this proves the
    wiring between them - the import, the store the runner is handed, and that
    status carries it - which is exactly the kind of thing a mismatch hides.
    """
    print("\nDetector wiring")
    restore = patch_globals(CONFIG_PATH=scratch / "detect-cameras.json",
                            LOG_PATH=scratch / "detect.log",
                            EVENTS_DB=scratch / "detect-events.db")
    server = None
    try:
        port = free_port()
        server = ViewerServer({"cameras": [], "camera_events": False, "bind": "127.0.0.1",
                               "review_enabled": True, "collect": False, "detect": True, "detect_fps": 4.0,
                               "store_max_gb": 20, "store_max_age_days": 14,
                               "store_reserve_gb": 0}, ("127.0.0.1", port))
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        deadline = time.time() + 10
        while time.time() < deadline and not (server.viewer.detector and server.viewer.detector.model.loaded):
            time.sleep(0.2)
        status, payload = get(f"http://127.0.0.1:{port}/status")
        reported = json.loads(payload)["detector"]
        check("/status reports the detector as on", status == 200 and reported["enabled"] is True,
              str(status))
        if server.viewer.detector is not None and Path(reported["model"]["path"]).is_file():
            check("with the model loaded", reported["model"]["loaded"] is True, reported["model"]["error"])
        check("and reports the model it uses during events separately",
              "event_model" in reported, str(sorted(reported)))
        check("with the fraction of the second spent looking",
              isinstance(reported.get("duty"), float), str(reported.get("duty")))

        detector, own_store = server.viewer.detector, server.viewer.detector_store
        assert detector is not None
        server.stop()
        server = None
        check("stopping the server stops the detector thread", not detector.is_alive())
        check("and releases the store it owned", store_is_closed(own_store))
    finally:
        if server is not None:
            server.stop()
        restore()
