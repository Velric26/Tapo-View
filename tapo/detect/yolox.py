"""YOLOX inference: what goes in, what comes out, and how to read the output.

The contract was established by experiment rather than assumption: the ONNX export
takes NCHW float32, BGR, 0-255, aspect-preserving resized into the top-left of a
square padded with 114, and returns every anchor
prediction as `[cx, cy, w, h, objectness, class...]` *before* the grid and stride
are applied - the graph has no decode in it, and normalisation is not baked in
either. So the decode here is part of the contract, not an optimisation.

Keeping the whole class map matters: a detector that is only asked about three
classes cannot tell you that it saw a car where you expected a person. Targets
are chosen after the fact, from the raw scores.
"""

import cv2
import numpy as np

INPUT_SIZE = (416, 416)         # what the released nano and tiny exports expect
PAD_VALUE = 114                 # the grey the export was trained to letterbox with
SCORE_FLOOR = 0.25              # what is worth storing; thresholds are fitted later
NMS_THRESHOLD = 0.45
MAX_BOXES = 20                  # per frame, so one busy frame cannot flood the store

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

WATCHED = ("person", "dog", "cat")          # what this project is actually about


def preprocess(image, size: tuple[int, int] = INPUT_SIZE) -> tuple[np.ndarray, float]:
    """Letterbox into the model's input, BGR 0-255, and report the scale used."""
    ratio = min(size[0] / image.shape[0], size[1] / image.shape[1])
    padded = np.full((size[0], size[1], 3), PAD_VALUE, dtype=np.uint8)
    height, width = int(image.shape[0] * ratio), int(image.shape[1] * ratio)
    padded[:height, :width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32), ratio


_GRIDS: dict = {}

def _anchor_grid(size: tuple[int, int]):
    """The (grid, stride) pair for an input size, built once per size."""
    cached = _GRIDS.get(size)
    if cached is None:
        grids, strides = [], []
        for stride in (8, 16, 32):
            ys, xs = np.mgrid[:size[0] // stride, :size[1] // stride]
            grids.append(np.stack((xs, ys), -1).reshape(-1, 2))
            strides.append(np.full((xs.size, 1), stride))
        cached = (np.concatenate(grids).astype(np.float32),
                  np.concatenate(strides).astype(np.float32))
        _GRIDS[size] = cached
    return cached


def decode(raw, ratio: float, size: tuple[int, int] = INPUT_SIZE,
           score_floor: float = SCORE_FLOOR, nms_threshold: float = NMS_THRESHOLD,
           max_boxes: int = MAX_BOXES) -> list[dict]:
    """Raw model output to boxes in the original image's coordinates.

    Called on every look - up to nine a second across three cameras - so the two
    things that depend only on the input size are built once and reused, and the
    raw output is read rather than copied (nothing below writes to it).
    """
    predictions = np.asarray(raw)[0]
    grid, scale = _anchor_grid(size)

    centers = (predictions[:, :2] + grid) * scale
    sizes = np.exp(predictions[:, 2:4]) * scale
    boxes = np.concatenate((centers - sizes / 2, sizes), axis=1) / ratio

    scores = predictions[:, 4:5] * predictions[:, 5:]      # objectness times class score
    class_index = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), class_index]
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), best.tolist(), score_floor, nms_threshold)
    found = []
    for index in np.asarray(keep).flatten():
        index = int(index)
        # the rows are (x, y, w, h) - centres-minus-halves followed by the sizes -
        # so read them as such: deriving width from a right edge here silently
        # produced negative boxes for anything away from the top-left corner.
        x, y, width, height = (float(value) for value in boxes[index])
        class_name = COCO_CLASSES[class_index[index]] if class_index[index] < len(COCO_CLASSES) else "?"
        found.append({"class": class_name, "class_index": int(class_index[index]),
                      "score": round(float(best[index]), 4),
                      "box": (x, y, width, height)})
    found.sort(key=lambda item: -item["score"])
    return found[:max_boxes]


def normalise_box(box: tuple[float, float, float, float], shape) -> list[float]:
    """A box as fractions of the frame, so a page can overlay it on any size image."""
    height, width = shape[0], shape[1]
    x, y, box_width, box_height = box
    return [round(x / width, 4), round(y / height, 4),
            round(box_width / width, 4), round(box_height / height, 4)]


def summarise(found: list[dict]) -> dict:
    """The best score for each of the classes this project cares about."""
    best = {}
    for item in found:
        if item["class"] in WATCHED:
            best[item["class"]] = max(best.get(item["class"], 0.0), item["score"])
    return best
