"""The single definition of "the picture changed", used for triggering, de-duplication and merging."""

from tapo.constants import MOTION_MIN_PIXELS, MOTION_SIZE, MOTION_THRESHOLD


def small_frame(image):
    """The 160x90 grey frame every motion and duplicate decision is made on.

    Small enough to be cheap, large enough that a distant cat is still a blob
    rather than a rounding error.
    """
    import cv2
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), MOTION_SIZE,
                      interpolation=cv2.INTER_AREA)

def motion_blob(small, previous, threshold: int = MOTION_THRESHOLD) -> tuple[float, tuple | None]:
    """Changed pixels with a blob floor: (fraction of frame, (x, y, w, h)) or (0.0, None).

    This is the honest version of "did something happen". Counting per-pixel
    changes and then requiring them to form one blob of a minimum size keeps a
    small high-contrast subject (a person, a cat) while rejecting what a
    whole-frame average cannot separate it from - a slow exposure shift that moves
    every pixel slightly, or scattered sensor noise.
    """
    import cv2
    import numpy as np
    mask = (cv2.absdiff(small, previous) > threshold).astype("uint8")
    if int(mask.sum()) < MOTION_MIN_PIXELS:
        return 0.0, None
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return 0.0, None
    index = 1 + int(np.argmax(stats[1:, 4]))
    x, y, width, height, area = (int(value) for value in stats[index])
    if area < MOTION_MIN_PIXELS:
        return 0.0, None
    return area / float(mask.size), (x, y, width, height)

def changed_frame(first, second, threshold: int = MOTION_THRESHOLD) -> bool:
    """Whether anything that would count as motion separates two small grey frames.

    This is the single definition of "the picture changed" in the whole program: it
    decides when an event starts, whether a frame is worth keeping, and whether two
    events are the same scene seen twice. A coarse image hash was tried first and
    thrown away - a person walking 10 pixels hashes the same as the empty scene, so
    it silently merged different visitors into one review item.
    """
    return motion_blob(first, second, threshold)[0] > 0.0

def thumbnail_jpeg(small) -> bytes | None:
    """A small JPEG of a motion frame, for a review contact sheet.

    Stored with the event so a queue can be drawn without opening a full-size file.
    """
    if small is None:
        return None
    import cv2
    ok, buffer = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buffer.tobytes() if ok else None
