"""What the picture looks like: day, lights, or infrared."""

import time

from tapo.constants import DAY_HOURS, IR_COLOUR_FRACTION


def classify_scene(frame, day_hours: tuple[int, int] = DAY_HOURS) -> tuple[str, dict]:
    """Which lighting state a frame is in: `day`, `ir` or `lights`.

    IR is the one that can be told apart honestly: the camera drops its IR-cut
    filter, the pipeline goes monochrome, and there is simply no colour left -
    measured here, true IR frames sit at 0.0 mean saturation with no coloured
    pixels at all, while a colour frame at night had 4.8% of its pixels strongly
    coloured. So the test is the *share* of coloured pixels, not the mean, which
    chroma noise inflates.

    Between the two colour states, the clock is the honest proxy: a colour frame
    outside the daylight window is a lit night. A camera that switches to IR at
    night never reaches that branch at all. The stats travel into
    the manifest either way, so a threshold or a label can be refitted later from
    the frames rather than guessed at twice.
    """
    import cv2
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation = hsv[..., 1].astype("float32")
    stats = {"saturation": round(float(saturation.mean()), 1),
             "coloured": round(float((saturation > 60).mean()), 4),
             "luma": round(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()), 1)}
    if stats["coloured"] < IR_COLOUR_FRACTION:
        return "ir", stats
    start, end = day_hours
    hour = time.localtime().tm_hour
    # Swapping the ends inverted a window that crosses midnight: the night read as
    # day and the day as lights, on the label stored with every event.
    inside = (start <= hour < end) if end >= start else (hour >= start or hour < end)
    return ("day" if inside else "lights"), stats

