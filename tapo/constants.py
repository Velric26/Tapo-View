"""Tunables in one place. Nothing here imports anything but the standard library."""


RTSP_PORT = 554

ONVIF_PORT = 2020

LANES = ("hi", "lo")  # hi = /stream1, lo = /stream2

MONITOR_LANE = "lo"   # the lane a background consumer holds: substream is the cheap one

IDLE_TEARDOWN = 10.0  # seconds a stream keeps running after the last viewer leaves

STALE_AFTER = 5.0     # seconds without a new frame before a "live" lane is reported stale

# Collection: motion-triggered evidence plus the two kinds of repetition that
# would otherwise fill a review queue with the same picture.
MOTION_SIZE = (160, 90)        # every motion and duplicate decision is made on this grey frame

MOTION_THRESHOLD = 25          # per-pixel luma change (0-255) that counts as a changed pixel

MOTION_MIN_PIXELS = 40         # changed pixels that count as motion: a floor for a distant cat

# Lead-in context older than this is not context. A tick that arrives seconds late
# means the stream stalled or the machine slept, and what is still in the ring is
# minutes old: an event must not begin with it, or one card in a day would be
# filed under a time two hours before the pictures on it.
CONTEXT_MAX_AGE = 2.0

MOTION_SCENE_SPAN = 0.6        # changed region spanning this much of the frame is a lighting change

MOTION_SCENE_LUMA = 6          # mean grey-level jump that marks an exposure or IR-cut step

DEDUP_MERGE_SECONDS = 90.0     # a repeat this soon after an event extends that event instead

# Audit windows: short samples taken on a clock rather than on motion, because
# motion-selected evidence can only ever confirm what was already noticed. The
# interval is randomized per camera per sample so the set is not locked to clock
# hours, and it is deliberately coarse: ~2-3 samples a camera a day is enough to
# estimate a miss rate without burying the review queue in empty windows.
AUDIT_SECONDS = 3.0            # how long one sample runs
AUDIT_MIN_MINUTES = 240.0      # shortest gap between samples on one camera
AUDIT_MAX_MINUTES = 480.0      # longest gap

COLLECT_FPS = 3.0              # frames examined per camera per second

COLLECT_PRE_SECONDS = 5.0      # context kept from before the trigger

COLLECT_POST_SECONDS = 10.0    # an event ends this long after motion stops

COLLECT_HD_FPS = 1.0           # HD stills per second while an event is open

EVIDENCE_LO_QUALITY = 85       # JPEG quality for the stored substream context

EVIDENCE_HD_QUALITY = 85       # JPEG quality for a stored HD still

# 1x1 transparent GIF, used to drop an <img> stream without triggering a reload
BLANK_IMG = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"

IR_COLOUR_FRACTION = 0.005   # fewer than 0.5% of strongly coloured pixels = IR-cut filter off (monochrome)

DAY_HOURS = (7, 19)          # local-clock window used to tell "day" from "lights" (config `day_hours`)
