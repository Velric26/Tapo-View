"""Pan and tilt, including the watchdog that stops the motors when the page stops asking."""

import re
import threading

from tapo.console import log
from tapo.onvif import capability_services, onvif_cache, onvif_call

PTZ_WATCHDOG_SECONDS = 6.0
PTZ_CAPABILITY_RETRY_SECONDS = 10.0

class _Motion:
    def __init__(self, camera: dict):
        self.camera = camera
        self.lock = threading.RLock()
        self.generation = 0
        self.timer: threading.Timer | None = None
        self.active = False
        self.closing = False
        self.idle = threading.Event()
        self.idle.set()


_MOTIONS: dict[str, _Motion] = {}
_MOTIONS_LOCK = threading.Lock()


def _motion(camera: dict) -> _Motion:
    camera_id = str(camera["id"])
    with _MOTIONS_LOCK:
        state = _MOTIONS.get(camera_id)
        if state is None:
            state = _MOTIONS[camera_id] = _Motion(camera)
        return state

def ptz_profile(camera: dict) -> str:
    """A media profile token, needed by the PTZ move calls."""
    cache = onvif_cache(camera)
    if "profile" not in cache:
        media = onvif_call(camera, "Media", "http://www.onvif.org/ver10/media/wsdl/GetProfiles",
                           "<GetProfiles xmlns='http://www.onvif.org/ver10/media/wsdl'/>")
        token = re.search(r"<[^>]*Profiles[^>]*token=\"([^\"]+)\"", media)
        if media.startswith("HTTP/1.1 200\r\n") and token:
            cache["profile"] = token.group(1)
    return cache.get("profile", "")

def ptz_available(camera: dict) -> bool:
    """Whether this camera advertises a PTZ service (cached)."""
    cache = onvif_cache(camera)
    if "ptz" not in cache:
        caps = onvif_call(camera, "Device", "http://www.onvif.org/ver10/device/wsdl/GetCapabilities",
                          "<GetCapabilities xmlns='http://www.onvif.org/ver10/device/wsdl'>"
                          "<Category>All</Category></GetCapabilities>")
        services = capability_services(caps)
        if services is not None:
            cache["ptz"] = bool(services.get("PTZ"))
    return bool(cache.get("ptz"))

def ptz_supported(camera: dict) -> bool:
    """Cache-only read, so serving a page never blocks on a probe."""
    return bool(onvif_cache(camera).get("ptz"))

def ptz_move(camera: dict, x: float, y: float) -> bool:
    """ContinuousMove: run the motors at this velocity. x pans, y tilts (-1..1).

    No Timeout element: this firmware answers 500 to it (verified against the
    camera). The safety stop lives on our side instead - see _arm_watchdog.
    """
    state = _motion(camera)
    with state.lock:
        if state.closing:
            return False
        state.camera = camera
        token = ptz_profile(camera)
        if not token:
            return False
        body = (f"<ContinuousMove xmlns='http://www.onvif.org/ver20/ptz/wsdl'><ProfileToken>{token}</ProfileToken>"
                f"<Velocity><PanTilt x='{x:.3f}' y='{y:.3f}' xmlns='http://www.onvif.org/ver10/schema'/></Velocity>"
                "</ContinuousMove>")
        # A lost response does not prove the camera rejected the move.
        state.active = True
        state.idle.clear()
        _arm_watchdog(state)
        reply = onvif_call(camera, "PTZ", "http://www.onvif.org/ver20/ptz/wsdl/ContinuousMove", body)
        return reply.startswith("HTTP/1.1 200\r\n")

def _arm_watchdog(state: _Motion) -> None:
    """Caller holds this camera's command lock; callbacks belong to one generation."""
    if state.timer is not None:
        state.timer.cancel()
    state.generation += 1
    timer = threading.Timer(PTZ_WATCHDOG_SECONDS, _watchdog_fired,
                            args=(state, state.generation))
    timer.daemon = not state.closing
    state.timer = timer
    timer.start()


def _watchdog_fired(state: _Motion, generation: int) -> None:
    with state.lock:
        if generation != state.generation or not state.active:
            return
        state.timer = None
        log(f"ptz watchdog: stopping {state.camera.get('host')} (no current move command)")
        _stop_motion(state)


def _stop_motion(state: _Motion) -> bool:
    """A failed stop keeps the deadline; a fired deadline schedules the next attempt."""
    token = ptz_profile(state.camera)
    reply = ""
    if token:
        body = (f"<Stop xmlns='http://www.onvif.org/ver20/ptz/wsdl'><ProfileToken>{token}</ProfileToken>"
                "<PanTilt>true</PanTilt><Zoom>false</Zoom></Stop>")
        reply = onvif_call(state.camera, "PTZ", "http://www.onvif.org/ver20/ptz/wsdl/Stop", body)
    ok = reply.startswith("HTTP/1.1 200\r\n")
    if ok:
        state.active = False
        state.generation += 1
        if state.timer is not None:
            state.timer.cancel()
            state.timer = None
        state.idle.set()
    elif state.active and (state.timer is None or state.closing):
        _arm_watchdog(state)
    return ok


def ptz_stop(camera: dict) -> bool:
    state = _motion(camera)
    with state.lock:
        state.camera = camera
        return _stop_motion(state)


def ptz_start(cameras: list[dict]) -> None:
    """Permit commands for the new service lifetime, without losing a pending stop."""
    for camera in cameras:
        state = _motion(camera)
        with state.lock:
            state.camera = camera
            state.closing = False


def ptz_shutdown(cameras: list[dict]) -> None:
    """Reject late moves and tell active motors to stop, without waiting for the answers."""
    states = [_motion(camera) for camera in cameras]
    for camera, state in zip(cameras, states, strict=True):
        with state.lock:
            state.camera = camera
            state.closing = True
    for state in states:
        with state.lock:
            if state.active and not _stop_motion(state):
                log(f"ptz shutdown: waiting for {state.camera.get('host')} to acknowledge Stop")


def ptz_wait(cameras: list[dict]) -> None:
    """Keep the safety workers alive until every motor has acknowledged Stop, however long."""
    for camera in cameras:
        _motion(camera).idle.wait()

def warm_capabilities(cameras: list[dict], stopped: threading.Event) -> None:
    """Discover unknown capabilities without blocking pages, including late camera recovery."""
    while not stopped.is_set():
        for camera in cameras:
            if stopped.is_set():
                return
            if "ptz" in onvif_cache(camera):
                continue
            try:
                ptz_available(camera)
            except Exception as exc:                  # an offline camera must not stop other probes
                log(f"capability probe for {camera.get('host')} failed: {exc}")
        stopped.wait(PTZ_CAPABILITY_RETRY_SECONDS)
