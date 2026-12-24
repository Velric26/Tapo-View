"""The cameras' own ONVIF event streams, off by default because most of them are unreliable."""

import re
import threading
import time
from collections.abc import Callable
from typing import Protocol
from urllib.parse import urlsplit

from tapo.console import log, pc_beep
from tapo.constants import ONVIF_PORT
from tapo.onvif import _onvif_raw, onvif_call


def onvif_subscribe(camera: dict, seconds: int = 120) -> tuple[str, str]:
    """Open a pull-point subscription; returns (address, reference), '' on failure.

    The reference is the device's own SubscriptionReference element, kept verbatim
    because Unsubscribe and Renew have to hand it back exactly as it arrived.
    """
    reply = onvif_call(camera, "Events", "http://www.onvif.org/ver10/events/wsdl/CreatePullPointSubscription",
                       "<CreatePullPointSubscription xmlns='http://www.onvif.org/ver10/events/wsdl'>"
                       f"<InitialTerminationTime>PT{seconds}S</InitialTerminationTime>"
                       "</CreatePullPointSubscription>")
    found = re.search(r"<[^>]*Address>([^<]+)<", reply)
    if not found:
        return "", ""
    address = found.group(1)
    element = re.search(r"<([\w:]*SubscriptionReference)\b.*?</\1>", reply, re.S)
    return address, element.group(0) if element else (
        f"<SubscriptionReference><Address>{address}</Address></SubscriptionReference>")

def onvif_unsubscribe(camera: dict, reference: str) -> None:
    """Hand the subscription back so the camera frees its slot immediately.

    A subscription outlives the process that opened it, and these cameras refuse
    a second one while the first is alive: without this, stopping and restarting
    the viewer blinds the alerts until the old subscription times out.
    """
    if not reference:
        return
    onvif_call(camera, "Events", "http://docs.oasis-open.org/wsn/b-2/Unsubscribe",
               f"<Unsubscribe xmlns='http://docs.oasis-open.org/wsn/b-2'>{reference}</Unsubscribe>",
               timeout=4.0)

def onvif_renew(camera: dict, reference: str, seconds: int = 120) -> bool:
    """Push the termination time out, so watching never pauses to resubscribe."""
    reply = onvif_call(camera, "Events", "http://docs.oasis-open.org/wsn/b-2/Renew",
                       f"<Renew xmlns='http://docs.oasis-open.org/wsn/b-2'>{reference}"
                       f"<TerminationTime>PT{seconds}S</TerminationTime></Renew>", timeout=4.0)
    return "<" in reply

def onvif_pull(camera: dict, address: str, timeout: int = 10, quiet: bool = False) -> str:
    """Long-poll the subscription for event messages."""
    parts = urlsplit(address)
    return _onvif_raw(parts.hostname or str(camera["host"]), parts.port or ONVIF_PORT, parts.path or "/",
                      "http://www.onvif.org/ver10/events/wsdl/PullMessages",
                      "<PullMessages xmlns='http://www.onvif.org/ver10/events/wsdl'>"
                      f"<Timeout>PT{timeout}S</Timeout><MessageLimit>8</MessageLimit></PullMessages>",
                      camera, timeout + 8, quiet)

def parse_events(xml: str) -> list[dict]:
    """Extract the 'this just happened' flags from a PullMessages reply.

    The cameras report SimpleItems such as IsMotion / IsPeople / IsLineCross /
    IsIntrusion / IsTamper; the value is only interesting when it is true. The
    attributes arrive in whatever order the firmware likes (these send
    Value before Name), so each item is read attribute by attribute.
    """
    events = []
    blocks = re.findall(r"<[^>]*NotificationMessage\b.*?</[^>]*NotificationMessage>", xml, re.S) \
        or re.findall(r"<[^>]*\bMessage\b.*?</[^>]*\bMessage>", xml, re.S)
    for block in blocks:
        topic = re.search(r"<[^>]*Topic[^>]*>([^<]+)<", block)
        for message in re.finditer(r"<[^>]*\bMessage\b([^>]*)>(.*?)</[^>]*\bMessage>", block, re.S):
            attributes, body = message.group(1), message.group(2)
            operation = re.search(r'PropertyOperation="([^"]+)"', attributes)
            when = re.search(r'UtcTime="([^"]+)"', attributes)
            items: dict[str, str] = {}
            for item in re.finditer(r"<[^>]*SimpleItem\b([^>]*)>", body):
                found = dict(re.findall(r'([\w:]+)="([^"]*)"', item.group(1)))
                name = found.get("Name")
                if name:
                    items[name] = found.get("Value", "")
            flags = {name: value for name, value in items.items() if name.startswith("Is")}
            if flags:      # an explicit state wins: "false" means it just ended
                kinds = [name[2:].lower() for name, value in flags.items() if value.strip().lower() == "true"]
            else:          # no state flag, so fall back to the topic it arrived on
                kinds = [topic.group(1).rsplit("/", 1)[-1].lower()] if topic else []
            for kind in kinds:
                events.append({"kind": kind, "at": when.group(1) if when else "",
                               "operation": operation.group(1) if operation else "",
                               "topic": topic.group(1) if topic else "", "items": items})
    return events

class EventSink(Protocol):
    config: dict

    def record_camera_event(self, camera: dict, event: dict, ring: Callable[[], None]) -> None: ...


class EventWatcher(threading.Thread):
    """Watches one camera's ONVIF events and rings the PC for the kinds that matter.

    These cameras publish person events (`IsPeople`), motion
    (`tns1:RuleEngine/CellMotionDetector/Motion`) and sometimes both for the same
    walk, and they raise motion for branches and passing cars too - so a person or
    pet rings the PC and motion only badges the tile unless `beep_on_motion` says
    otherwise. The per-camera bell stays the master switch.
    """

    ALERT_KINDS = ("people", "person", "human", "pet", "dog", "cat")
    BEEP_INTERVAL = 5.0
    RENEW_SECONDS = 60.0        # the subscription lives 120 s; renew well inside that
    PULL_RETRIES = 10           # dropped pulls tolerated before rebuilding (≈45 s of retries)

    def __init__(self, camera: dict, server: EventSink):
        super().__init__(name=f"events-{camera['id']}", daemon=True)
        self.camera = camera
        self.server = server
        self.stopped = threading.Event()
        self.output_lock = threading.Lock()
        self.state = "starting"
        self.error = ""
        self.last_beep = 0.0
        self.reference = ""     # the camera's SubscriptionReference, for renew/unsubscribe

    def run(self) -> None:
        backoff = 5.0
        while not self.stopped.is_set():
            address, reference = onvif_subscribe(self.camera)
            if not address:
                self.state, self.error = "error", "cannot subscribe"
                log(f"events {self.camera['id']}: cannot subscribe - retrying in {backoff:.0f}s")
                if self.stopped.wait(backoff):
                    break
                backoff = min(backoff * 2, 60.0)
                continue
            self.reference = reference
            self.state, self.error = "watching", ""
            log(f"events {self.camera['id']}: subscribed")
            renew_at = time.monotonic() + self.RENEW_SECONDS
            misses = 0
            answered = 0
            while not self.stopped.is_set():
                reply = onvif_pull(self.camera, address, quiet=True)
                if self.stopped.is_set():
                    break
                if reply.startswith("HTTP/1.1 200"):
                    misses = 0
                    answered += 1
                    for event in parse_events(reply):
                        with self.output_lock:
                            if self.stopped.is_set():
                                break
                            self.server.record_camera_event(
                                self.camera, event, lambda kind=event["kind"]: self._beep(kind))
                    if time.monotonic() >= renew_at:
                        if not onvif_renew(self.camera, reference):
                            self.state, self.error = "error", "renew failed"
                            break
                        renew_at = time.monotonic() + self.RENEW_SECONDS
                    continue
                # The C320WS and TC42 often drop the connection instead of waiting
                # out an idle pull (measured: the C210 answers every time, the
                # C320WS about one pull in six, the TC42 almost never).  That is
                # flakiness, not a dead subscription, so retry this one before
                # rebuilding it - rebuilding loses whatever the camera queued.
                misses += 1
                if misses > self.PULL_RETRIES:
                    self.state, self.error = "error", "subscription lost"
                    # Says whether the camera ever answered: a camera that answers
                    # and reports nothing has its rules unarmed, one that never
                    # answers is the flaky firmware.
                    log(f"events {self.camera['id']}: rebuilding after {misses} unanswered "
                        f"pulls ({answered} answered in this window)")
                    break
                # Hold the subscription while retrying: rebuilding it discards
                # whatever the camera queued, and queued motion is the whole point.
                if self.stopped.wait(min(0.5 * 2 ** (misses - 1), 8.0)):
                    break
            onvif_unsubscribe(self.camera, reference)   # free the camera's slot at once
            self.reference = ""
            if self.stopped.is_set():
                break
            log(f"events {self.camera['id']}: reconnecting")
            if self.stopped.wait(backoff):
                break
            backoff = min(backoff * 2, 60.0)
        self.state = "stopped"

    def _beep(self, kind: str) -> None:
        """Ring the PC for the kinds worth interrupting someone for."""
        if self.stopped.is_set() or not self.camera.get("beep", True):
            return
        if kind not in self.ALERT_KINDS and not (
                kind == "motion" and self.server.config.get("beep_on_motion")):
            return
        now = time.monotonic()
        if now - self.last_beep < self.BEEP_INTERVAL:      # never machine-gun the speaker
            return
        self.last_beep = now
        log(f"{self.camera.get('host')}: {kind} - beeping")
        pc_beep()

    def stop(self) -> None:
        """Prevent further output; the worker hands back its subscription on exit."""
        with self.output_lock:
            self.stopped.set()
