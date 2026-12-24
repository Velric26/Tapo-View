"""What the cameras saw lately: the lines on the tiles and the list beside them."""

import threading
import time


class Detections:
    """The latest alerts of this run, in memory only."""

    def __init__(self) -> None:
        self._entries: list[dict] = []
        self._lock = threading.Lock()

    def add(self, camera: dict, kind: str, score: float, at: str) -> dict:
        entry = {"id": camera["id"], "host": camera.get("host", ""), "kind": kind, "score": round(float(score), 3),
                 "at": at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "time": time.time()}
        with self._lock:
            self._entries.append(entry)
            del self._entries[:-50]
        return entry

    def since(self, seconds: float) -> list[dict]:
        """Generous, because every tile keeps its own few lines out of this one list and
        a busy camera must not crowd out others."""
        cutoff = time.time() - seconds
        with self._lock:
            return [entry for entry in self._entries if entry["time"] >= cutoff]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def merged(found: list[dict], limit: int) -> list[dict]:
    """Newest first, with the same subject seen again within a minute as one entry.

    Without that, a restless dog would fill the list. Footage wins over a bare alert,
    because it can be opened.
    """
    entries: list[dict] = []
    latest: dict[tuple[str, str], dict] = {}
    for event in sorted(found, key=lambda item: (item["start"], not item["footage"])):
        kind = "pet" if event["kind"] in ("dog", "cat") else str(event["kind"])
        key = (event["camera"], kind)
        previous = latest.get(key)
        if previous is not None and event["start"] - previous["end"] <= 60:
            previous["end"] = max(previous["end"], event["end"])
            if event["footage"] and not previous["footage"]:
                previous.update(start=event["start"], footage=True)
            continue
        latest[key] = event
        entries.append(event)
    return sorted(entries, key=lambda item: item["start"], reverse=True)[:limit]
