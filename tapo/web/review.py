"""The review API: what the review page asks for, and how a judgement is stored.

The page itself is a contact sheet of events - what the collector stored, with
the frames it kept - and this is everything it needs to draw and act on: a page
of events with filters, the pixels for a card (thumbnail, context frames, HD
stills), and the two write paths, labelling and undo.

Two rules are enforced here rather than trusted to the page:

- an event nobody has opened is never given a negative label. Judging is an
  explicit act, and "nothing present" is a judgement like any other.
- labels are a closed vocabulary. Anything else is refused with a 400 instead of
  being stored and quietly ignored later.
"""

import json
from pathlib import Path

from tapo.detect.yolox import WATCHED
from tapo.store import LABEL_WORDS

EVENT_PAGE = 48          # cards per request: a sitting, not a scroll marathon


class Review:
    """Everything the review page needs, over one database connection.

    The connection is separate from the collector's own so that reviewing works
    whether or not collection is running, and neither has to wait on the other;
    the database is in WAL mode for that reason.
    """

    def __init__(self, store):
        self.store = store

    # -- helpers ------------------------------------------------------------ #

    @staticmethod
    def _json(payload: dict, status: int = 200) -> tuple[int, str, bytes]:
        return status, "application/json", json.dumps(payload).encode("utf-8")

    def get(self, parts: list[str], query: dict) -> tuple[int, str, bytes]:
        """What `/api/<parts>` answers while Review is enabled."""
        match parts:
            case ["events"]:
                return self.events(query)
            case ["event", event_id]:
                return self.detail(event_id)
            case ["event", event_id, "thumb"]:
                return self.thumbnail(event_id)
            case ["event", event_id, "frame"]:
                return self.frame(event_id, query)
        return self._json({"error": "unknown route"}, 404)

    def post(self, parts: list[str], payload: dict) -> tuple[int, str, bytes]:
        match parts:
            case ["event", event_id, "labels"]:
                return self.label(event_id, payload)
            case ["events", "labels"]:
                return self.label_many(payload)
            case ["undo"]:
                return self.undo()
        return self._json({"error": "unknown route"}, 404)

    def _page_args(self, query: dict) -> dict:
        get = lambda key, default="": (query.get(key) or [default])[0]      # noqa: E731 - tiny reader
        try:
            limit = int(get("limit", str(EVENT_PAGE)))
            offset = int(get("offset", "0"))
        except ValueError:
            limit, offset = EVENT_PAGE, 0
        order = get("order", "newest")
        kind = get("kind")
        return {"camera": get("camera"), "state": get("state"), "labels": get("labels"),
                "reviewed": get("reviewed"), "order": order,
                "kind": kind if kind in ("motion", "audit") else "",
                "limit": max(1, min(limit, 200)), "offset": max(0, offset)}

    # -- reads -------------------------------------------------------------- #

    def events(self, query: dict) -> tuple[int, str, bytes]:
        args = self._page_args(query)
        events = self.store.list_events(**args)
        total = self.store.count_events(camera=args["camera"], state=args["state"],
                                        labels=args["labels"], reviewed=args["reviewed"],
                                        kind=args["kind"])
        scores = self.store.events_prediction_scores(events)
        for event in events:
            event["prediction"] = {word: score for word, score in scores[event["id"]].items()
                                   if word in WATCHED}
        return self._json({"events": events, "total": total, "offset": args["offset"],
                           "limit": args["limit"], "order": args["order"],
                           "summary": self.store.review_summary(),
                           "labels": list(LABEL_WORDS)})

    def detail(self, event_id: str) -> tuple[int, str, bytes]:
        event = self.store.event(event_id)
        if event is None:
            return self._json({"error": "no such event"}, 404)
        predictions = self.store.event_predictions(event, limit=200)
        event["prediction"] = {word: score for word, score
                               in self.store.event_prediction_scores(event).items()
                               if word in WATCHED}
        return self._json({"event": event, "predictions": predictions})

    def thumbnail(self, event_id: str) -> tuple[int, str, bytes]:
        """The card image: the stored thumbnail, or the first context frame."""
        blob = self.store.thumbnail(event_id)
        if blob:
            return 200, "image/jpeg", blob
        found = self._frame_file(event_id, index=0, lane="lo") or self._frame_file(event_id, index=0, lane="hi")
        if found is None:
            return 404, "text/plain", b"no picture for this event"
        try:
            return 200, "image/jpeg", found.read_bytes()
        except FileNotFoundError:
            return 404, "text/plain", b"picture was pruned"

    def frame(self, event_id: str, query: dict) -> tuple[int, str, bytes]:
        get = lambda key, default="": (query.get(key) or [default])[0]      # noqa: E731
        try:
            index = int(get("i", "0"))
        except ValueError:
            return 400, "text/plain", b"i must be a number"
        lane = get("lane", "lo")
        if lane not in ("lo", "hi"):
            return 400, "text/plain", b"lane must be lo or hi"
        found = self._frame_file(event_id, index, lane)
        if found is None:
            return 404, "text/plain", b"no such frame"
        try:
            return 200, "image/jpeg", found.read_bytes()
        except FileNotFoundError:
            return 404, "text/plain", b"frame was pruned"

    def _frame_file(self, event_id: str, index: int, lane: str) -> Path | None:
        """A stored frame, but only from inside its own event directory.

        The paths come out of the database, so they are treated as untrusted: a
        row that points outside the event's folder is not served at all.
        """
        event = self.store.event(event_id)
        if event is None:
            return None
        directory = Path(event["directory"]).resolve()
        matching = [f for f in event["frames_list"] if f["lane"] == lane]
        if index < 0 or index >= len(matching):
            return None
        candidate = Path(matching[index]["path"])
        try:
            resolved = candidate.resolve()
        except OSError:
            return None
        if directory not in resolved.parents or not resolved.is_file():
            return None
        return resolved

    # -- writes ------------------------------------------------------------- #

    def label(self, event_id: str, payload: dict) -> tuple[int, str, bytes]:
        labels = payload.get("labels")
        review = payload.get("review")
        if labels is not None and not isinstance(labels, list):
            return self._json({"error": "labels must be a list"}, 400)
        if review not in (None, "", "reviewed", "unreviewed"):
            return self._json({"error": "review must be reviewed or unreviewed"}, 400)
        try:
            state = self.store.label(event_id, labels, review or None)
        except ValueError as error:
            return self._json({"error": str(error), "labels": list(LABEL_WORDS)}, 400)
        if state is None:
            return self._json({"error": "no such event"}, 404)
        return self._json({"event": state, "summary": self.store.review_summary()})

    def label_many(self, payload: dict) -> tuple[int, str, bytes]:
        ids = payload.get("events")
        if not isinstance(ids, list) or not ids:
            return self._json({"error": "events must be a non-empty list of ids"}, 400)
        labels = payload.get("labels")
        review = payload.get("review")
        if labels is not None and not isinstance(labels, list):
            return self._json({"error": "labels must be a list"}, 400)
        try:
            result = self.store.label_many([str(i) for i in ids], labels, review or None)
        except ValueError as error:
            return self._json({"error": str(error), "labels": list(LABEL_WORDS)}, 400)
        return self._json({**result, "summary": self.store.review_summary()})

    def undo(self) -> tuple[int, str, bytes]:
        result = self.store.undo()
        if result is None:
            return self._json({"error": "nothing to undo"}, 409)
        return self._json({**result, "summary": self.store.review_summary()})
