"""Saved pictures of events, their labels, and what the labels say."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from tapo.collector import Collector
from tapo.motion import thumbnail_jpeg
from tapo.store import Store
from tapo.web.server import ViewerServer
from tests.common import (
    FakeRegistry,
    add_frame,
    check,
    free_port,
    get,
    patch_globals,
    raw_anchors,
    stored,
)

if TYPE_CHECKING:


    pass

def check_store(scratch: Path) -> None:
    print("\nStore")
    restore = patch_globals(EVENTS_DIR=scratch / "events", EVENTS_DB=scratch / "events.db",
                            LOG_PATH=scratch / "store.log")
    try:
        store = Store({"store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0})
        folder = (scratch / "events") / "camA" / "20260101" / "camA-20260101-000000"
        folder.mkdir(parents=True, exist_ok=True)
        frame = folder / "lo-000000-000.jpg"
        frame.write_bytes(b"x" * 1000)
        store.record_event({"id": "camA-20260101-000000", "camera": "camA", "name": "Fixture",
                            "model": "", "state": "ir", "started": time.time(), "ended": time.time() + 1,
                            "motion": 0.01, "box": None, "thumbnail": None, "directory": str(folder),
                            "frames": 1, "hd_frames": 0, "bytes": 1000, "merged": 0,
                            "review": "unreviewed", "labels": None})
        add_frame(store, "camA-20260101-000000", "lo", time.time(), frame, 1000)
        totals = store.totals()
        check("an event and its frame are indexed", totals["events"] == 1 and totals["frames"] == 1,
              str(totals))
        check("recent() reports the stored directory", bool(store.recent(1)[0]["directory"]))
        store.max_bytes = 1                                  # force a prune
        removed = store.enforce()
        check("pruning removes unlabelled evidence", removed == 1 and store.totals()["events"] == 0)
        check("pruning removes the files too", not frame.exists())

        # A budget that cannot be met has to say so: with only labelled evidence left,
        # enforce() cannot free anything, and the collector must stop rather than grow
        # past the dial and report itself inside it.
        keep = (scratch / "events") / "camA" / "20260101" / "camA-20260101-000001"
        keep.mkdir(parents=True, exist_ok=True)
        (keep / "lo-000000-000.jpg").write_bytes(b"x" * 1000)
        store.record_event({"id": "camA-20260101-000001", "camera": "camA", "name": "Fixture",
                            "model": "", "state": "ir", "started": time.time(),
                            "ended": time.time() + 1, "motion": 0.01, "box": None,
                            "thumbnail": None, "directory": str(keep), "frames": 1,
                            "hd_frames": 0, "bytes": 5000, "merged": 0,
                            "review": "reviewed", "labels": json.dumps(["person"])})
        store.max_bytes = 1
        store.enforce()
        # The collector asks before it writes, so that is where the reason appears.
        allowed = store.can_write()
        check("protected evidence over budget blocks further collection",
              allowed is False and store.over_budget == 4999,
              f"{store.over_budget} over")
        store.close()

        # The live database has a predictions table without a model column, because
        # it was written before there was a second model to attribute anything to.
        # Opening it must migrate it rather than fail, and the old rows must read as
        # unattributed instead of being credited to whatever model is configured now.
        import sqlite3
        legacy = scratch / "legacy.db"
        connection = sqlite3.connect(legacy)
        connection.executescript(
            "CREATE TABLE predictions (id INTEGER PRIMARY KEY, camera TEXT, at REAL,"
            " class TEXT, score REAL, x REAL, y REAL, w REAL, h REAL);"
            "INSERT INTO predictions (camera, at, class, score) VALUES ('camA', 1.0, 'person', 0.9);")
        connection.commit()
        connection.close()
        restore_legacy = patch_globals(EVENTS_DB=legacy)
        try:
            migrated = Store({"store_max_gb": 20, "store_max_age_days": 0,
                                      "store_reserve_gb": 0})
            columns = {row["name"] for row in migrated.db.execute("PRAGMA table_info(predictions)")}
            check("a predictions table from before the model column is migrated, not rejected",
                  "model" in columns, str(sorted(columns)))
            check("and its old rows are reported as unattributed rather than guessed",
                  "(not recorded)" in migrated.prediction_models(), str(migrated.prediction_models()))
            migrated.add_predictions("camA", 2.0, (360, 640),
                                     [{"class": "dog", "score": 0.8, "box": [0.1, 0.1, 0.1, 0.1]}],
                                     model="yolox_m.onnx")
            check("a row written now names the model that wrote it",
                  migrated.prediction_models().get("yolox_m.onnx", {}).get("rows") == 1,
                  str(migrated.prediction_models()))
            migrated.close()
        finally:
            restore_legacy()
        # Undo has to put back the whole judgement, not only the words: a card that was
        # labelled and then marked reviewed goes back to labelled and unreviewed. The
        # event row holds the change being undone, so it cannot be the fallback.
        undo_store = Store({"store_max_gb": 20, "store_max_age_days": 14,
                                    "store_reserve_gb": 0})
        undo_store.record_event({"id": "camA-20260101-000300", "camera": "camA", "name": "Fixture",
                                 "model": "", "state": "ir", "started": time.time(),
                                 "ended": time.time() + 1, "motion": 0.01, "box": None,
                                 "thumbnail": None, "directory": str(folder), "frames": 0,
                                 "hd_frames": 0, "bytes": 1000, "merged": 0,
                                 "review": "unreviewed", "labels": None})
        undo_store.label("camA-20260101-000300", ["dog"], None)
        undo_store.label("camA-20260101-000300", None, "reviewed")
        state = undo_store.undo()
        check("undoing a mark-reviewed keeps the words and unreviews the card",
              state is not None and state["state"]["labels"] == ["dog"]
              and state["state"]["review"] == "unreviewed", str(state))
        state = undo_store.undo()
        check("and undoing the words leaves the card unjudged again",
              state is not None and state["state"]["labels"] == []
              and state["state"]["review"] == "unreviewed", str(state))
        undo_store.close()
    finally:
        restore()


def check_review(scratch: Path) -> None:
    """The review API: listing, judging, undoing, and the pixels it serves."""
    print("\nReview")
    import numpy as np

    __import__("tapoview")
    restore = patch_globals(EVENTS_DIR=scratch / "review-events", EVENTS_DB=scratch / "review-events.db",
                            CONFIG_PATH=scratch / "review-cameras.json", LOG_PATH=scratch / "review.log")
    try:
        store = Store({"store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0})
        picture = thumbnail_jpeg(np.full((90, 160), 120, dtype=np.uint8))
        assert picture is not None
        events = [("camA-20260101-000000", "camA", 3, 1), ("camA-20260101-000100", "camA", 1, 0)]
        for position, (event_id, camera, lo_count, hd_count) in enumerate(events):
            folder = (scratch / "review-events") / camera / "20260101" / event_id
            folder.mkdir(parents=True, exist_ok=True)
            # an hour apart, so a prediction inside one window is provably outside
            # the other: the join between predictions and events is by time
            began = time.time() + position * 3600
            store.record_event({"id": event_id, "camera": camera, "name": "Fixture", "model": "",
                                "state": "ir", "started": began, "ended": began + 2,
                                "motion": 0.03, "box": None, "thumbnail": picture,
                                "directory": str(folder), "frames": lo_count, "hd_frames": hd_count,
                                "bytes": 1000, "merged": 0, "review": "unreviewed", "labels": None})
            for lane, count in (("lo", lo_count), ("hi", hd_count)):
                for index in range(count):
                    path = folder / f"{lane}-00000{index}.jpg"
                    path.write_bytes(picture)
                    add_frame(store, event_id, lane, began, path, len(picture))
        # a row pointing outside its event folder: it must not be served
        escape = scratch / "outside.jpg"
        escape.write_bytes(picture)
        add_frame(store, "camA-20260101-000100", "lo", time.time() + 3601, escape, len(picture))
        # what the detector would have seen during the first event, plus a box far
        # outside it and one class nobody watches
        inside = store.event("camA-20260101-000000")
        assert inside is not None
        middle = (inside["started"] + inside["ended"]) / 2
        store.add_predictions("camA", middle, (360, 640), [
            {"class": "person", "score": 0.71, "box": [0.1, 0.2, 0.05, 0.1]},
            {"class": "car", "score": 0.90, "box": [0.5, 0.5, 0.2, 0.2]}])
        store.add_predictions("camA", middle - 7200, (360, 640),
                              [{"class": "person", "score": 0.99, "box": [0.0, 0.0, 0.1, 0.1]}])
        store.close()

        config = {"cameras": [], "camera_events": False, "bind": "127.0.0.1",
                  "review_enabled": True}
        port = free_port()
        server = ViewerServer(config, ("127.0.0.1", port))
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        try:

            status, payload = get(base + "/api/events")
            listing = json.loads(payload)
            first = next(item for item in listing["events"] if item["id"] == "camA-20260101-000000")
            check("a card carries what the detector saw", first.get("prediction") == {"person": 0.71},
                  str(first.get("prediction")))
            check("and only the classes this project watches",
                  "car" not in (first.get("prediction") or {}))
            other = next(item for item in listing["events"] if item["id"] == "camA-20260101-000100")
            check("an event nobody looked at has no detector line",
                  not other.get("prediction"), str(other.get("prediction")))

            detail_status, detail_payload = get(base + "/api/event/camA-20260101-000000")
            detail = json.loads(detail_payload)
            seen = detail.get("predictions") or []
            check("the detail carries the boxes themselves", len(seen) == 2, str(len(seen)))
            check("with the class, score and a normalised box",
                  bool(seen) and all(set(("class", "score", "x", "y", "w", "h")) <= set(item)
                                     for item in seen))
            check("and never a prediction from outside the event",
                  all(item["score"] != 0.99 for item in seen), str([item["score"] for item in seen]))

            check("/api/events lists the events", status == 200 and len(listing["events"]) == 2, str(status))
            check("the summary counts what is unreviewed",
                  listing["summary"]["total"] == 2 and listing["summary"]["unreviewed"] == 2)
            check("the label vocabulary is published", "person" in listing["labels"])

            status, payload = get(base + "/api/event/camA-20260101-000000")
            detail = json.loads(payload)["event"]
            check("/api/event/<id> returns the frames", status == 200 and len(detail["frames_list"]) == 4,
                  f"found {len(detail['frames_list'])}")

            status, blob = get(base + "/api/event/camA-20260101-000000/thumb")
            check("a thumbnail is a JPEG", status == 200 and blob[:2] == b"\xff\xd8", str(status))
            status, blob = get(base + "/api/event/camA-20260101-000000/frame?lane=lo&i=0")
            check("a context frame is served", status == 200 and blob[:2] == b"\xff\xd8", str(status))
            status, _ = get(base + "/api/event/camA-20260101-000000/frame?lane=lo&i=99")
            check("an out-of-range frame is 404", status == 404, str(status))
            status, _ = get(base + "/api/event/camA-20260101-000000/frame?lane=sideways")
            check("an unknown lane is 400", status == 400, str(status))
            status, _ = get(base + "/api/event/camA-20260101-000100/frame?lane=lo&i=1")
            check("a frame row pointing outside its event is refused", status == 404, str(status))
            status, _ = get(base + "/api/event/nope")
            check("an unknown event is 404", status == 404, str(status))

            def post(path, payload):
                request = urllib.request.Request(base + path, method="POST",
                                                 data=json.dumps(payload).encode(),
                                                 headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(request, timeout=8) as response:
                        return response.status, json.load(response)
                except urllib.error.HTTPError as error:
                    return error.code, json.loads(error.read() or b"{}")

            status, result = post("/api/event/camA-20260101-000000/labels",
                                  {"labels": ["person"], "review": "reviewed"})
            check("judging an event stores the label", status == 200 and result["event"]["labels"] == ["person"])
            check("and marks it reviewed", result["event"]["review"] == "reviewed")
            check("the summary follows", result["summary"]["reviewed"] == 1)

            status, payload = get(base + "/api/events?reviewed=no")
            check("filtering to unjudged works", len(json.loads(payload)["events"]) == 1)
            status, payload = get(base + "/api/events?labels=person")
            check("filtering by label works", len(json.loads(payload)["events"]) == 1)

            status, _ = get(base + "/api/undo")
            check("undo cannot be performed by a GET", status == 404, f"status={status}")
            status, result = post("/api/undo", {})
            check("undo returns the event to unjudged",
                  status == 200 and result["state"]["labels"] == [] and result["state"]["review"] == "unreviewed")
            check("undo updates the summary", result["summary"]["reviewed"] == 0)

            status, result = post("/api/event/camA-20260101-000000/labels", {"labels": ["giraffe"]})
            check("a word outside the vocabulary is refused", status == 400, str(status))
            status, result = post("/api/event/camA-20260101-000000/labels", {"labels": ["none"]})
            check("nothing present is a label like any other", status == 200 and result["event"]["labels"] == ["none"])
            status, _ = post("/api/event/nope/labels", {"labels": ["person"]})
            check("judging an unknown event is 404", status == 404, str(status))
            status, result = post("/api/events/labels",
                                  {"events": ["camA-20260101-000000", "camA-20260101-000100"],
                                   "labels": ["dog"], "review": "reviewed"})
            check("a bulk judgement updates the selection", status == 200 and result["updated"] == 2, str(result))
            check("bulk judgement is recorded in the summary", result["summary"]["judged"] == 2)

            # A bulk "Mark reviewed" carries no labels. That must mean "said nothing
            # about labels", not "clear them": the words are the judgement, and they
            # are also what stops the event being pruned.
            post("/api/event/camA-20260101-000000/labels", {"labels": ["person"],
                                                            "review": "reviewed"})
            status, result = post("/api/events/labels",
                                  {"events": ["camA-20260101-000000"], "review": "reviewed"})
            check("a bulk review that names no labels keeps the ones a person wrote",
                  status == 200 and result.get("updated") == 1, str(status))
            status, payload = get(base + "/api/event/camA-20260101-000000")
            kept = json.loads(payload)["event"]
            # the detail endpoint serves the stored JSON text, which is what the
            # page parses (review.html: JSON.parse(event.labels))
            check("and the card still shows them",
                  json.loads(kept["labels"] or "[]") == ["person"], str(kept["labels"]))
            check("which is also what keeps the event from being pruned",
                  kept["review"] == "reviewed" and kept["labels"] != [],
                  f"labels={kept['labels']} review={kept['review']}")
            # Undo putting back the *pair* rather than only the words is checked in the
            # store checks, where the revision history can be built exactly: both cards
            # here were already reviewed by the bulk step above, so after one undo the
            # right answer for them is still "reviewed" - an earlier revision says so.
            status, result = post("/api/events/labels", {"events": []})
            check("an empty bulk judgement is refused", status == 400, str(status))
        finally:
            server.stop()
            server.server_close()
    finally:
        restore()


def check_review_regressions(scratch: Path) -> None:
    """Retention, missing observations and independent event evidence."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np

    from tapo import evaluate as ev
    from tapo.store import Store
    restore = patch_globals(EVENTS_DIR=scratch / "fix-events", EVENTS_DB=scratch / "fix.db",
                            LOG_PATH=scratch / "fix.log")
    store = peer = collector = None
    try:
        config = {"review_enabled": True, "store_max_gb": 20, "store_max_age_days": 1, "store_reserve_gb": 0}
        store = Store(config)
        peer = Store(config)
        now = time.time()
        with store.db:
            store.db.execute("UPDATE meta SET value=? WHERE key='alerts_since'", (str(now - 20),))

        def event(event_id, *, ended: float | None = now, started=now - 10, labels=None, camera="camA"):
            directory = scratch / "fix-events" / event_id
            directory.mkdir(parents=True, exist_ok=True)
            return {"id": event_id, "camera": camera, "name": event_id, "model": "",
                    "state": "day", "started": started, "ended": ended, "motion": 0.1,
                    "box": None, "thumbnail": None, "directory": str(directory),
                    "frames": 0, "hd_frames": 0, "bytes": 0, "merged": 0,
                    "review": "reviewed" if labels is not None else "unreviewed", "labels": labels}

        active = event("active", ended=None)
        store.begin_event(active)
        image = Path(active["directory"]) / "lo.jpg"
        image.write_bytes(b"x" * 100)
        add_frame(store, "active", "lo", now, image, 100)
        peer.max_bytes = 1
        active_row = peer.event("active")
        assert active_row is not None, "active fixture event must be indexed for other connections"
        check("an active event is indexed before retention and retains its byte count",
              active_row["bytes"] == 100 and peer.enforce() == 0 and image.exists())
        store.record_event(dict(active, ended=now, frames=1, bytes=100))
        peer.label("active", None, "reviewed")
        peer.label("active", ["dog"], None)
        undo = peer.undo()
        assert undo is not None, "the preceding label operation must be undoable"
        restored = undo["state"]
        check("undoing labels after review restores the independent baseline",
              restored["labels"] == [] and restored["review"] == "reviewed")
        removed = store.enforce()
        active_row = store.event("active")
        assert active_row is not None, "reviewed fixture event must survive retention"
        check("another connection's review protects the event under pressure",
              removed == 0 and active_row["review"] == "reviewed")
        reopened = store.begin_event(dict(active, merged=1, frames=1, bytes=100), reopen=True)
        active_row = peer.event("active")
        assert active_row is not None, "reopened fixture event must remain indexed"
        check("reopening preserves authoritative review and labels",
              reopened and active_row["review"] == "reviewed" and active_row["ended"] is None)
        check("reopening a missing event does not resurrect its row",
              not store.begin_event(event("missing"), reopen=True)
              and peer.event("missing") is None)

        locked = event("locked")
        store.record_event(locked)
        locked_path = Path(locked["directory"]) / "lo.jpg"
        locked_path.write_bytes(b"x" * 80)
        add_frame(store, "locked", "lo", now, locked_path, 80)
        store.record_event(dict(locked, frames=1, bytes=80))
        original_unlink = Path.unlink
        def deny_locked(path, *args, **kwargs):
            if path == locked_path:
                raise PermissionError("fixture lock")
            return original_unlink(path, *args, **kwargs)
        store.max_bytes = 1
        with patch.object(Path, "unlink", deny_locked):
            removed = store.enforce()
        locked_row = store.event("locked")
        assert locked_row is not None, "failed deletion must retain its fixture event"
        check("failed deletion retains its file index and charged bytes",
              removed == 0 and locked_path.exists() and locked_row["bytes"] == 80
              and store.totals()["bytes"] == 180 and store.over_budget == 179)
        check("a later retention pass retries deletion", store.enforce() == 1
              and not locked_path.exists() and store.event("locked") is None)
        store.max_bytes = peer.max_bytes = 20_000_000_000

        old = event("old-reviewed", started=now - 200000, ended=now - 199990,
                    labels=json.dumps(["dog"]), camera="old")
        store.record_event(old)
        store.add_predictions("old", old["started"] + 5, (90, 160),
                              [{"class": "dog", "score": 0.8, "box": [0, 0, 1, 1]}])
        store.enforce()
        check("retained judged windows keep their operational predictions",
              store.event_prediction_scores(old) == {"dog": 0.8}
              and store.event_has_observations(old))
        zero = event("observed-empty", labels=json.dumps(["dog"]), camera="empty")
        absent = event("unavailable", started=now + 100, ended=now + 110,
                       labels=json.dumps(["dog"]), camera="empty")
        store.record_event(zero)
        store.record_event(absent)
        store.record_observation("empty", now - 5, model="fixture")
        rows = ev.verdicts(store, camera="empty")
        counts = ev.confusion(rows, "dog", 0.5)
        check("observed empty frames are misses; unavailable frames are excluded",
              counts == {"tp": 0, "fp": 0, "fn": 1, "tn": 0, "skipped": 1}
              and ev.rates(counts)["recall"] == 0)
        store.add_predictions("empty", now - 5, (90, 160),
                              [{"class": "person", "score": 0.99, "box": [0, 0, 1, 1]}] * 401
                              + [{"class": "dog", "score": 0.8, "box": [0, 0, 1, 1]}])
        check("per-class summaries never lose a rarer lower-scored class",
              store.event_prediction_scores(zero)["dog"] == 0.8)
        store.record_alert("empty", "pet", 0.8, now - 5)
        pet = ev.alert_economy(store, ev.verdicts(store, camera="empty"))
        check("a pet ring fulfils a dog encounter without a wrong-class or missed count",
              pet["correct"] == 1 and pet["wrong_class"] == pet["missed"] == 0)
        store.add_predictions("camA", now - 3, (90, 160),
                              [{"class": "cat", "score": 0.7, "box": [0, 0, 1, 1]}])
        active_row = peer.event("active")
        assert active_row is not None, "open fixture event must remain indexed"
        check("open events include predictions more than one second after opening",
              store.event_prediction_scores(active_row).get("cat") == 0.7)

        still = np.full((360, 640, 3), 40, dtype=np.uint8)
        moved = still.copy()
        moved[120:220, 240:360] = 255
        changed = moved.copy()
        changed[30:130, 30:140] = 255
        camera = {"id": "overlap"}
        collector = Collector(dict(config, cameras=[camera], collect_hd="off", audit=True),
                              FakeRegistry({"overlap": [(frame, index, time.time(), 0)
                                                        for index, frame in enumerate(
                                                            (still, moved, changed))]}))
        collector._tick(camera)
        collector._tick(camera)
        state = collector.state["overlap"]
        motion = state["event"]
        before = motion["frames"]
        state["audit_next"] = time.time() - 1
        collector._tick(camera)
        check("overlapping motion and audit independently retain the changed frame",
              motion["frames"] == before + 1 and state["audit"]["frames"] == 1)
        collector._close("overlap", time.time())
        collector._close_audit("overlap", time.time())
        assert collector.store is not None, "review-enabled collector must own a store"
        stored(collector).close()
        collector = None
        rings = []
        camera = {"id": "zero-floor", "collect": False, "min_motion": 0,
                  "alerts": {"motion": True}}
        collector = Collector(dict(config, cameras=[camera]), FakeRegistry(
            {"zero-floor": [(still, index, time.time(), 0) for index in range(3)]}),
            alerts=SimpleNamespace(enabled=True, settings=lambda camera: camera["alerts"],
                                   motion=lambda *args: rings.append(args)))
        for _ in range(3):
            collector._tick(camera)
        check("a zero floor never rings for static unrecorded images", rings == [])
    finally:
        try:
            for resource in (collector.store if collector else None, peer, store):
                if resource is not None:
                    resource.close()
        finally:
            restore()


def check_evidence_recovery(scratch: Path) -> None:
    """Recovery and quota accounting must survive interruptions and partial deletion."""
    print("\nEvidence recovery and write admission")
    from unittest.mock import patch

    import tapo.store as module
    root = scratch / "recovery-events"
    restore = patch_globals(EVENTS_DIR=root, EVENTS_DB=scratch / "recovery.db",
                            LOG_PATH=scratch / "recovery.log")
    stores = []
    try:
        config = {"store_max_gb": 1, "store_max_age_days": 0, "store_reserve_gb": 0}
        store = module.Store(config)
        stores.append(store)
        def event(name, labels=None):
            directory = root / name
            directory.mkdir()
            return {"id": name, "camera": "fixture", "name": name, "model": "", "state": "day",
                    "started": 100, "ended": None, "motion": 0, "box": None, "thumbnail": None,
                    "directory": str(directory), "frames": 0, "hd_frames": 0, "bytes": 0,
                    "merged": 0, "review": "reviewed" if labels else "unreviewed", "labels": labels}
        abandoned, judged = event("abandoned"), event("judged", '["dog"]')
        for row in (abandoned, judged):
            store.begin_event(row)
            store.write_frame(row["id"], "lo", 105, Path(row["directory"]) / "lo.jpg", b"x" * 10)
        store.close()
        stores.remove(store)
        store = module.Store(config)
        stores.append(store)
        abandoned_row = store.event("abandoned")
        assert abandoned_row is not None, "abandoned fixture event must remain indexed"
        reader_did_not_close = abandoned_row["ended"] is None
        store.recover_abandoned()
        store.max_bytes = 15
        store.enforce()
        judged_row = store.event("judged")
        assert judged_row is not None, "reviewed fixture event must survive retention"
        check("writer recovery closes abandoned evidence without a Review reader closing it",
              reader_did_not_close and store.event("abandoned") is None
              and judged_row["ended"] == 105
              and judged_row["labels"] == '["dog"]' and store.can_write(5))
        store.max_bytes = 100
        partial = event("partial")
        store.begin_event(partial)
        one, two = (Path(partial["directory"]) / name for name in ("lo-1.jpg", "lo-2.jpg"))
        for path in (one, two):
            store.write_frame("partial", "lo", 106, path, b"x" * 10)
        stale = {**partial, "frames": 2, "bytes": 20, "ended": 107}
        store.record_event(stale)
        unlink = Path.unlink
        def locked(path, *args, **kwargs):
            if path == two:
                raise PermissionError("fixture lock")
            return unlink(path, *args, **kwargs)
        store.max_bytes = 11
        with patch.object(Path, "unlink", locked):
            store.enforce()
        reopened = dict(stale)
        store.begin_event(reopened, reopen=True)
        store.record_event(stale)
        survivor = store.event("partial")
        assert survivor is not None, "partially pruned fixture event must remain indexed"
        check("partial pruning and stale reopen metadata preserve surviving counters",
              not one.exists() and two.exists() and reopened["frames"] == 1
              and reopened["bytes"] == 10 and survivor["frames"] == 1 and survivor["bytes"] == 10)
        store.max_bytes = 100
        active = event("active")
        store.begin_event(active)
        store.reserve_bytes = 100
        denied = Path(active["directory"]) / "hi-denied.jpg"
        with patch.object(store, "free_bytes", return_value=104):
            reserved = store.write_frame("active", "hi", 108, denied, b"x" * 5)
        active_row = store.event("active")
        assert active_row is not None, "denied write must not remove its active event"
        check("a JPEG cannot consume the configured free-disk reserve",
              reserved is None and not denied.exists() and active_row["hd_frames"] == 0)
        store.reserve_bytes = 0
        peer = module.Store(config)
        stores.append(peer)
        competing = event("competing")
        peer.begin_event(competing)
        peer.write_frame("competing", "lo", 108, Path(competing["directory"]) / "lo.jpg", b"x" * 10)
        store.max_bytes = store.totals()["bytes"] + 4
        rejected = store.write_frame("active", "lo", 109, denied.with_name("lo-denied.jpg"), b"x" * 5)
        check("JPEG admission includes bytes written by another store connection",
              rejected is None and not denied.with_name("lo-denied.jpg").exists())
    finally:
        try:
            for store in stores:
                store.close()
        finally:
            restore()
    from tapo.recordings_store import RecordingStore
    video = RecordingStore({"recording_max_gb": 1, "recording_reserve_gb": 0},
                           directory=scratch / "marker-media", database=scratch / "marker.db")
    try:
        clip = video.begin("fixture", "Fixture", 100, "h264", 16, 16)
        with video.open_writer(clip["id"]) as writer:
            writer.write(b"x" * 10)
        video.finish(clip["id"], 105, 5)
        marker = video._marker_path(clip["id"])
        unlink = Path.unlink
        def locked_marker(path, *args, **kwargs):
            if path == marker:
                raise PermissionError("fixture marker lock")
            return unlink(path, *args, **kwargs)
        video.max_bytes = 1
        with patch.object(Path, "unlink", locked_marker):
            video.enforce()
            hidden = (video.get(clip["id"]) is None and video.clips("fixture", 0, 200) == []
                      and video.days("fixture") == [] and video.status()["used_bytes"] == 0)
            video.max_bytes = 100
            video.enforce()
        video.enforce()
        check("marker cleanup failures never advertise deleted footage and retry below budget",
              hidden and not marker.exists()
              and video.db.execute("SELECT 1 FROM recordings WHERE id=?", (clip["id"],)).fetchone() is None)
    finally:
        video.close()


def check_evaluation(scratch: Path) -> None:
    """The evaluation's maths and its bookkeeping, on a store built by hand.

    These are the numbers that decide a threshold, so the arithmetic is pinned: a
    per-class confusion from known labels, intervals that admit a small sample is
    not certainty, the alert economy counting a ring against the labels rather than
    against hope, and no rate at all for a class with no examples.
    """
    print("\nEvaluation")
    import cv2
    import numpy as np

    import tapo.evaluate as ev
    restore = patch_globals(EVENTS_DB=scratch / "eval.db", EVENTS_DIR=scratch / "eval-events",
                            LOG_PATH=scratch / "eval.log", CONFIG_PATH=scratch / "eval.json")
    store = None
    try:
        store = Store({"store_max_gb": 20, "store_max_age_days": 14, "store_reserve_gb": 0})
        # After the moment alerting started being recorded, or the economy would
        # rightly ignore all of this as evidence from before anything could ring.
        base = (store.alerts_since() or time.time()) + 1

        def event(event_id, said, scores, minutes, mib=1.0):
            events = {word: 0.0 for word in ("person", "dog", "cat")}
            events.update(scores)
            began = base + minutes * 60
            store.record_event({"id": event_id, "camera": "camA", "name": "Fixture", "model": "",
                                "state": "ir", "started": began, "ended": began + 10,
                                "motion": 0.2, "box": None, "thumbnail": None,
                                "directory": str(scratch), "frames": 3, "hd_frames": 1,
                                "bytes": int(mib * 1e6), "merged": 0, "review": "reviewed",
                                "labels": json.dumps(said), "kind": "motion"})
            for name, score in events.items():
                if score:
                    store.add_predictions("camA", began + 5, (360, 640),
                                          [{"class": name, "score": score, "box": [0.1, 0.1, 0.2, 0.2]}])

        event("e-per-1", ["person"], {"person": 0.95}, 60)
        event("e-per-2", ["person"], {"person": 0.88}, 120)
        event("e-per-3", ["person"], {"person": 0.70}, 180)
        event("e-none-1", ["none"], {"person": 0.30}, 240)
        event("e-none-2", ["none"], {"person": 0.90}, 300)          # a false alarm at 0.85
        event("e-dog-1", ["dog"], {"dog": 0.80}, 360)
        event("e-unsure", ["uncertain"], {"person": 0.99}, 420)

        rows = ev.verdicts(store)
        check("every judged event becomes a row", len(rows) == 7, str(len(rows)))
        usable = ev.comparable(rows)
        check("uncertain judgements are excluded, not guessed", len(usable) == 6, str(len(usable)))

        counts = ev.confusion(rows, "person", 0.85)
        check("the confusion at 85% counts what it should",
              counts == {"tp": 2, "fp": 1, "fn": 1, "tn": 2, "skipped": 1}, str(counts))
        stats = ev.rates(counts)
        check("precision and recall follow the counts",
              abs(stats["precision"] - 2 / 3) < 1e-9 and abs(stats["recall"] - 2 / 3) < 1e-9, str(stats))
        check("and each carries the interval its sample earns",
              stats["precision_interval"][0] < 2 / 3 < stats["precision_interval"][1]
              and stats["precision_interval"][1] < 1.0, str(stats["precision_interval"]))

        low, high = ev.wilson(10, 10)
        check("ten out of ten is not certainty", low > 0.6 and high == 1.0, f"{low:.2f}-{high:.2f}")
        check("and no samples earns no confidence", ev.wilson(0, 0) == (0.0, 1.0))

        dog = ev.rates(ev.confusion(rows, "dog", 0.85))
        check("a class that exists but was never caught shows its misses",
              dog["recall"] == 0.0 and dog["positives"] == 1, str(dog))
        cat = ev.rates(ev.confusion(rows, "cat", 0.85))
        check("a class with no examples is unvalidated, not perfect",
              cat["precision"] is None and cat["recall"] is None and cat["positives"] == 0, str(cat))

        # The alert economy: one ring on an event judged empty, one on a real
        # encounter, two rings seconds apart on one camera, and encounters - a
        # person's and a dog's - that never rang at all.
        with store.db:
            store.db.execute("INSERT INTO observations(camera,start,end,model) VALUES(?,?,?,?)",
                             ("camA", base, base + 8 * 3600, "fixture"))
        store.record_alert("camA", "person", 0.9, base + 300 * 60 + 5)     # the e-none-2 event
        store.record_alert("camA", "person", 0.93, base + 60 * 60 + 5)     # a real person
        store.record_alert("camA", "person", 0.94, base + 60 * 60 + 12)    # 7 s later: a duplicate
        economy = ev.alert_economy(store, rows)
        check("a ring on an event judged empty is counted false", economy["false"] == 1, str(economy))
        check("a ring on a real encounter is counted right", economy["correct"] == 2, str(economy))
        check("two rings seconds apart are counted as a duplicate", economy["duplicates"] == 1,
              str(economy))
        check("and a duplicate is not a false alarm - the two are counted apart",
              economy["false"] == 1 and economy["correct"] == 2, str(economy))
        check("every judged encounter nobody rang for is counted missed, per class",
              economy["missed"] == 3, str(economy))
        hours = sum(economy["hours"].values())
        check("the denominator uses eight elapsed observed camera-hours",
              hours == 8 and economy["false_per_24h"] == 3,
              f"{hours} hour(s), {economy['false_per_24h']} per 24")
        # Predictions from before alerting started cannot have been alerted on, so
        # counting their hours would divide real rings by time when nothing could
        # ring - the more history, the better it looks.
        store.add_predictions("camA", base - 3 * 3600, (360, 640),
                              [{"class": "person", "score": 0.7, "box": [0.1, 0.1, 0.1, 0.1]}])
        still = ev.alert_economy(store, rows)
        check("and hours from before alerting existed are not counted as watched",
              sum(still["hours"].values()) == hours, str(still["hours"]))
        # A per-camera run reports one camera: the rings and the watched hours both
        # have to come from it, or the false-alert rate is diluted by cameras
        # nobody asked about.
        store.record_alert("camB", "person", 0.95, base + 120 * 60 + 5)
        store.add_predictions("camB", base + 120 * 60, (360, 640),
                              [{"class": "person", "score": 0.95, "box": [0.1, 0.1, 0.1, 0.1]}])
        one_camera = ev.alert_economy(store, rows)
        check("another camera's rings are not counted in a per-camera report",
              one_camera["rings"] == economy["rings"], f"{one_camera['rings']} vs {economy['rings']}")
        check("and neither are its watched hours",
              "camB" not in one_camera["hours"], str(one_camera["hours"]))
        both = ev.alert_economy(store, rows + [dict(rows[0], camera="camB")])
        check("a report over both cameras counts both", both["rings"] == one_camera["rings"] + 1,
              f"{both['rings']} vs {one_camera['rings']}")

        # After a model switch the stored rows are a mix, and the best score across all of
        # them is neither model's. Filtering by model is what makes the two separable.
        store.add_predictions("camA", base + 60 * 60 + 5, (360, 640),
                              [{"class": "person", "score": 0.93, "box": [0.1, 0.1, 0.1, 0.1]}],
                              model="yolox_m.onnx")          # inside e-per-1's own window
        mixed = next(row for row in ev.verdicts(store) if row["id"] == "e-per-1")
        only_m = next(row for row in ev.verdicts(store, stored_model="yolox_m.onnx")
                      if row["id"] == "e-per-1")
        only_nano = next(row for row in ev.verdicts(store, stored_model="yolox_nano.onnx")
                         if row["id"] == "e-per-1")
        check("the unfiltered read takes the best of the mix",
              mixed["scores"].get("person") == 0.95, str(mixed["scores"]))
        check("and filtering by model returns that model's row, not the best of both",
              only_m["scores"].get("person") == 0.93 and not only_nano["scores"],
              f"m {only_m['scores']} / nano {only_nano['scores']}")

        payload = ev.summarise(store, rows, [None])
        check("the JSON carries the same counts",
              payload["classes"]["person"]["0.8"]["tp"] == 2
              and payload["economy"]["false"] == 1, str(payload["classes"]["person"]["0.8"]))

        # Rescoring has to run a model and ignore what was stored: without that, a
        # comparison of two models scored the same numbers twice and called them
        # identical - which is exactly what it did the first time it was used.
        from tapo.evaluate import load_model
        frame = scratch / "eval-frame.jpg"
        frame.write_bytes(cv2.imencode(".jpg", np.full((360, 640, 3), 40, dtype=np.uint8))[1].tobytes())
        add_frame(store, "e-per-1", "lo", base + 60 * 60 + 5, frame, frame.stat().st_size)
        model = load_model("yolox_nano.onnx")
        if model.loaded:
            fresh = ev.verdicts(store, model=model, rescore=True, cap=1)
            scored = next(row for row in fresh if row["id"] == "e-per-1")
            check("rescoring runs the model instead of trusting the stored score",
                  scored["scores"].get("person", 0.0) < 0.5 and model.status()["inferences"] > 0,
                  f"stored said 0.95, the model said {scored['scores'].get('person', 0.0):.2f} "
                  f"after {model.status()['inferences']} run(s)")
        else:
            print(f"note: no model at {model.path}, skipping the rescore check")

        # The evaluator is the second place that runs a model, and it read the input
        # size from a constant rather than from the model. That is exactly how a 640
        # export scored zero detections across every judged event while the live
        # runner, which had already been fixed, saw things normally. A stub with an
        # unusual size is the only way to catch a caller that went back to assuming
        # 416, because the installed models at 416 agree with the constant by luck.
        class _BigInput:
            loaded = True
            error = ""
            input_size = (640, 640)
            shapes: list = []

            def run(self, tensor):
                _BigInput.shapes.append(tuple(tensor.shape))
                return raw_anchors((640, 640), [(10 * 80 + 10, (40.0, 20.0), 0.9)])

        wide, wide_available = ev.score_frames(store, store.event("e-per-1") or {}, _BigInput(), cap=1)
        check("the evaluator hands the model the size the model asks for",
              _BigInput.shapes == [(1, 3, 640, 640)], str(_BigInput.shapes))
        check("and reads what a bigger model found", wide_available and wide.get("person", 0.0) > 0.5,
              str(wide))

        # The failure that started this was not a crash but a zero: a model fed the
        # wrong size returns anchors for it, the caller decodes them, and the report
        # shows "0 of 61" with nothing to say the model was never asked properly.
        # Counted refusals are how that becomes visible in the report itself.
        refused = ev.load_model("yolox_nano.onnx")
        if refused.loaded:
            refused.run(np.zeros((1, 3, 640, 640), dtype=np.float32))        # the wrong size
            check("and the JSON carries the count and the size it wanted",
                  ev.summarise(store, rows, [refused])["models"][0]["errors"] == 1
                  and ev.summarise(store, rows, [refused])["models"][0]["input_size"] == [416, 416],
                  str(ev.summarise(store, rows, [refused])["models"][0]))
    finally:
        try:
            if store is not None:
                store.close()
        finally:
            restore()
