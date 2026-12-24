"""The event index and its budget: SQLite rows and files changed together."""

import json
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path

from tapo.config import EVENTS_DB, EVENTS_DIR
from tapo.console import log

EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          TEXT PRIMARY KEY,   -- camera + local start time + suffix: stable and readable
    camera      TEXT NOT NULL,      -- stable camera id, never the display name
    name        TEXT,               -- what the tile said at the time, for history only
    model       TEXT,
    state       TEXT,               -- lighting when it started: day | ir | lights
    started     REAL NOT NULL,      -- unix seconds
    ended       REAL,
    motion      REAL DEFAULT 0,     -- peak changed-pixel fraction
    box         TEXT,               -- JSON [x, y, w, h] of that peak, in motion-frame units
    thumbnail   BLOB,               -- JPEG of the peak small frame: review contact sheet
    directory   TEXT NOT NULL,
    frames      INTEGER DEFAULT 0,  -- substream frames kept
    hd_frames   INTEGER DEFAULT 0,
    bytes       INTEGER DEFAULT 0,
    merged      INTEGER DEFAULT 0,  -- times this event absorbed an identical repeat
    review      TEXT DEFAULT 'unreviewed',
    labels      TEXT,               -- JSON from the review screen; never overwritten by us
    kind        TEXT DEFAULT 'motion'   -- why the row exists: motion | audit. For an audit,
                                        -- `motion` is what was observed, not what selected it.
);
CREATE TABLE IF NOT EXISTS frames (
    id       INTEGER PRIMARY KEY,
    event    TEXT NOT NULL,
    lane     TEXT NOT NULL,         -- lo | hi
    at       REAL NOT NULL,
    path     TEXT NOT NULL,
    bytes    INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS frames_event ON frames (event);
CREATE INDEX IF NOT EXISTS events_started ON events (started);
CREATE INDEX IF NOT EXISTS events_camera_window ON events (camera, started, ended);

-- Review: what a person said about an event, kept apart from anything the
-- detector predicted. One row per change, so an undo is a new fact rather than
-- an erased one, and the history of a judgement survives.
CREATE TABLE IF NOT EXISTS label_revisions (
    id      INTEGER PRIMARY KEY,
    event   TEXT NOT NULL,
    at      REAL NOT NULL,
    source  TEXT NOT NULL,          -- human | undo | bulk
    labels  TEXT,                   -- JSON list, or NULL for "no judgement"
    review  TEXT,                   -- unreviewed | reviewed
    undone  INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS revisions_event ON label_revisions (event, id);
CREATE TABLE IF NOT EXISTS event_baselines (
    event   TEXT PRIMARY KEY,
    labels  TEXT,
    review  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

-- What the detector saw, whether or not it was interesting, and whether or not
-- anyone agrees. Separate from `events` on purpose: the collector writes events,
-- the detector writes predictions, and the review screen joins them by time and
-- camera. Nothing here can overwrite a person's judgement.
CREATE TABLE IF NOT EXISTS predictions (
    id      INTEGER PRIMARY KEY,
    camera  TEXT NOT NULL,
    at      REAL NOT NULL,          -- unix seconds
    class   TEXT NOT NULL,          -- winning class from the full COCO map
    score   REAL NOT NULL,          -- raw, so a threshold can be refitted later
    x       REAL, y REAL, w REAL, h REAL,   -- box as fractions of the frame
    model   TEXT                    -- which model wrote it; empty when not recorded
);
CREATE INDEX IF NOT EXISTS predictions_lookup ON predictions (camera, at);

-- Successful inference spans, including empty frames. No pixels or boxes here.
CREATE TABLE IF NOT EXISTS observations (
    id      INTEGER PRIMARY KEY,
    camera  TEXT NOT NULL,
    start   REAL NOT NULL,
    end     REAL NOT NULL,
    model   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS observations_lookup ON observations (camera, model, end);

-- Every alert this PC actually raised. Kept so the alert economy can be measured
-- rather than remembered: how often it rang, how often it was wrong, and how many
-- times it rang twice for one encounter.
CREATE TABLE IF NOT EXISTS alerts (
    id      INTEGER PRIMARY KEY,
    camera  TEXT NOT NULL,
    at      REAL NOT NULL,
    kind    TEXT NOT NULL,          -- motion | person | pet
    score   REAL DEFAULT 0          -- 0 for motion, which has no confidence
);
CREATE INDEX IF NOT EXISTS alerts_lookup ON alerts (camera, at);
"""

SCHEMA_VERSION = 7               # immutable judgment baselines and inference coverage
LABEL_WORDS = ("person", "dog", "cat", "none", "uncertain")

class Store:
    """The event index and its budget.

    Files are the evidence and the database is what a review screen pages through,
    so they are always changed together: a row without files, or files without a
    row, is what makes a store lie about what it still has.
    """

    def __init__(self, config: dict):
        self.max_bytes = max(0, int(float(config.get("store_max_gb", 20)) * 1e9))
        self.max_age = max(0.0, float(config.get("store_max_age_days", 14)) * 86400)
        self.reserve_bytes = max(0, int(float(config.get("store_reserve_gb", 5)) * 1e9))
        self.lock = threading.Lock()
        self.pruned = 0
        self.over_budget = 0
        self.blocked = ""
        EVENTS_DIR.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(EVENTS_DB), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock:
            self.db.executescript(EVENTS_SCHEMA)
            self.db.execute("PRAGMA journal_mode=WAL")     # readers while the collector writes
            # `kind` arrived with audit windows. A store written before it has no
            # such column, and every row in it was collected because something moved.
            columns = {row["name"] for row in self.db.execute("PRAGMA table_info(events)")}
            if "kind" not in columns:
                self.db.execute("ALTER TABLE events ADD COLUMN kind TEXT DEFAULT 'motion'")
                self.db.execute("UPDATE events SET kind = 'motion' WHERE kind IS NULL")
            # `model` arrived with the second detector: without it a row cannot say
            # which model wrote it, and comparing before and after a model change
            # would silently compare a mixture. Rows written before this stay empty,
            # which is the honest answer for them.
            prediction_columns = {row["name"] for row in self.db.execute("PRAGMA table_info(predictions)")}
            if "model" not in prediction_columns:
                self.db.execute("ALTER TABLE predictions ADD COLUMN model TEXT")
                log("store: predictions gained a model column; earlier rows have none")
            # Old revisions did not save the pre-judgment state. Where a field was
            # changed, its original collector value was unjudged; untouched fields
            # retain the imported row's state. New rows capture the exact baseline.
            self.db.execute(
                "INSERT OR IGNORE INTO event_baselines (event, labels, review)"
                " SELECT e.id, CASE WHEN EXISTS (SELECT 1 FROM label_revisions r"
                " WHERE r.event=e.id AND r.labels IS NOT NULL) THEN NULL ELSE e.labels END,"
                " CASE WHEN EXISTS (SELECT 1 FROM label_revisions r"
                " WHERE r.event=e.id AND r.review IS NOT NULL) THEN 'unreviewed'"
                " ELSE COALESCE(e.review, 'unreviewed') END FROM events e")
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
                            (str(SCHEMA_VERSION),))
            # When alerts started being written down. The economy can only be
            # measured from here: nothing before this moment could have rung, so
            # counting those events as "never rang" would invent a failure.
            if self.db.execute("SELECT 1 FROM meta WHERE key = 'alerts_since'").fetchone() is None:
                self.db.execute("INSERT INTO meta (key, value) VALUES ('alerts_since', ?)",
                                (str(time.time()),))
            self.db.commit()

    # -- writing ------------------------------------------------------------ #

    def _record_event(self, event: dict) -> None:
        """Caller holds the lock and transaction; judgments are never overwritten."""
        self.db.execute(
            "INSERT INTO events (id, camera, name, model, state, started, ended, motion, box,"
            " thumbnail, directory, frames, hd_frames, bytes, merged, review, labels, kind)"
            " VALUES (:id, :camera, :name, :model, :state, :started, :ended, :motion, :box,"
            " :thumbnail, :directory, :frames, :hd_frames, :bytes, :merged, :review, :labels,"
            " :kind)"
            " ON CONFLICT(id) DO UPDATE SET ended=:ended, motion=:motion, box=:box,"
            " thumbnail=:thumbnail, merged=:merged, state=:state",
            {**event, "ended": event.get("ended"), "kind": event.get("kind") or "motion"})
        self.db.execute(
            "INSERT OR IGNORE INTO event_baselines (event, labels, review) VALUES (?, ?, ?)",
            (event["id"], event["labels"], event.get("review") or "unreviewed"))

    def record_event(self, event: dict) -> None:
        """Insert or update evidence metadata, preserving its judgment baseline."""
        with self.lock, self.db:
            self._record_event(event)

    def begin_event(self, event: dict, reopen: bool = False) -> bool:
        """Activate evidence and return its authoritative counters in ``event``."""
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if reopen and self.db.execute(
                    "SELECT 1 FROM events WHERE id = ?", (event["id"],)).fetchone() is None:
                return False
            self._record_event({**event, "ended": None})
            row = self.db.execute(
                "SELECT frames,hd_frames,bytes FROM events WHERE id=?", (event["id"],)).fetchone()
            event.update(dict(row))
        return True

    def _evidence_path(self, directory: Path, path: Path) -> Path:
        """Neither an imported row nor a replaced folder grants deletion rights."""
        root = EVENTS_DIR.resolve()
        directory = Path(directory)
        path = Path(path)
        if (directory.is_symlink() or path.is_symlink() or directory.resolve() == root
                or not directory.resolve().is_relative_to(root)
                or path.parent.resolve() != directory.resolve()
                or path.suffix.lower() != ".jpg"):
            raise OSError("JPEG path is outside its owned event directory")
        return path

    def recover_abandoned(self) -> int:
        """Collector-startup only: reconcile files, then close interrupted events."""
        recovered = 0
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for event in self.db.execute("SELECT * FROM events").fetchall():
                directory = Path(event["directory"])
                indexed = set()
                unsafe = False
                for frame in self.db.execute(
                        "SELECT * FROM frames WHERE event=?", (event["id"],)).fetchall():
                    try:
                        path = self._evidence_path(directory, Path(frame["path"]))
                        indexed.add(path.resolve())
                        size = path.stat().st_size
                    except FileNotFoundError:
                        self.db.execute("DELETE FROM frames WHERE id=?", (frame["id"],))
                        continue
                    except OSError:
                        unsafe = True
                        continue                         # unreadable evidence retains its charge
                    self.db.execute("UPDATE frames SET bytes=? WHERE id=?", (size, frame["id"]))
                try:
                    for path in directory.glob("*.jpg"):
                        self._evidence_path(directory, path)
                        if path.resolve() in indexed:
                            continue
                        lane = "hi" if path.name.startswith("hi-") else "lo"
                        metadata = path.stat()
                        self.db.execute(
                            "INSERT INTO frames (event,lane,at,path,bytes) VALUES (?,?,?,?,?)",
                            (event["id"], lane, metadata.st_mtime, str(path), metadata.st_size))
                except OSError:
                    unsafe = True
                counts = self.db.execute(
                    "SELECT COALESCE(SUM(lane='lo'),0), COALESCE(SUM(lane='hi'),0),"
                    " COALESCE(SUM(bytes),0),MAX(at) FROM frames WHERE event=?",
                    (event["id"],)).fetchone()
                size = max(event["bytes"], counts[2]) if unsafe else counts[2]
                ended = event["ended"]
                if ended is None:
                    ended = max(event["started"], counts[3] or event["started"])
                    recovered += 1
                self.db.execute(
                    "UPDATE events SET frames=?,hd_frames=?,bytes=?,ended=? WHERE id=?",
                    (counts[0], counts[1], size, ended, event["id"]))
        return recovered

    def write_frame(self, event_id: str, lane: str, when: float, path: Path,
                    data: bytes) -> int | None:
        """Reserve/index before growth; a refused write creates no JPEG.

        Durable precharging makes an interrupted or failed write recoverable.
        Failed cleanup retains its full reservation until startup reconciliation.
        """
        with self.lock:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                event = self.db.execute(
                    "SELECT directory,ended FROM events WHERE id=?", (event_id,)).fetchone()
                if event is None or event["ended"] is not None:
                    self.blocked = "event is no longer active"
                    return None
                path = self._evidence_path(Path(event["directory"]), path)
                if path.exists():
                    raise FileExistsError(path)
                if not self._can_write_locked(len(data)):
                    return None
                cursor = self.db.execute(
                    "INSERT INTO frames (event,lane,at,path,bytes) VALUES (?,?,?,?,?)",
                    (event_id, lane, when, str(path), len(data)))
                frame_id = cursor.lastrowid
                self.db.execute(
                    "UPDATE events SET frames=frames+?,hd_frames=hd_frames+?,bytes=bytes+? WHERE id=?",
                    (int(lane == "lo"), int(lane == "hi"), len(data), event_id))
            created = False
            try:
                with path.open("xb") as file:
                    created = True
                    if file.write(data) != len(data):
                        raise OSError("incomplete JPEG write")
                    file.flush()
                    os.fsync(file.fileno())
                return len(data)
            except (OSError, ValueError):
                cleaned = not created
                if created:
                    try:
                        self._evidence_path(Path(event["directory"]), path).unlink(missing_ok=True)
                        cleaned = True
                    except OSError:
                        pass
                if cleaned:
                    with self.db:
                        self.db.execute("BEGIN IMMEDIATE")
                        self.db.execute("DELETE FROM frames WHERE id=?", (frame_id,))
                        self.db.execute(
                            "UPDATE events SET frames=MAX(0,frames-?),hd_frames=MAX(0,hd_frames-?),"
                            " bytes=MAX(0,bytes-?) WHERE id=?",
                            (int(lane == "lo"), int(lane == "hi"), len(data), event_id))
                self.blocked = "JPEG write failed; collection stopped until the next event"
                raise

    # -- reading ------------------------------------------------------------ #

    def totals(self) -> dict:
        with self.lock:
            row = self.db.execute("SELECT COUNT(*) AS events, COALESCE(SUM(bytes), 0) AS bytes,"
                                  " COALESCE(MIN(started), 0) AS oldest FROM events").fetchone()
            frames = self.db.execute("SELECT COUNT(*) AS frames FROM frames").fetchone()
        return {"events": row["events"], "frames": frames["frames"], "bytes": row["bytes"],
                "oldest": row["oldest"]}

    def recent(self, limit: int = 20) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT id, camera, name, state, started, ended, frames,"
                                   " hd_frames, bytes, merged, review, labels, directory"
                                   " FROM events ORDER BY started DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    # -- review: what a person says about an event -------------------------- #

    def list_events(self, camera: str = "", state: str = "", labels: str = "", reviewed: str = "",
                    kind: str = "", order: str = "newest", limit: int = 48, offset: int = 0) -> list[dict]:
        """Events for the contact sheet, newest first unless asked otherwise.

        `labels` filters on a word being present in the judgement, `reviewed` on
        whether anyone has judged it at all, `kind` on why the row exists -
        something moved, or a clock said to look. Nothing here decides anything:
        an unopened event stays unjudged rather than becoming a silent negative.
        """
        where, params = [], []
        if camera:
            where.append("camera = ?")
            params.append(camera)
        if state:
            where.append("state = ?")
            params.append(state)
        if kind:
            where.append("kind = ?")
            params.append(kind)
        if reviewed == "yes":
            where.append("review = 'reviewed'")
        elif reviewed == "no":
            where.append("review <> 'reviewed'")
        if labels:
            where.append("labels LIKE ?")
            params.append(f'%"{labels}"%')
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        ordering = {"oldest": "started ASC", "newest": "started DESC",
                    "smallest": "frames ASC", "biggest": "frames DESC"}.get(order, "started DESC")
        with self.lock:
            rows = self.db.execute(
                "SELECT id, camera, name, state, started, ended, motion, box, frames, hd_frames,"
                " bytes, merged, review, labels, kind,"
                " (thumbnail IS NOT NULL) AS has_thumbnail, directory"
                f" FROM events{clause} ORDER BY {ordering} LIMIT ? OFFSET ?",
                (*params, max(1, min(int(limit), 200)), max(0, int(offset)))
            ).fetchall()
        return [dict(row) for row in rows]

    def count_events(self, camera: str = "", state: str = "", labels: str = "",
                     reviewed: str = "", kind: str = "") -> int:
        where, params = [], []
        if camera:
            where.append("camera = ?")
            params.append(camera)
        if state:
            where.append("state = ?")
            params.append(state)
        if kind:
            where.append("kind = ?")
            params.append(kind)
        if reviewed == "yes":
            where.append("review = 'reviewed'")
        elif reviewed == "no":
            where.append("review <> 'reviewed'")
        if labels:
            where.append("labels LIKE ?")
            params.append(f'%"{labels}"%')
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self.lock:
            return int(self.db.execute(f"SELECT COUNT(*) FROM events{clause}", params).fetchone()[0])

    def review_summary(self) -> dict:
        """Counts for the header and for the link on the live page.

        Audits are counted apart from motion events on purpose: the two answer
        different questions, and mixing them would let a queue that is mostly
        clock-sampled look like a scene full of activity.
        """
        with self.lock:
            row = self.db.execute(
                "SELECT COUNT(*) AS total,"
                " COALESCE(SUM(review = 'reviewed'), 0) AS reviewed,"
                " COALESCE(SUM(labels IS NOT NULL), 0) AS judged,"
                " COALESCE(SUM(labels LIKE '%\"none\"%'), 0) AS judged_empty,"
                " COALESCE(SUM(kind = 'audit'), 0) AS audits,"
                " COALESCE(SUM(kind = 'audit' AND review = 'reviewed'), 0) AS audits_reviewed,"
                " COALESCE(SUM(kind = 'audit' AND labels LIKE '%\"person\"%'), 0) AS audits_person"
                " FROM events").fetchone()
            cameras = [r["camera"] for r in self.db.execute(
                "SELECT DISTINCT camera FROM events ORDER BY camera")]
            states = [r["state"] for r in self.db.execute(
                "SELECT DISTINCT state FROM events WHERE state IS NOT NULL AND state <> '' ORDER BY state")]
        return {"total": row["total"], "reviewed": row["reviewed"], "judged": row["judged"],
                "nothing": row["judged_empty"], "unreviewed": row["total"] - row["reviewed"],
                "cameras": cameras, "states": states,
                "audit": {"total": row["audits"], "reviewed": row["audits_reviewed"],
                          "person": row["audits_person"]}}

    def event(self, event_id: str) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT id, camera, name, model, state, started, ended, motion, box, frames,"
                " hd_frames, bytes, merged, review, labels, directory, kind,"
                " (thumbnail IS NOT NULL) AS has_thumbnail FROM events WHERE id = ?",
                (event_id,)).fetchone()
            if row is None:
                return None
            frames = [dict(r) for r in self.db.execute(
                "SELECT id, lane, at, path, bytes FROM frames WHERE event = ? ORDER BY at, id",
                (event_id,))]
            revisions = [dict(r) for r in self.db.execute(
                "SELECT at, source, labels, review, undone FROM label_revisions"
                " WHERE event = ? ORDER BY id DESC LIMIT 20", (event_id,))]
        return {**dict(row), "frames_list": frames, "revisions": revisions}

    def thumbnail(self, event_id: str) -> bytes | None:
        with self.lock:
            row = self.db.execute("SELECT thumbnail FROM events WHERE id = ?", (event_id,)).fetchone()
        return row["thumbnail"] if row and row["thumbnail"] else None

    def label(self, event_id: str, labels: list[str] | None, review: str | None,
              source: str = "human") -> dict | None:
        """Record a judgement. Returns the event's new state, or None if unknown.

        Revisions are append-only: undoing marks the newest one undone and
        recomputes the event from what is left, so nothing a person said is lost.
        """
        if labels is not None and (
                not isinstance(labels, list) or any(not isinstance(w, str) for w in labels)):
            raise ValueError("labels must be a list of words")
        words = list(dict.fromkeys(labels or []))
        unknown = [w for w in words if w not in LABEL_WORDS]
        if unknown:
            raise ValueError(f"unknown label(s): {', '.join(sorted(unknown))}")
        if review not in (None, "unreviewed", "reviewed"):
            raise ValueError("review must be 'reviewed' or 'unreviewed'")
        # None means the judgement said nothing about labels; [] means it cleared
        # them. Both used to be stored as NULL, so "mark reviewed" on a selection
        # erased the words a person had written and the row lost the protection
        # that keeps judged evidence from being pruned.
        payload = json.dumps(words) if labels is not None else None
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT 1 FROM events WHERE id = ?", (event_id,)).fetchone() is None:
                return None
            self.db.execute("INSERT INTO label_revisions (event, at, source, labels, review)"
                            " VALUES (?, ?, ?, ?, ?)", (event_id, time.time(), source, payload, review))
            return self._recompute(event_id)

    def label_many(self, event_ids: list[str], labels: list[str] | None, review: str | None = None,
                   source: str = "bulk") -> dict:
        """Bulk corrections: the same judgement applied to a selection."""
        done, missing = 0, []
        for event_id in event_ids:
            if self.label(event_id, labels, review, source) is None:
                missing.append(event_id)
            else:
                done += 1
        return {"updated": done, "missing": missing}

    def undo(self) -> dict | None:
        """Undo one surviving event's latest judgment in the same transaction."""
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT r.id, r.event FROM label_revisions r JOIN events e ON e.id=r.event"
                " WHERE r.undone=0 ORDER BY r.id DESC LIMIT 1").fetchone()
            if row is None:
                return None
            self.db.execute("UPDATE label_revisions SET undone=1 WHERE id=?", (row["id"],))
            return {"event": row["event"], "state": self._recompute(row["event"])}

    def _recompute(self, event_id: str) -> dict:
        """Caller owns the transaction; each field falls back to its initial state."""
        row = self.db.execute(
            "SELECT COALESCE((SELECT labels FROM label_revisions"
            " WHERE event=b.event AND undone=0 AND labels IS NOT NULL"
            " ORDER BY id DESC LIMIT 1), b.labels) AS labels,"
            " COALESCE((SELECT review FROM label_revisions"
            " WHERE event=b.event AND undone=0 AND review IS NOT NULL"
            " ORDER BY id DESC LIMIT 1), b.review) AS review"
            " FROM event_baselines b WHERE b.event=?", (event_id,)).fetchone()
        labels, review = (row["labels"], row["review"]) if row else (None, "unreviewed")
        self.db.execute("UPDATE events SET labels=?, review=? WHERE id=?",
                        (labels, review, event_id))
        return {"id": event_id, "labels": json.loads(labels) if labels else [], "review": review}

    # -- predictions: what the detector saw -------------------------------- #

    def add_predictions(self, camera: str, when: float, shape, boxes: list[dict],
                        model: str = "") -> int:
        """Store one frame's boxes. Empty frames store nothing and still count as seen.

        `model` is which model produced them. It is the one field that makes a
        comparison across a model change possible at all: a row without it can only
        be attributed by the time it was written.
        """
        if not boxes:
            return 0
        rows = [(camera, when, item["class"], item["score"],
                 item["box"][0], item["box"][1], item["box"][2], item["box"][3], model)
                for item in boxes if "box" in item]
        with self.lock:
            self.db.executemany("INSERT INTO predictions"
                                " (camera, at, class, score, x, y, w, h, model)"
                                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            self.db.commit()
        return len(rows)

    def predictions_between(self, camera: str, start: float, end: float, limit: int = 300,
                            model: str | None = None) -> list[dict]:
        """Every box the detector recorded for a camera in a window, best first.

        This is how an event gets its machine opinion: the detector does not know
        about events, so the review side joins them by camera and time.
        """
        with self.lock:
            rows = self.db.execute(
                "SELECT id, at, class, score, x, y, w, h FROM predictions"
                " WHERE camera = ? AND at BETWEEN ? AND ?"
                "   AND (? IS NULL OR model = ?) ORDER BY score DESC LIMIT ?",
                (camera, start, end, model, model,
                 max(1, min(int(limit), 1000)))).fetchall()
        return [dict(row) for row in rows]

    def event_predictions(self, event: dict, limit: int = 300,
                          model: str | None = None) -> list[dict]:
        """What the detector recorded while an event was open.

        Joined by camera and time rather than by id: the detector runs on its own
        schedule and knows nothing about events, which is what keeps it able to
        notice things collection did not.
        """
        start, end = self._event_window(event)
        return self.predictions_between(str(event.get("camera") or ""), start, end, limit, model)

    @staticmethod
    def _event_window(event: dict) -> tuple[float, float]:
        start = float(event.get("started") or 0)
        ended = event.get("ended")
        return start, float(ended) if ended is not None else time.time()

    def events_prediction_scores(self, events: list[dict],
                                 model: str | None = None) -> dict[str, dict[str, float]]:
        """Per-class maxima for a page, without truncating a mixed-class box list."""
        result = {event["id"]: {} for event in events}
        if not events:
            return result
        windows = [(event["id"], event["camera"], *self._event_window(event)) for event in events]
        params = [value for window in windows for value in window]
        values = ",".join("(?,?,?,?)" for _ in windows)
        with self.lock:
            rows = self.db.execute(
                f"WITH windows(id,camera,start,end) AS (VALUES {values})"
                " SELECT windows.id, p.class, MAX(p.score) AS score FROM windows"
                " JOIN predictions p ON p.camera=windows.camera AND p.at BETWEEN start AND end"
                " WHERE (? IS NULL OR p.model=?) GROUP BY windows.id,p.class",
                (*params, model, model)).fetchall()
        for row in rows:
            result[row["id"]][row["class"]] = float(row["score"])
        return result

    def event_prediction_scores(self, event: dict, model: str | None = None) -> dict[str, float]:
        return self.events_prediction_scores([event], model)[event["id"]]

    def record_observation(self, camera: str, when: float, model: str = "",
                           interval: float = 1.0) -> None:
        """Coalesce successful sampled inference, including empty frames, into spans."""
        gap = max(2.0, 3.0 * interval)
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            last = self.db.execute(
                "SELECT id,end FROM observations WHERE camera=? AND model=?"
                " ORDER BY end DESC LIMIT 1", (camera, model)).fetchone()
            if last and 0 <= when - last["end"] <= gap:
                self.db.execute("UPDATE observations SET end=? WHERE id=?", (when, last["id"]))
            else:
                self.db.execute("INSERT INTO observations (camera,start,end,model) VALUES (?,?,?,?)",
                                (camera, when, when, model))

    def event_has_observations(self, event: dict, model: str | None = None) -> bool:
        start, end = self._event_window(event)
        camera = str(event.get("camera") or "")
        with self.lock:
            row = self.db.execute(
                "SELECT EXISTS(SELECT 1 FROM observations WHERE camera=? AND end>=? AND start<=?"
                " AND (? IS NULL OR model=?)) OR EXISTS(SELECT 1 FROM predictions"
                " WHERE camera=? AND at BETWEEN ? AND ? AND (? IS NULL OR model=?))",
                (camera, start, end, model, model, camera, start, end, model, model)).fetchone()
        return bool(row[0])

    def observed_intervals(self, since: float = 0.0) -> list[dict]:
        """Actual bounded sample spans; callers union overlaps across model passes."""
        with self.lock:
            rows = self.db.execute(
                "SELECT camera, MAX(start,?) AS start, end FROM observations WHERE end>=?"
                " ORDER BY camera,start,end", (since, since)).fetchall()
        return [dict(row) for row in rows]

    def prediction_models(self) -> dict:
        """How many stored predictions each model wrote, newest first.

        Read by the evaluation's report: once the detector runs more than one model,
        a stored score means nothing unless the row says which one produced it.
        """
        with self.lock:
            rows = self.db.execute(
                "SELECT COALESCE(NULLIF(model, ''), '(not recorded)') AS model,"
                " COUNT(*) AS n, MIN(at) AS first, MAX(at) AS last FROM predictions"
                " GROUP BY model ORDER BY n DESC").fetchall()
        return {row["model"]: {"rows": row["n"], "first": row["first"], "last": row["last"]}
                for row in rows}

    def record_alert(self, camera: str, kind: str, score: float, when: float) -> None:
        """One alert, as it happened."""
        with self.lock:
            self.db.execute("INSERT INTO alerts (camera, at, kind, score) VALUES (?, ?, ?, ?)",
                            (camera, when, kind, round(float(score or 0.0), 3)))
            self.db.commit()

    def alerts_between(self, camera: str = "", start: float = 0.0, end: float = 0.0) -> list[dict]:
        where, params = [], []
        if camera:
            where.append("camera = ?")
            params.append(camera)
        if start:
            where.append("at >= ?")
            params.append(start)
        if end:
            where.append("at <= ?")
            params.append(end)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with self.lock:
            rows = self.db.execute(f"SELECT id, camera, at, kind, score FROM alerts{clause}"
                                   " ORDER BY at", params).fetchall()
        return [dict(row) for row in rows]

    def alerts_since(self) -> float:
        """Lower bound shared by retained alerts, judgments, and observed hours."""
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key='alerts_since'").fetchone()
        try:
            started = float(row["value"]) if row else 0.0
        except (TypeError, ValueError):
            started = 0.0
        return max(started, time.time() - self.max_age) if self.max_age else started

    def prune_predictions(self, before: float) -> int:
        """Keep operational scores for every retained judgment, even past its age limit."""
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            cursor = self.db.execute(
                "DELETE FROM predictions WHERE at<? AND NOT EXISTS("
                " SELECT 1 FROM events e WHERE e.camera=predictions.camera"
                " AND (e.labels IS NOT NULL OR e.review='reviewed')"
                " AND predictions.at BETWEEN e.started AND COALESCE(e.ended,?))",
                (before, time.time()))
            return cursor.rowcount or 0

    def close(self) -> None:
        """Release the database file (Windows keeps it locked while a handle is open)."""
        with self.lock:
            self.db.close()

    # -- budget ------------------------------------------------------------- #

    def free_bytes(self) -> int:
        try:
            return shutil.disk_usage(str(EVENTS_DIR)).free
        except OSError:
            return 0

    def _can_write_locked(self, growth: int = 0) -> bool:
        total = int(self.db.execute("SELECT COALESCE(SUM(bytes),0) FROM events").fetchone()[0])
        self.over_budget = max(0, total - self.max_bytes) if self.max_bytes else 0
        if self.free_bytes() - growth < self.reserve_bytes:
            self.blocked = f"free disk below the {self.reserve_bytes / 1e9:.1f} GB reserve"
            return False
        if self.max_bytes and (total + growth > self.max_bytes or (not growth and total >= self.max_bytes)):
            self.blocked = "store_max_gb exhausted; active or judged evidence cannot be pruned"
            return False
        self.blocked = ""
        return True

    def can_write(self, growth: int = 0) -> bool:
        """Check current shared accounting and disk reserve, never a cached flag."""
        with self.lock:
            return self._can_write_locked(growth)

    def enforce(self) -> int:
        """Prune only closed, unjudged evidence while excluding concurrent writers."""
        removed = 0
        cutoff = time.time() - self.max_age if self.max_age else 0.0
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            rows = self.db.execute(
                "SELECT id,started,ended,bytes,review,labels FROM events"
                " ORDER BY (labels IS NOT NULL) ASC, (review='unreviewed') DESC, started ASC"
            ).fetchall()
            total = sum(int(row["bytes"]) for row in rows)
            for row in rows:
                if row["ended"] is None or row["labels"] is not None or row["review"] == "reviewed":
                    continue
                if not ((self.max_bytes and total > self.max_bytes)
                        or (cutoff and row["started"] < cutoff)):
                    continue
                if self._delete(row["id"]):
                    removed += 1
                remaining = self.db.execute(
                    "SELECT bytes FROM events WHERE id=?", (row["id"],)).fetchone()
                total -= int(row["bytes"]) - (int(remaining["bytes"]) if remaining else 0)
            self.over_budget = max(0, total - self.max_bytes) if self.max_bytes else 0
            if cutoff:
                self.db.execute(
                    "DELETE FROM observations WHERE end<? AND NOT EXISTS("
                    " SELECT 1 FROM events e WHERE e.camera=observations.camera"
                    " AND (e.labels IS NOT NULL OR e.review='reviewed')"
                    " AND observations.end>=e.started AND observations.start<=COALESCE(e.ended,?))",
                    (cutoff, time.time()))
                self.db.execute(
                    "UPDATE observations SET start=? WHERE start<? AND end>=? AND NOT EXISTS("
                    " SELECT 1 FROM events e WHERE e.camera=observations.camera"
                    " AND (e.labels IS NOT NULL OR e.review='reviewed')"
                    " AND e.started<? AND COALESCE(e.ended,?)>=observations.start)",
                    (cutoff, cutoff, cutoff, cutoff, time.time()))
                self.db.execute("DELETE FROM alerts WHERE at<?", (cutoff,))
        self.pruned += removed
        if cutoff:
            dropped = self.prune_predictions(cutoff)
            if dropped:
                log(f"store: pruned {dropped} unprotected prediction row(s)")
        return removed

    def _delete(self, event_id: str) -> bool:
        """Caller owns the write transaction; failed files remain indexed for retry."""
        failed = False
        for row in self.db.execute(
                "SELECT id,path,lane,bytes FROM frames WHERE event=?", (event_id,)).fetchall():
            try:
                directory = self.db.execute(
                    "SELECT directory FROM events WHERE id=?", (event_id,)).fetchone()
                self._evidence_path(Path(directory["directory"]), Path(row["path"])).unlink(missing_ok=True)
            except OSError as exc:
                failed = True
                log(f"store: cannot remove {row['path']}: {exc}")
                continue
            self.db.execute("DELETE FROM frames WHERE id=?", (row["id"],))
            self.db.execute(
                "UPDATE events SET frames=MAX(0,frames-?), hd_frames=MAX(0,hd_frames-?),"
                " bytes=MAX(0,bytes-?) WHERE id=?",
                (int(row["lane"] == "lo"), int(row["lane"] == "hi"), row["bytes"], event_id))
        if failed:
            return False
        directory = self.db.execute("SELECT directory FROM events WHERE id=?", (event_id,)).fetchone()
        if directory is not None:
            try:
                folder = Path(directory["directory"])
                if (folder.is_symlink() or folder.resolve() == EVENTS_DIR.resolve()
                        or not folder.resolve().is_relative_to(EVENTS_DIR.resolve())):
                    raise OSError("event directory is outside owned storage")
                folder.rmdir()
            except FileNotFoundError:
                pass
            except OSError as exc:
                log(f"store: cannot remove event directory {directory['directory']}: {exc}")
                return False
        self.db.execute("DELETE FROM event_baselines WHERE event=?", (event_id,))
        self.db.execute("DELETE FROM label_revisions WHERE event=?", (event_id,))
        self.db.execute("DELETE FROM events WHERE id=?", (event_id,))
        log(f"store: pruned {event_id}")
        return True
