"""Video-only recording index, owned files and a single hard storage budget.

All file growth goes through open_writer(), including playback copies. SQLite
records ownership before file creation, backed by durable ownership metadata so
lost rows can be reconstructed. Restart reconciliation measures actual files and
recovers complete MP4 fragments. Unmarked UUID media remains charged but is never
deleted on filename evidence alone. Retention is oldest-completed-first, with
only live writers and temporary read leases protected (never review labels).
GB is decimal, and timestamps are UTC epoch seconds. Detection intervals are
separate from media: only indexed, annotated footage receives positive labels.
The ownership marker proves file ownership, never recovered detection coverage.
"""

import io
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import struct
import threading
import time
import uuid
from bisect import bisect_right
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from tapo import config as paths

_ID = re.compile(r"[0-9a-f]{32}\Z")
_MEDIA_FILE = re.compile(r"([0-9a-f]{32})(?:\.h264)?\.mp4\Z")
_FIELDS = "id,camera,name,start,end,duration,codec,width,height,bytes,annotated"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY, camera TEXT NOT NULL, name TEXT NOT NULL,
    start REAL NOT NULL, end REAL, duration REAL,
    codec TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'active', bytes INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    proxy_state TEXT NOT NULL DEFAULT 'none',
    proxy_bytes INTEGER NOT NULL DEFAULT 0, proxy_error TEXT NOT NULL DEFAULT '',
    annotated INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS recording_window ON recordings(camera,start,end);
CREATE INDEX IF NOT EXISTS recording_fifo ON recordings(start,id);
CREATE TABLE IF NOT EXISTS recording_orphans (
    filename TEXT PRIMARY KEY, bytes INTEGER NOT NULL, error TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS recording_events (
    camera TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('motion','person','pet')),
    start REAL NOT NULL, end REAL NOT NULL CHECK(end > start),
    PRIMARY KEY(camera,kind,start)
);
CREATE INDEX IF NOT EXISTS recording_event_window ON recording_events(camera,start,end);
"""


class QuotaExceeded(OSError):
    """No unprotected completed recording can make room for this write."""


def _gb(value, *, positive=False):
    number = float(value)
    if not math.isfinite(number) or number < 0 or (positive and number <= 0):
        raise ValueError("recording limit must be a finite positive number" if positive
                         else "recording reserve must be finite and nonnegative")
    scaled = number * 1_000_000_000
    if not math.isfinite(scaled):
        raise ValueError("recording limit is too large")
    result = int(scaled)
    if positive and result < 1:
        raise ValueError("recording limit must allow at least one byte")
    return result


class _MediaWriter(io.RawIOBase):
    """An unbuffered seekable file; overwrites charge only real file growth."""

    def __init__(self, store, clip_id, compatible, file):
        super().__init__()
        self.store = store
        self.clip_id = clip_id
        self.compatible = compatible
        self.file = file
        self._accounted = os.fstat(file.fileno()).st_size

    @property
    def name(self):
        return self.file.name

    def writable(self):
        return not self.closed

    def readable(self):
        return False

    def seekable(self):
        return not self.closed

    def tell(self):
        with self.store.lock:
            self._checkClosed()
            return self.file.tell()

    def seek(self, offset, whence=os.SEEK_SET):
        with self.store.lock:
            self._checkClosed()
            return self.file.seek(offset, whence)

    def write(self, data):
        with self.store.lock:
            self._checkClosed()
            size = os.fstat(self.file.fileno()).st_size
            length = memoryview(data).nbytes
            growth = max(0, self.file.tell() + length - size)
            self.store._authorize_locked(growth)
            try:
                return self.file.write(data)
            finally:
                self.store._account_writer_locked(self)

    def truncate(self, size=None):
        with self.store.lock:
            self._checkClosed()
            if size is None:
                size = self.file.tell()
            if size < 0:
                raise ValueError("negative media size")
            growth = max(0, size - os.fstat(self.file.fileno()).st_size)
            self.store._authorize_locked(growth)
            try:
                return self.file.truncate(size)
            finally:
                self.store._account_writer_locked(self)

    def flush(self):
        if not self.closed:
            with self.store.lock:
                self.file.flush()

    def close(self):
        with self.store.lock:
            if self.closed:
                return
            try:
                self.file.flush()
                os.fsync(self.file.fileno())
            finally:
                try:
                    self.store._account_writer_locked(self)
                finally:
                    # RawIOBase.close invokes flush, so close it before the file.
                    try:
                        super().close()
                    finally:
                        self.file.close()
                        self.store._writers.pop((self.clip_id, self.compatible), None)


class RecordingStore:
    """One shared connection and lock, owned by the server, not the recorder.

    Optional directory/database keyword arguments isolate storage for integration
    checks. Production uses config.RECORDINGS_DIR and config.RECORDINGS_DB.
    """

    def __init__(self, config, *, directory=None, database=None):
        self.config = config
        self.directory = Path(directory if directory is not None else paths.RECORDINGS_DIR)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.directory = self.directory.resolve()
        database = Path(database if database is not None else paths.RECORDINGS_DB)
        database.parent.mkdir(parents=True, exist_ok=True)
        self.max_bytes = _gb(config.get("recording_max_gb", 100), positive=True)
        self.reserve_bytes = _gb(config.get("recording_reserve_gb", 5))
        self.lock = threading.RLock()
        self._writers = {}
        self._pending_bytes = {}
        self._leases = {}
        self._closed = False
        self._last_event_cleanup = 0.0
        self.pruned = 0
        self.blocked = ""
        self.db = sqlite3.connect(str(database), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(_SCHEMA)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(recordings)")}
        if "annotated" not in columns:
            self.db.execute("ALTER TABLE recordings ADD COLUMN annotated INTEGER NOT NULL DEFAULT 0")
        self.db.commit()
        self._used_bytes = self.db.execute(
            "SELECT COALESCE(SUM(bytes+proxy_bytes),0) FROM recordings").fetchone()[0]
        self._orphan_bytes = self.db.execute(
            "SELECT COALESCE(SUM(bytes),0) FROM recording_orphans").fetchone()[0]
        self._discovery_fault = False
        with self.lock:
            self._recover_locked()
            self._enforce_locked()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("recording store is closed")

    def _row_locked(self, clip_id):
        if not isinstance(clip_id, str) or not _ID.fullmatch(clip_id):
            return None
        return self.db.execute("SELECT * FROM recordings WHERE id=?", (clip_id,)).fetchone()

    def _require_row_locked(self, clip_id):
        row = self._row_locked(clip_id)
        if row is None:
            raise RuntimeError("recording row disappeared while holding the store lock")
        return row

    def _path(self, clip_id, compatible=False):
        if not isinstance(clip_id, str) or not _ID.fullmatch(clip_id):
            raise ValueError("invalid recording id")
        return self._owned_path(clip_id + (".h264.mp4" if compatible else ".mp4"))

    def _marker_path(self, clip_id):
        if not isinstance(clip_id, str) or not _ID.fullmatch(clip_id):
            raise ValueError("invalid recording id")
        return self._owned_path(clip_id + ".recording.json")

    def _owned_path(self, filename):
        path = self.directory / filename
        # A database row is not permission to follow a replaced file or folder.
        if path.parent.resolve() != self.directory or path.is_symlink():
            raise OSError("recording file is outside its owned storage")
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return path
        if not stat.S_ISREG(mode):
            raise OSError("recording path is not a regular file")
        return path

    def _size_locked(self, clip_id, compatible=False):
        try:
            return self._path(clip_id, compatible).stat().st_size
        except FileNotFoundError:
            return 0

    def _update_locked(self, clip_id, **values):
        difference = 0
        if "bytes" in values or "proxy_bytes" in values:
            before = self.db.execute(
                "SELECT bytes,proxy_bytes FROM recordings WHERE id=?", (clip_id,)).fetchone()
            if before is not None:
                difference = sum(values.get(key, before[key]) - before[key]
                                 for key in ("bytes", "proxy_bytes"))
        assignments = ",".join(key + "=?" for key in values)
        try:
            self.db.execute("UPDATE recordings SET " + assignments + " WHERE id=?",
                            (*values.values(), clip_id))
            self.db.commit()
        except sqlite3.Error:
            self.db.rollback()
            raise
        self._used_bytes += difference
        for column in ("bytes", "proxy_bytes"):
            if column in values:
                self._pending_bytes.pop((clip_id, column), None)
                writer = self._writers.get((clip_id, column == "proxy_bytes"))
                if writer is not None:
                    writer._accounted = values[column]

    def _account_writer_locked(self, writer):
        size = os.fstat(writer.file.fileno()).st_size
        if size != writer._accounted:
            column = "proxy_bytes" if writer.compatible else "bytes"
            try:
                self._update_locked(writer.clip_id, **{column: size})
            except sqlite3.Error:
                # Actual growth remains charged even when the disk cannot accept
                # the index update. Block new growth until enforce/close retries
                # reconciliation, or restart measures the owned files.
                self._pending_bytes[(writer.clip_id, column)] = size - writer._accounted
                self.blocked = "recording index update failed; file bytes remain charged"
                raise
            writer._accounted = size

    def _usage_locked(self):
        return self._used_bytes + self._orphan_bytes + sum(self._pending_bytes.values())

    def _free_locked(self):
        try:
            return shutil.disk_usage(self.directory).free
        except OSError:
            self.blocked = "cannot determine free recording disk space"
            return None

    def _fits_locked(self, growth):
        free = self._free_locked()
        return (free is not None and self._usage_locked() + growth <= self.max_bytes
                and free - growth >= self.reserve_bytes)

    def _protected_locked(self, row):
        return (row["state"] == "active" or row["proxy_state"] == "active"
                or any(key[0] == row["id"] for key in self._writers)
                or any(key[0] == row["id"] and count for key, count in self._leases.items()))

    def _unlink_locked(self, clip_id, compatible=False):
        try:
            self._path(clip_id, compatible).unlink()
        except FileNotFoundError:
            pass

    def _delete_locked(self, row):
        clip_id = row["id"]
        # Persist a tombstone before unlinking: a marker failure must never keep
        # unavailable media advertised, and retries must survive restart.
        self._update_locked(clip_id, state="deleting")
        try:
            # Failed copies remain charged; keep the original until both can go.
            self._unlink_locked(clip_id, True)
            self._update_locked(clip_id, proxy_bytes=0, proxy_state="none", proxy_error="")
            self._unlink_locked(clip_id)
            self._update_locked(clip_id, bytes=0)
            try:
                self._marker_path(clip_id).unlink()
            except FileNotFoundError:
                pass
        except (OSError, ValueError):
            self._refresh_locked(clip_id)
            state = "deleting"
            try:
                if row["state"] == "closed" and self._path(clip_id).is_file():
                    state = "closed"              # eviction failed; the footage is still readable
            except (OSError, ValueError):
                pass
            self._update_locked(clip_id, state=state,
                                error="recording deletion pending; owned cleanup will retry")
            return False
        current = self._require_row_locked(clip_id)
        try:
            self.db.execute("DELETE FROM recordings WHERE id=?", (clip_id,))
            self.db.commit()
        except sqlite3.Error:
            self.db.rollback()
            raise
        self._used_bytes -= current["bytes"] + current["proxy_bytes"]
        self.pruned += 1
        self._cleanup_events_locked(camera=row["camera"])
        return True

    def _retry_deletions_locked(self):
        for row in self.db.execute("SELECT * FROM recordings WHERE state='deleting'").fetchall():
            if not self._protected_locked(row):
                self._delete_locked(row)

    def _refresh_locked(self, clip_id):
        row = self._row_locked(clip_id)
        if row is None:
            return
        values = {}
        for compatible, column in ((False, "bytes"), (True, "proxy_bytes")):
            try:
                values[column] = self._size_locked(clip_id, compatible)
            except OSError:
                # Unsafe/unreadable paths are not deleted or credited as free.
                values["error"] = "recording file cannot be safely accessed"
        self._update_locked(clip_id, **values)

    def _enforce_locked(self, growth=0):
        self.blocked = ""
        self._retry_deletions_locked()               # independent of quota pressure
        if not growth:
            self._cleanup_events_locked()
        if self._discovery_fault:
            self.blocked = "recording directory cannot be safely reconciled; file growth is blocked"
            return False
        if self._fits_locked(growth):
            return True
        rows = self.db.execute("SELECT * FROM recordings ORDER BY start,id").fetchall()
        if growth and self._orphan_bytes + sum(row["bytes"] + row["proxy_bytes"] for row in rows
                                              if self._protected_locked(row)) + growth > self.max_bytes:
            self.blocked = "active/leased or unowned orphan recording bytes leave no room for this write"
            return False
        for row in rows:
            if self._protected_locked(row):
                continue
            self._delete_locked(row)
            if self._fits_locked(growth):
                self.blocked = ""
                return True
        if not self.blocked:
            self.blocked = "recording budget or disk reserve exhausted; active/leased files cannot be pruned"
        return False

    def _authorize_locked(self, growth):
        self._check_open()
        if growth and self._discovery_fault:
            raise OSError("recording directory must be reconciled before further file growth")
        if growth and self._pending_bytes:
            raise OSError("recording index must be reconciled before further file growth")
        if growth > self.max_bytes:
            self.blocked = "media write exceeds the entire recording budget"
            raise QuotaExceeded(self.blocked)
        if growth and not self._enforce_locked(growth):
            raise QuotaExceeded(self.blocked)

    def begin(self, camera, name, start, codec, width, height, *, annotated=False):
        start = float(start)
        if not math.isfinite(start):
            raise ValueError("recording start must be finite")
        datetime.fromtimestamp(start)
        clip_id = uuid.uuid4().hex
        with self.lock:
            self._check_open()
            if not self._enforce_locked():
                raise QuotaExceeded(self.blocked)
            metadata = {"owner": "tapo-recordings-v1", "id": clip_id, "camera": str(camera),
                        "name": str(name), "start": start, "codec": str(codec),
                        "width": int(width), "height": int(height)}
            if metadata["width"] < 0 or metadata["height"] < 0:
                raise ValueError("recording dimensions must be nonnegative")
            encoded = json.dumps(metadata, ensure_ascii=True, allow_nan=False)
            if len(encoded) > 65536:
                raise ValueError("recording ownership metadata is too large")
            # Durable ownership exists before either database insertion or media
            # creation, so index loss cannot turn our files into unowned bytes.
            with self._marker_path(clip_id).open("x", encoding="utf-8") as marker:
                marker.write(encoded)
                marker.flush()
                os.fsync(marker.fileno())
            try:
                self.db.execute(
                    "INSERT INTO recordings (id,camera,name,start,codec,width,height,annotated)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (clip_id, str(camera), str(name), start, str(codec), int(width), int(height),
                     int(bool(annotated))))
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                try:
                    self._marker_path(clip_id).unlink()
                except OSError:
                    pass
                raise
            return {"id": clip_id, "path": str(self._path(clip_id))}

    def open_writer(self, clip_id, *, compatible=False):
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            key = (clip_id, bool(compatible))
            state = "proxy_state" if compatible else "state"
            if row is None or row[state] != "active":
                raise FileNotFoundError("recording is not open for writing")
            if key in self._writers:
                raise RuntimeError("recording already has a writer")
            try:
                file = self._path(clip_id, compatible).open("xb", buffering=0)
            except OSError:
                self._refresh_locked(clip_id)
                raise
            writer = _MediaWriter(self, clip_id, bool(compatible), file)
            self._writers[key] = writer
            return writer

    def finish(self, clip_id, end, duration, *, start=None):
        """Close a clip; `start` corrects the time it was opened with."""
        end, duration = float(end), float(duration)
        if start is not None and not math.isfinite(float(start)):
            raise ValueError("recording start must be finite")
        if not math.isfinite(end) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("recording end/duration must be finite and duration positive")
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None:
                raise FileNotFoundError("no such recording")
            start = row["start"] if start is None else float(start)
            if end <= start:
                raise ValueError("recording end must follow its start")
            if (clip_id, False) in self._writers:
                raise RuntimeError("close the recording writer before finishing")
            size = self._size_locked(clip_id)
            if not size:
                raise OSError("recording has no media")
            self._update_locked(clip_id, state="closed", start=start, end=end, duration=duration,
                                bytes=size, error="")
            self._enforce_locked()

    def abort(self, clip_id):
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None:
                return
            for key, writer in list(self._writers.items()):
                if key[0] == clip_id:
                    try:
                        writer.close()
                    except OSError:
                        pass
            self._refresh_locked(clip_id)
            self._update_locked(clip_id, state="error", proxy_state="error",
                                error="recording interrupted")
            row = self._require_row_locked(clip_id)
            if not self._protected_locked(row):
                self._delete_locked(row)

    def begin_proxy(self, clip_id):
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None or row["state"] != "closed":
                raise FileNotFoundError("no completed recording")
            if row["proxy_state"] in ("active", "closed"):
                return False
            # Retry cannot silently overwrite a failed copy that still costs bytes.
            try:
                self._unlink_locked(clip_id, True)
            except OSError as exc:
                self._refresh_locked(clip_id)
                self._update_locked(clip_id, proxy_state="error",
                                    proxy_error="playback copy deletion failed; bytes remain charged")
                raise OSError("cannot replace failed playback copy") from exc
            self._update_locked(clip_id, proxy_state="active", proxy_bytes=0, proxy_error="")
            return True

    def finish_proxy(self, clip_id):
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None:
                raise FileNotFoundError("recording was removed")
            if (clip_id, True) in self._writers:
                raise RuntimeError("close the playback writer before finishing")
            size = self._size_locked(clip_id, True)
            if not size:
                raise OSError("playback copy has no media")
            self._update_locked(clip_id, proxy_state="closed", proxy_bytes=size, proxy_error="")

    def abort_proxy(self, clip_id, error="playback conversion interrupted"):
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None:
                return
            writer = self._writers.get((clip_id, True))
            if writer is not None:
                try:
                    writer.close()
                except OSError:
                    pass
            self._update_locked(clip_id, proxy_state="error", proxy_error=error)
            # A read of a completed proxy is never unlinked by a failing worker.
            if self._leases.get((clip_id, True), 0):
                self._refresh_locked(clip_id)
                return
            try:
                self._unlink_locked(clip_id, True)
            except OSError:
                self._refresh_locked(clip_id)
                self._update_locked(clip_id, proxy_error=error + "; failed copy remains charged")
            else:
                self._update_locked(clip_id, proxy_bytes=0)

    def proxy(self, clip_id):
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None:
                return None
            return {"state": row["proxy_state"], "bytes": row["proxy_bytes"],
                    "error": row["proxy_error"]}

    def get(self, clip_id):
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None or row["state"] != "closed":
                return None
            result = self._clip_metadata(row)
            return result

    def clips(self, camera, start, end):
        with self.lock:
            self._check_open()
            return [self._clip_metadata(row) for row in self.db.execute(
                "SELECT " + _FIELDS + " FROM recordings WHERE state='closed'"
                " AND camera=? AND start<? AND end>? ORDER BY start,id",
                (camera, float(end), float(start)))]

    @staticmethod
    def _clip_metadata(row):
        result = {key: row[key] for key in _FIELDS.split(",")}
        result["annotated"] = bool(result["annotated"])
        return result

    def _event_grace(self):
        # Cover configured pre-roll, the keyframe allowance and delayed results.
        # This is a time bound, not a post-roll label or detection assertion.
        values = []
        for key, default in (("recording_pre_seconds", 5), ("recording_gop_limit_seconds", 10)):
            try:
                value = float(self.config.get(key, default))
            except (ValueError, TypeError):
                value = default
            values.append(max(0.0, value) if math.isfinite(value) else default)
        return max(30.0, sum(values) + 15.0)

    def _event_windows_locked(self, camera, now, start=None, end=None):
        grace = self._event_grace()
        upper = now + grace
        query = ("SELECT start,end,state FROM recordings WHERE camera=? AND annotated=1"
                 " AND state IN ('closed','active')")
        args = [camera]
        if start is not None:
            query += " AND start<? AND (end>? OR state='active')"
            args.extend((end, start))
        windows = [(row["start"], row["end"] if row["state"] == "closed" else upper)
                   for row in self.db.execute(query, args)]
        windows.append((now - grace, upper))
        merged = []
        for left, right in sorted(windows):
            if right is None or right <= left:
                continue
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        return merged

    @staticmethod
    def _event_pieces(start, end, windows, window_ends):
        for index in range(bisect_right(window_ends, start), len(windows)):
            left, right = windows[index]
            if left >= end:
                break
            yield max(start, left), min(end, right)

    def _cleanup_events_locked(self, camera=None):
        """Bound annotations at startup/retention and periodically, not per packet."""
        query = "SELECT camera,kind,start,end FROM recording_events"
        rows = self.db.execute(query if camera is None else query + " WHERE camera=?",
                               () if camera is None else (camera,)).fetchall()
        now = time.time()
        by_camera = {}
        changes = []
        for row in rows:
            camera_id = row["camera"]
            if camera_id not in by_camera:
                windows = self._event_windows_locked(camera_id, now)
                by_camera[camera_id] = windows, [right for _, right in windows]
            windows, ends = by_camera[camera_id]
            pieces = list(self._event_pieces(row["start"], row["end"], windows, ends))
            if pieces != [(row["start"], row["end"])]:
                changes.append((row, pieces))
        if changes:
            try:
                for row, pieces in changes:
                    self.db.execute("DELETE FROM recording_events WHERE camera=? AND kind=? AND start=?",
                                    (row["camera"], row["kind"], row["start"]))
                    self.db.executemany(
                        "INSERT INTO recording_events (camera,kind,start,end) VALUES (?,?,?,?)",
                        ((row["camera"], row["kind"], left, right) for left, right in pieces))
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                raise
        if camera is None:
            self._last_event_cleanup = time.monotonic()

    def record_events(self, camera_id, events):
        """Persist a worker's bounded batch; accept late/out-of-order observations.

        Entries contain kind (motion/person/pet), start and end epoch seconds.
        Retained annotated media and a short pending window are the only storage
        coverage. Neither notification settings nor JPEG Review are consulted.
        """
        batch = []
        for event in events:
            kind = event["kind"]
            start, end = float(event["start"]), float(event["end"])
            if kind not in ("motion", "person", "pet"):
                raise ValueError("invalid recording event kind")
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                raise ValueError("recording event must have finite positive duration")
            batch.append((kind, start, end))
        if not batch:
            return
        camera_id = str(camera_id)
        with self.lock:
            self._check_open()
            if time.monotonic() - self._last_event_cleanup >= 30:
                self._cleanup_events_locked()
            windows = self._event_windows_locked(
                camera_id, time.time(), min(item[1] for item in batch), max(item[2] for item in batch))
            ends = [right for _, right in windows]
            try:
                for kind, start, end in batch:
                    for left, right in self._event_pieces(start, end, windows, ends):
                        overlapping = self.db.execute(
                            "SELECT start,end FROM recording_events WHERE camera=? AND kind=?"
                            " AND start<=? AND end>=?", (camera_id, kind, right, left)).fetchall()
                        if overlapping:
                            left = min(left, min(row["start"] for row in overlapping))
                            right = max(right, max(row["end"] for row in overlapping))
                            self.db.executemany(
                                "DELETE FROM recording_events WHERE camera=? AND kind=? AND start=?",
                                ((camera_id, kind, row["start"]) for row in overlapping))
                        self.db.execute(
                            "INSERT INTO recording_events (camera,kind,start,end) VALUES (?,?,?,?)",
                            (camera_id, kind, left, right))
                self.db.commit()
            except sqlite3.Error:
                self.db.rollback()
                raise

    def timeline_data(self, camera, start, end):
        """Snapshot completed coverage and resolve pet > person > motion > none.

        Adjacent equal states merge, including across rotated clip boundaries;
        gaps never receive segments or events. 'classified' records annotation
        tracking, not proof that a quiet interval contains no object.
        """
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("timeline window must have finite positive duration")
        camera = str(camera)
        with self.lock:
            self._check_open()
            clips = [self._clip_metadata(row) for row in self.db.execute(
                "SELECT " + _FIELDS + " FROM recordings WHERE state='closed'"
                " AND camera=? AND start<? AND end>? ORDER BY start,id", (camera, end, start))]
            observations = self.db.execute(
                "SELECT kind,start,end FROM recording_events WHERE camera=? AND start<? AND end>?",
                (camera, end, start)).fetchall()
        boundaries = {}
        for clip in clips:
            left, right = max(start, clip["start"]), min(end, clip["end"])
            boundaries.setdefault(left, []).append(("clip", clip, 1))
            boundaries.setdefault(right, []).append(("clip", clip, -1))
        for event in observations:
            left, right = max(start, event["start"]), min(end, event["end"])
            boundaries.setdefault(left, []).append(("event", event["kind"], 1))
            boundaries.setdefault(right, []).append(("event", event["kind"], -1))
        active_clips = {}
        counts = {"motion": 0, "person": 0, "pet": 0}
        classified_count = 0
        segments, events = [], []
        previous = None
        for stamp in sorted(boundaries):
            if previous is not None and stamp > previous and active_clips:
                classified = classified_count > 0
                kind = next((value for value in ("pet", "person", "motion")
                             if classified and counts[value]), "none")
                if (segments and segments[-1]["end"] == previous
                        and segments[-1]["kind"] == kind and segments[-1]["classified"] == classified):
                    segments[-1]["end"] = stamp
                else:
                    segments.append({"start": previous, "end": stamp,
                                     "kind": kind, "classified": classified})
                if kind != "none":
                    clip_ids = {key for key, clip in active_clips.items() if clip["annotated"]}
                    if events and events[-1]["end"] == previous and events[-1]["kind"] == kind:
                        events[-1]["end"] = stamp
                        events[-1]["clips"].update(clip_ids)
                    else:
                        events.append({"start": previous, "end": stamp, "kind": kind, "clips": clip_ids})
            for category, value, delta in boundaries[stamp]:
                if category == "event":
                    counts[value] += delta
                else:
                    classified_count += delta * int(value["annotated"])
                    if delta > 0:
                        active_clips[value["id"]] = value
                    else:
                        active_clips.pop(value["id"], None)
            previous = stamp
        clip_order = {clip["id"]: index for index, clip in enumerate(clips)}
        for event in events:
            event["clips"] = sorted(event["clips"], key=clip_order.__getitem__)
        return {"clips": clips, "segments": segments, "events": events}

    def cameras(self):
        with self.lock:
            self._check_open()
            found = {}
            for row in self.db.execute(
                    "SELECT camera,name FROM recordings WHERE state='closed' ORDER BY start"):
                found[row["camera"]] = row["name"]
            result = []
            for camera in self.config.get("cameras", []):
                camera_id = str(camera["id"])
                result.append({"id": camera_id, "name": camera.get("name") or camera_id})
                found.pop(camera_id, None)
            result.extend({"id": camera, "name": name or camera} for camera, name in sorted(found.items()))
            return result

    def days(self, camera, timezone=None):
        """Recording dates in a browser IANA zone, or server local time if absent."""
        zone = ZoneInfo(timezone) if isinstance(timezone, str) else timezone
        with self.lock:
            self._check_open()
            windows = self.db.execute(
                "SELECT start,end FROM recordings WHERE camera=? AND state='closed' ORDER BY start",
                (camera,)).fetchall()
        dates = set()
        for row in windows:
            first = datetime.fromtimestamp(row["start"], zone).date()
            last = datetime.fromtimestamp(max(row["start"], row["end"] - 0.000001), zone).date()
            while first <= last:
                dates.add(first.isoformat())
                first += timedelta(days=1)
        return sorted(dates)

    @contextmanager
    def lease(self, clip_id, compatible=False):
        key = (clip_id, bool(compatible))
        with self.lock:
            self._check_open()
            row = self._row_locked(clip_id)
            if row is None or row["state"] != "closed":
                raise FileNotFoundError("no completed recording")
            if compatible and row["proxy_state"] != "closed":
                raise FileNotFoundError("playback copy is not ready")
            path = self._path(clip_id, compatible)
            if not path.is_file():
                raise FileNotFoundError("recording media is missing")
            self._leases[key] = self._leases.get(key, 0) + 1
        try:
            yield path
        finally:
            with self.lock:
                count = self._leases[key] - 1
                if count:
                    self._leases[key] = count
                else:
                    self._leases.pop(key)
                if not self._closed:
                    row = self._row_locked(clip_id)
                    if row is not None and row["state"] == "error" and not self._protected_locked(row):
                        self._delete_locked(row)
                    self._enforce_locked()

    def set_limits(self, max_gb, reserve_gb):
        maximum, reserve = _gb(max_gb, positive=True), _gb(reserve_gb)
        with self.lock:
            self._check_open()
            self.max_bytes, self.reserve_bytes = maximum, reserve
            self._enforce_locked()

    def enforce(self):
        with self.lock:
            self._check_open()
            restored = self._discover_orphans_locked()
            if restored:
                self._recover_locked(discover=False, ids=restored)
            for row in self.db.execute("SELECT id FROM recordings").fetchall():
                self._refresh_locked(row["id"])
            self._enforce_locked()

    def status(self):
        with self.lock:
            self._check_open()
            free = self._free_locked()
            counts = self.db.execute(
                "SELECT SUM(state='closed'),SUM(state='active'),COALESCE(SUM(proxy_bytes),0)"
                " FROM recordings").fetchone()
            errors = [dict(row) for row in self.db.execute(
                "SELECT id,error,proxy_error,bytes,proxy_bytes FROM recordings"
                " WHERE error!='' OR proxy_error!='' ORDER BY start")]
            errors.extend({"id": row["filename"], "error": row["error"], "bytes": row["bytes"],
                           "proxy_error": "", "proxy_bytes": 0}
                          for row in self.db.execute("SELECT * FROM recording_orphans ORDER BY filename"))
            if self._pending_bytes:
                errors.append({"id": "", "error": "recording index update failed; reconcile required",
                               "bytes": sum(self._pending_bytes.values()), "proxy_error": "", "proxy_bytes": 0})
            return {"used_bytes": self._usage_locked(), "max_bytes": self.max_bytes,
                    "reserve_bytes": self.reserve_bytes, "free_bytes": free,
                    "orphan_bytes": self._orphan_bytes,
                    "clips": counts[0] or 0, "active": counts[1] or 0,
                    "proxy_bytes": counts[2] + sum(delta for (_, column), delta in self._pending_bytes.items()
                                                   if column == "proxy_bytes"), "pruned": self.pruned,
                    "blocked": self.blocked, "errors": errors}

    @staticmethod
    def _complete_mp4(path):
        """Trim incomplete trailing fragments, never synthesize media or remux.

        A fragment is committed only after its whole mdat box. Nonfragmented
        finalized MP4s are left untouched and validated by the demuxer below.
        """
        size = path.stat().st_size
        offset = 0
        committed = 0
        fragment = False
        pending = False
        with path.open("rb") as file:
            while offset + 8 <= size:
                file.seek(offset)
                header = file.read(8)
                length, kind = struct.unpack(">I4s", header)
                minimum = 8
                if length == 1:
                    extension = file.read(8)
                    if len(extension) != 8:
                        break
                    length = struct.unpack(">Q", extension)[0]
                    minimum = 16
                elif length == 0:
                    length = size - offset
                if length < minimum or offset + length > size:
                    break
                if kind == b"moof":
                    fragment = True
                    pending = True
                offset += length
                if kind == b"mdat" and pending:
                    committed = offset
                    pending = False
                elif not pending:
                    committed = offset
        if fragment:
            if not committed:
                raise OSError("recording contains no complete fragment")
            if committed < size:
                with path.open("r+b", buffering=0) as file:
                    file.truncate(committed)
                    os.fsync(file.fileno())

    @classmethod
    def _inspect_mp4(cls, path):
        import av

        cls._complete_mp4(path)
        first = None
        last = None
        keyframe = False
        with av.open(str(path), mode="r") as media:
            if not media.streams.video:
                raise OSError("recording has no video stream")
            stream = media.streams.video[0]
            codec = stream.codec_context.name
            width, height = stream.codec_context.width, stream.codec_context.height
            for packet in media.demux(stream):
                if not packet.size or packet.pts is None or packet.time_base is None:
                    continue
                stamp = float(packet.pts * packet.time_base)
                if first is None:
                    first = stamp
                    keyframe = packet.is_keyframe
                length = float((packet.duration or 0) * packet.time_base)
                last = max(last if last is not None else stamp, stamp + length)
            if first is None or not keyframe or last is None:
                raise OSError("recording has no independently playable video")
            # Packet duration may be omitted; stream's declared duration is useful
            # only after real keyframe-starting packets have been observed.
            duration = last - first
            if stream.duration is not None and stream.time_base is not None:
                duration = max(duration, float(stream.duration * stream.time_base))
            if duration <= 0:
                raise OSError("recording has no measurable duration")
            return duration, codec, width, height

    def _ownership_locked(self, clip_id):
        """A durable marker proves ownership; a UUID filename alone does not."""
        try:
            with self._marker_path(clip_id).open("r", encoding="utf-8") as marker:
                text = marker.read(65537)
            if len(text) > 65536:
                return None
            data = json.loads(text)
            if (not isinstance(data, dict) or data.get("owner") != "tapo-recordings-v1"
                    or data.get("id") != clip_id):
                return None
            if any(not isinstance(data.get(key), str) for key in ("camera", "name", "codec")):
                return None
            start = float(data["start"])
            if not math.isfinite(start):
                return None
            datetime.fromtimestamp(start)
            for key in ("width", "height"):
                if not isinstance(data.get(key), int) or data[key] < 0:
                    return None
            data["start"] = start
            return data
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None

    def _discover_orphans_locked(self):
        """Charge unindexed video without inferring deletion rights from names.

        Marked recordings reconstruct their index and then use normal recovery.
        Unmarked UUID media may be unrelated: preserve it, visibly charge it, and
        require operator ownership resolution instead of deleting it implicitly.
        """
        previous = {row["filename"]: row["bytes"] for row in self.db.execute(
            "SELECT filename,bytes FROM recording_orphans")}
        indexed = {row["id"] for row in self.db.execute("SELECT id FROM recordings")}
        try:
            if self.directory.resolve() != self.directory:
                raise OSError("recording directory ownership changed")
            entries = list(self.directory.iterdir())
        except OSError:
            self._discovery_fault = True
            self.blocked = "recording directory cannot be reconciled; orphan charges retained"
            return []
        self._discovery_fault = False
        found = {}
        restored = []
        attempted = set()
        for entry in entries:
            match = _MEDIA_FILE.fullmatch(entry.name)
            if match is None:
                continue
            clip_id = match.group(1)
            if clip_id in indexed:
                continue
            try:
                metadata = entry.lstat()
            except FileNotFoundError:
                continue
            except OSError:
                self._discovery_fault = True
                found[entry.name] = previous.get(entry.name, 0)
                continue
            if stat.S_ISREG(metadata.st_mode) and clip_id not in attempted:
                attempted.add(clip_id)
                ownership = self._ownership_locked(clip_id)
                if ownership is not None:
                    try:
                        original_bytes = self._size_locked(clip_id)
                        proxy_bytes = self._size_locked(clip_id, True)
                    except OSError:
                        pass
                    else:
                        try:
                            self.db.execute(
                                "INSERT INTO recordings"
                                " (id,camera,name,start,codec,width,height,bytes,proxy_bytes,proxy_state)"
                                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                                (clip_id, ownership["camera"], ownership["name"], ownership["start"],
                                 ownership["codec"], ownership["width"], ownership["height"],
                                 original_bytes, proxy_bytes, "active" if proxy_bytes else "none"))
                            self.db.commit()
                        except sqlite3.Error:
                            self.db.rollback()
                            raise
                        self._used_bytes += original_bytes + proxy_bytes
                        indexed.add(clip_id)
                        restored.append(clip_id)
                        found.pop(clip_id + ".mp4", None)
                        found.pop(clip_id + ".h264.mp4", None)
                        continue
            # Never follow a link or credit an unreadable old file as deleted.
            # Unsafe entries also prevent further writes until reconciled.
            if not stat.S_ISREG(metadata.st_mode):
                self._discovery_fault = True
            found[entry.name] = (metadata.st_size if stat.S_ISREG(metadata.st_mode)
                                else max(metadata.st_size, previous.get(entry.name, 0)))
        error = "unindexed video ownership unavailable; preserved and charged"
        try:
            self.db.execute("DELETE FROM recording_orphans")
            self.db.executemany(
                "INSERT INTO recording_orphans (filename,bytes,error) VALUES (?,?,?)",
                ((filename, size, error) for filename, size in found.items()))
            self.db.commit()
        except sqlite3.Error:
            self.db.rollback()
            raise
        self._orphan_bytes = sum(found.values())
        return restored

    def _recover_locked(self, *, discover=True, ids=None):
        if discover:
            self._discover_orphans_locked()
        if ids is None:
            rows = self.db.execute("SELECT * FROM recordings ORDER BY start").fetchall()
        else:
            placeholders = ",".join("?" for _ in ids)
            rows = self.db.execute("SELECT * FROM recordings WHERE id IN (" + placeholders + ")",
                                   ids).fetchall()
        for original in rows:
            clip_id = original["id"]
            if not _ID.fullmatch(clip_id):
                # Do not derive a filesystem path from a damaged/imported ID.
                self._update_locked(clip_id, state="error", error="invalid recording ownership id")
                continue
            self._refresh_locked(clip_id)
            row = self._require_row_locked(clip_id)
            if row["state"] == "active":
                try:
                    duration, codec, width, height = self._inspect_mp4(self._path(clip_id))
                except Exception:
                    self._update_locked(clip_id, state="error", error="interrupted recording is not playable")
                else:
                    self._update_locked(clip_id, state="closed", end=row["start"] + duration,
                                        duration=duration, codec=codec, width=width, height=height,
                                        bytes=self._size_locked(clip_id), error="")
            elif row["state"] == "closed" and not row["bytes"]:
                self._update_locked(clip_id, state="error", error="recording media is missing")
            if row["proxy_state"] == "active":
                complete = self._require_row_locked(clip_id)
                try:
                    proxy_duration, _, _, _ = self._inspect_mp4(self._path(clip_id, True))
                    # A valid fragment is not necessarily a complete playback
                    # copy. Interrupted transcodes must not silently cut events.
                    if (complete["state"] != "closed" or complete["duration"] is None
                            or proxy_duration + 0.25 < complete["duration"]):
                        raise OSError("playback copy is incomplete")
                except Exception:
                    self.abort_proxy(clip_id, "interrupted playback conversion")
                else:
                    self._update_locked(clip_id, proxy_state="closed",
                                        proxy_bytes=self._size_locked(clip_id, True), proxy_error="")
            elif row["proxy_state"] == "closed" and not row["proxy_bytes"]:
                self._update_locked(clip_id, proxy_state="error", proxy_error="playback copy is missing")
            row = self._require_row_locked(clip_id)
            if row["state"] in ("error", "deleting"):
                self._delete_locked(row)

    def close(self):
        with self.lock:
            if self._closed:
                return
            failure = None
            for writer in list(self._writers.values()):
                try:
                    writer.close()
                except Exception as exc:
                    if failure is None:
                        failure = exc
            try:
                self.db.close()
            finally:
                self._closed = True
            if failure is not None:
                raise failure
