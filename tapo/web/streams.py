"""Responses that last: live pictures, camera sound and recorded video."""

import os
import re
import select
import socket
import time

from tapo.console import log
from tapo.constants import LANES


def _client_gone(connection: socket.socket | None) -> bool:
    """Whether the peer has closed a streaming response.

    A streaming GET sends nothing more, so the only way to notice a browser that left
    while the lane had no new frame is to ask the socket: readable with an empty peek
    means end of file. Without this, a viewer that closes during a camera outage holds
    its lane, its thread and the camera's stream slot for the life of the process.
    """
    if connection is None:
        return True
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return bool(readable) and not connection.recv(1, socket.MSG_PEEK)
    except (OSError, ValueError):
        return True


def _start(handler, content_type: str) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.close_connection = True


def _short_of_memory(error: Exception) -> bool:
    """Whether the PC had no memory left for this picture. OpenCV has its own way to say so: -4."""
    return isinstance(error, MemoryError) or getattr(error, "code", None) == -4


def send_pictures(handler, camera_id: str, lane: str, ticket: str = "", again: bool = False) -> None:
    """MJPEG for one camera lane.

    A page cannot see that a picture stopped arriving: its <img> just keeps the last one.
    So the page names each request with a `ticket`, and /status says how long ago each of
    them was sent something. `again` is a page replacing one that stopped.

    `full` is the enlarged view: it reads the same shared RTSP session but serves the
    camera's own resolution, encoded for that one client, so the tiles can stay at a
    cheaper size without the zoom losing detail.
    """
    viewer, full = handler.viewer, lane == "full"
    if lane not in LANES and not full:
        handler.send_error(400, "unknown picture size")
        return
    capture = viewer.registry.acquire(camera_id, "hi" if full else lane)
    if capture is None:
        handler.send_error(404, "unknown camera")
        return
    log(f"viewer attached: {capture.label}{' (native view)' if full else ''} from {handler.client_address[0]}"
        + (" - the page's picture had stopped" if again else ""))
    ticket = ticket[:40]
    last = capture.seq
    said = 0.0                              # when the last picture was skipped for want of memory
    try:
        _start(handler, "multipart/x-mixed-replace; boundary=frame")
        viewer.pictures[ticket] = time.monotonic()
        while not viewer.stopping.is_set():
            try:
                data, seq = capture.wait_frame(last, full=full)
            except Exception as error:
                if not _short_of_memory(error):
                    raise
                if not said or time.monotonic() - said > 60:     # once for each shortage
                    log(f"{capture.label}: the PC is short of memory - pictures are skipped until it has some")
                said = time.monotonic()
                if viewer.stopping.wait(0.5) or _client_gone(handler.connection):
                    break
                continue
            if data is None or seq == last:
                if capture.stopped.is_set() or _client_gone(handler.connection):
                    break                # retired lane, or nobody is listening
                continue
            last = seq
            handler.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(data)).encode() + b"\r\n\r\n")
            handler.wfile.write(data)
            handler.wfile.write(b"\r\n")
            viewer.pictures[ticket] = time.monotonic()
    except OSError:
        pass
    finally:
        viewer.pictures.pop(ticket, None)
        viewer.registry.release(capture)
        log(f"viewer detached: {capture.label}")


def send_sound(handler, camera_id: str) -> None:
    viewer = handler.viewer
    source = viewer.audio.acquire(camera_id)
    if source is None:
        handler.send_error(404, "unknown camera")
        return
    log(f"audio listener attached: {source.label} from {handler.client_address[0]}")
    cursor = [0]
    try:
        _start(handler, "audio/L16;rate=8000;channels=1")
        while not viewer.stopping.is_set():
            data = source.copy_read(cursor, timeout=1.0)
            if data:
                handler.wfile.write(data)
            elif source.stopped.is_set() or _client_gone(handler.connection):
                break                    # the source gave up, or the listener left
    except OSError:
        pass
    finally:
        viewer.audio.release(source)
        log(f"audio listener detached: {source.label}")


def byte_range(requested: str, size: int) -> tuple[int, int] | None:
    """First and last byte a Range header asks for, or None if the file has no such part."""
    match = re.fullmatch(r"bytes=(\d{0,30})-(\d{0,30})", requested.strip())
    if match is None or not any(match.groups()):
        return None
    first, last = match.groups()
    start = int(first) if first else max(0, size - int(last))
    end = min(int(last), size - 1) if first and last else size - 1
    return (start, end) if start <= end else None


def send_recording(handler, clip_id: str, args: dict, *, head: bool = False) -> None:
    """One saved clip, or the part of it a player asks for while seeking."""
    viewer = handler.viewer
    download = (args.get("download") or ["0"])[0] == "1"
    compatible = not download and (args.get("compatible") or ["0"])[0] == "1"
    with viewer.recording_lock:
        if viewer.stopping.is_set():
            handler.send_error(503, "viewer is stopping")
            return
        store = viewer.recordings_api().store
    try:
        with store.lease(clip_id, compatible=compatible) as path:
            if path is None:
                raise FileNotFoundError(clip_id)
            with path.open("rb") as source:
                size = source.seek(0, os.SEEK_END)
                requested = handler.headers.get("Range")
                part = byte_range(requested, size) if requested else (0, size - 1)
                if part is None:
                    handler.send_response(416)
                    handler.send_header("Content-Range", f"bytes */{size}")
                    handler.send_header("Content-Length", "0")
                    handler.end_headers()
                    return
                start, end = part
                length = end - start + 1
                handler.send_response(206 if requested else 200)
                handler.send_header("Content-Type", "video/mp4")
                handler.send_header("Content-Length", str(length))
                handler.send_header("Accept-Ranges", "bytes")
                handler.send_header("Cache-Control", "no-store")
                if requested:
                    handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                if download:
                    handler.send_header("Content-Disposition", 'attachment; filename="recording.mp4"')
                handler.end_headers()
                if head:
                    return
                source.seek(start)
                handler.connection.settimeout(5)
                while length and not viewer.stopping.is_set():
                    block = source.read(min(length, 64 * 1024))
                    if not block:
                        break
                    handler.wfile.write(block)
                    length -= len(block)
                if length:
                    handler.close_connection = True
    except FileNotFoundError:
        handler.send_error(404, "recording is unavailable")
    except RuntimeError:
        handler.send_error(409, "recording is not ready")
    except OSError:
        handler.close_connection = True
