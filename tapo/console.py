"""Output: the log file, the console, and the dialog a windowed launch shows."""

import io
import math
import struct
import sys
import time
import wave
from pathlib import Path
from typing import NoReturn

from tapo import APP_DIR

LOG_DIR = APP_DIR
LOG_PATH = LOG_DIR / "tapoview.log"


def set_log(path: str | Path) -> None:
    """Write the log somewhere else, and keep its directory in step."""
    global LOG_PATH, LOG_DIR
    LOG_PATH = Path(path)
    LOG_DIR = LOG_PATH.parent

def log(message: str) -> None:
    """Append to the log file and echo to the console when there is one."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > 512_000:
            LOG_PATH.unlink()
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass                # a logger must not bring the application down; stdout below
                            # is what a person actually sees
    if sys.stdout is not None:
        print(line, flush=True)

def say(*parts: object) -> None:
    """print() that survives a start without a console (no stdout).

    It also survives a closed pipe: piping this into `head` is a normal thing to
    do, and writing to a pipe the reader has left raises rather than failing
    quietly.
    """
    if sys.stdout is None:
        return
    try:
        print(*parts, flush=True)
    except OSError:
        pass

BEEP_DIR = APP_DIR / "beeps"      # one file per tone, length and volume step


def beep_wav(frequency: int = 880, milliseconds: int = 180, volume: float = 0.6) -> bytes:
    """A short tone as a WAV, at the volume asked for.

    Windows' plain `Beep` has no volume parameter at all - it plays at whatever the
    system mixer says - so a volume slider needs a waveform we synthesise
    ourselves. 16-bit mono, with a short fade at each end so the start and stop do
    not click.
    """
    rate = 22050
    volume = max(0.0, min(1.0, float(volume)))
    count = max(1, int(rate * max(1, int(milliseconds)) / 1000.0))
    peak = int(32767 * volume * 0.7)                  # headroom, so 100% is not clipping
    fade = max(1, min(count // 8, rate // 200))       # about 5 ms
    frames = bytearray()
    for index in range(count):
        envelope = min(1.0, index / fade, (count - index) / fade)
        value = int(peak * envelope * math.sin(2 * math.pi * frequency * index / rate))
        frames += struct.pack("<h", value)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))
    return buffer.getvalue()


def _beep_file(frequency: int, milliseconds: int, volume: float) -> Path:
    """The tone as a file, because Windows cannot play memory asynchronously.

    `SND_MEMORY` and `SND_ASYNC` are mutually exclusive - trying both fails with
    "Cannot play asynchronously from memory" and drops the volume on the floor.
    A file per tone, length and volume step, written once and reused, is what
    keeps the sound off the calling thread and the volume in it.
    """
    step = int(round(max(0.0, min(1.0, volume)) * 20))       # 5%, matching the slider
    path = BEEP_DIR / f"beep-{int(frequency)}-{int(milliseconds)}-{step:02d}.wav"
    if not path.is_file():
        BEEP_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(beep_wav(frequency, milliseconds, step / 20))
    return path


def pc_beep(frequency: int = 880, milliseconds: int = 180, volume: float = 0.6) -> None:
    """Ring the PC's sound output at a chosen volume.

    Here rather than next to any one caller: this is the machine's way of getting
    attention, and the alert policy is what decides whether it should.
    """
    if sys.platform != "win32" or volume <= 0:
        return
    try:
        import winsound
    except ImportError:
        return
    try:
        path = _beep_file(frequency, milliseconds, volume)
    except Exception as exc:                          # never let a beep break an alert path
        log(f"could not write a beep: {exc}")
        return
    try:
        from tapo.listen import play_beep_file
        if not play_beep_file(str(path), max(1, int(milliseconds)) / 1000.0):
            raise RuntimeError("the sound output did not take the beep")
    except Exception as exc:
        log(f"beep through the sound output failed: {exc}")
        try:
            winsound.Beep(int(frequency), int(milliseconds))
            log("beep: fell back to the plain system beep, which ignores the volume")
        except Exception as fallback:                 # no audio device, or blocked
            log(f"beep failed: {fallback}")

def fatal(message: str) -> NoReturn:
    log(f"FATAL {message}")
    if sys.stdout is None and sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "Tapo Cameras", 0x10)
    else:
        say(f"Error: {message}")
    raise SystemExit(1)
