"""What makes this PC ring, and what it plays."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

from tapo.alerts import Alerts
from tapo.web.server import ViewerServer
from tests.common import check, free_port, get, patch_globals

if TYPE_CHECKING:


    pass

def check_alerts() -> None:
    """The local alert policy: three toggles per camera, confirmation, cooldown.

    Nothing camera-side feeds this, so the checks drive it directly with a clock
    they control and a ring they can count - the decisions are the whole policy,
    and they are all in one place to be read.
    """
    print("\nLocal alerts")
    rung, badged = [], []
    clock = {"now": 1000.0}
    alerts = Alerts({"alert_score": 0.85, "alert_volume": 0.6},
                    ring=lambda volume: rung.append((clock["now"], volume)),
                    notify=lambda camera, kind, score, at: badged.append(kind),
                    clock=lambda: clock["now"])
    camera = {"id": "camA", "host": "10.0.0.9", "beep": True,
              "alerts": {"motion": True, "person": True, "pet": True}}

    check("the settings are per camera, with a confidence per class",
          alerts.settings({"id": "camB"}) == {"motion": False, "person": True, "pet": True,
                                              "scores": {"person": 0.60, "dog": 0.40,
                                                         "cat": 0.40},
                                              "volume": 0.6, "muted": False},
          str(alerts.settings({"id": "camB"})))
    check("and a camera can override them one class at a time",
          alerts.settings({"id": "camB", "alerts": {"scores": {"dog": 0.25}}})["scores"]
          == {"person": 0.60, "dog": 0.25, "cat": 0.40},
          str(alerts.settings({"id": "camB", "alerts": {"scores": {"dog": 0.25}}})["scores"]))
    check("while a camera-level `pet` sets both of its animals",
          alerts.settings({"id": "camB", "alerts": {"scores": {"pet": 0.25}}})["scores"]
          == {"person": 0.60, "dog": 0.25, "cat": 0.25},
          str(alerts.settings({"id": "camB", "alerts": {"scores": {"pet": 0.25}}})["scores"]))
    check("the single confidence this used to be still counts, for every class",
          alerts.settings({"id": "camB", "alerts": {"score": 0.77}})["scores"]
          == {"person": 0.77, "dog": 0.77, "cat": 0.77})
    check("and a confidence that is not a number falls back",
          alerts.settings({"id": "camB", "alerts": {"scores": {"person": "soon"}}})["scores"]["person"]
          == 0.60)

    person = [{"class": "person", "score": 0.9}]
    rung.clear()
    badged.clear()
    check("one frame is not an encounter", alerts.predictions(camera, person) == [], str(rung))
    check("the second frame rings", alerts.predictions(camera, person) == ["person"], str(rung))
    check("and it rang once, with the tile badged", len(rung) == 1 and badged == ["person"],
          f"{rung} {badged}")

    rung.clear()
    alerts.predictions(camera, person)                      # same encounter, one second later
    alerts.predictions(camera, person)
    check("the cooldown stops the same encounter ringing again", rung == [], str(rung))

    clock["now"] += 120
    alerts.predictions(camera, person)
    check("a new encounter after the cooldown rings again",
          alerts.predictions(camera, person) == ["person"], str(rung))

    rung.clear()
    clock["now"] += 120
    check("a dog rings as a pet", alerts.predictions(camera, [{"class": "dog", "score": 0.9}]) == []
          and alerts.predictions(camera, [{"class": "dog", "score": 0.9}]) == ["pet"], str(rung))
    clock["now"] += 120
    check("a cat rings as a pet too",
          alerts.predictions(camera, [{"class": "cat", "score": 0.91}]) == []
          and alerts.predictions(camera, [{"class": "cat", "score": 0.91}]) == ["pet"])

    clock["now"] += 120
    check("a person below 60% is not an alert",
          alerts.predictions(camera, [{"class": "person", "score": 0.55}]) == []
          and alerts.predictions(camera, [{"class": "person", "score": 0.55}]) == [])
    clock["now"] += 120
    check("a person at 60% is",
          alerts.predictions(camera, [{"class": "person", "score": 0.62}]) == []
          and alerts.predictions(camera, [{"class": "person", "score": 0.62}]) == ["person"])
    clock["now"] += 120
    check("a dog below 40% is not an alert",
          alerts.predictions(camera, [{"class": "dog", "score": 0.35}]) == []
          and alerts.predictions(camera, [{"class": "dog", "score": 0.35}]) == [])
    clock["now"] += 120
    check("a dog at 40% is",
          alerts.predictions(camera, [{"class": "dog", "score": 0.42}]) == []
          and alerts.predictions(camera, [{"class": "dog", "score": 0.42}]) == ["pet"])

    quiet = dict(camera, alerts={"motion": True, "person": False, "pet": False})
    clock["now"] += 120
    rung.clear()
    alerts.predictions(quiet, [{"class": "person", "score": 0.99}])
    alerts.predictions(quiet, [{"class": "person", "score": 0.99}])
    check("switching people off silences them for that camera alone", rung == [], str(rung))
    check("while another camera still rings",
          alerts.predictions(camera, [{"class": "person", "score": 0.99}]) == []
          and alerts.predictions(camera, [{"class": "person", "score": 0.99}]) == ["person"])

    rung.clear()
    badged.clear()
    clock["now"] += 120
    muted = dict(camera, beep=False)
    check("muting still badges the tile", alerts.predictions(muted, [{"class": "person", "score": 0.9}]) == []
          and alerts.predictions(muted, [{"class": "person", "score": 0.9}]) == ["person"]
          and badged == ["person"], f"{rung} {badged}")
    check("but makes no noise", rung == [], str(rung))

    rung.clear()
    clock["now"] += 120
    check("motion rings when it is switched on", alerts.motion(camera) is True, str(rung))
    check("and not twice inside the cooldown", alerts.motion(camera) is False)
    clock["now"] += 120
    check("but a later event rings again", alerts.motion(camera) is True)
    check("motion is off by default for a camera that never asked",
          alerts.motion({"id": "camB", "beep": True}) is False)
    check("and a camera with motion off stays quiet",
          alerts.motion(dict(camera, alerts={"motion": False})) is False)

    rung.clear()
    badged.clear()
    clock["now"] += 120
    alerted = dict(camera, alerts={"person": True, "volume": 0.15})
    alerts.predictions(alerted, [{"class": "person", "score": 0.9}])
    alerts.predictions(alerted, [{"class": "person", "score": 0.9}])
    check("the ring is told how loud to be, per camera", bool(rung) and rung[0][1] == 0.15, str(rung))
    clock["now"] += 120
    alerts.predictions(camera, [{"class": "person", "score": 0.9}])
    alerts.predictions(camera, [{"class": "person", "score": 0.9}])
    check("and a camera without its own uses the global volume", bool(rung) and rung[-1][1] == 0.6, str(rung))
    check("a volume outside 0-1 is clamped, not obeyed",
          alerts.settings({"id": "camB", "alerts": {"volume": 9}})["volume"] == 1.0
          and alerts.settings({"id": "camB", "alerts": {"volume": -3}})["volume"] == 0.0)
    check("and one that is not a number falls back",
          alerts.settings({"id": "camB", "alerts": {"volume": "loud"}})["volume"] == 0.6)

    status = alerts.status()
    check("the policy reports what it rang", status["rings"] >= 5 and status["counts"]["camA"]["motion"] == 2,
          str(status))
    check("a recent alert is offered for the tile badge", len(alerts.recent()) > 0)
    clock["now"] += 120
    check("and one from a while ago is not", alerts.recent(20) == [], str(alerts.recent(20)))


def check_alerts_route(scratch: Path) -> None:
    """The route the three toggles write through, and what /status tells the page."""
    print("\nAlert toggles")
    from unittest.mock import patch
    restore = patch_globals(CONFIG_PATH=scratch / "alert-cameras.json", LOG_PATH=scratch / "alert.log",
                            EVENTS_DB=scratch / "alert-events.db")
    server = None
    acquire_patch = patch("tapo.capture.Registry.acquire", return_value=None)
    acquire_patch.start()
    try:
        config = {"cameras": [{"id": "camA", "name": "Fixture", "host": "127.0.0.1", "model": "Tapo",
                               "alerts": {"motion": False, "person": True, "pet": False}}],
                  "camera_events": False, "bind": "127.0.0.1", "collect": False,
                  "detect": True, "detect_provider": "cpu",
                  "alert_scores": {"person": 0.85, "pet": 0.85},
                  "tile_log_lines": 99, "tile_log_fade_seconds": 30}
        port = free_port()
        server = ViewerServer(config, ("127.0.0.1", port))
        threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        def post(path, payload):
            request = urllib.request.Request(base + path, method="POST",
                                             data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=8) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                return error.code, {}

        status, result = post("/api/cameras/camA/settings", {"pet": True})
        check("a toggle turns one kind on and leaves the others alone",
              status == 200 and result["alerts"]["pet"] is True
              and result["alerts"]["person"] is True and result["alerts"]["motion"] is False,
              str(result))
        check("the answer is the live settings, not the request",
              result["alerts"]["scores"] == {"person": 0.85, "dog": 0.85, "cat": 0.85}
              and result["alerts"]["muted"] is False, str(result))
        status, result = post("/api/cameras/camA/settings", {"person": False, "motion": True})
        check("two kinds can be set at once",
              result["alerts"]["person"] is False and result["alerts"]["motion"] is True, str(result))
        status, result = post("/api/cameras/camA/settings", {"scores": {"person": 0.45}})
        check("the confidence can be moved one class at a time",
              result["alerts"]["scores"] == {"person": 0.45, "dog": 0.85, "cat": 0.85},
              str(result["alerts"].get("scores")))
        status, result = post("/api/cameras/camA/settings", {"volume": 0.35})
        check("so can the beep volume", result["alerts"]["volume"] == 0.35, str(result))
        saved = json.loads((scratch / "alert-cameras.json").read_text(encoding="utf-8"))
        check("the change is written to the settings file",
              saved["cameras"][0]["alerts"]["person"] is False
              and saved["cameras"][0]["alerts"]["scores"] == {"person": 0.45},
              str(saved["cameras"][0].get("alerts")))
        check("and only what was overridden is pinned there, not the other class",
              "pet" not in saved["cameras"][0]["alerts"]["scores"])

        status, payload = get(base + "/status")
        body = json.loads(payload)
        entry = body["cameras"][0]
        check("/status carries each camera's live alert settings",
              entry["alerts"]["person"] is False
              and entry["alerts"]["scores"] == {"person": 0.45, "dog": 0.85, "cat": 0.85},
              str(entry.get("alerts")))
        check("/status reports what the policy has rung", "rings" in body["alerts"], str(body.get("alerts")))


        # The feed has to outlast the fade, or a line would vanish mid-fade.
        server.viewer.detections._entries += [
            {"id": "camA", "host": "127.0.0.1", "kind": "person", "score": 0.9, "at": "", "time": time.time() - age}
            for age in (90, 40)]
        status, payload = get(base + "/status")
        freshness = [time.time() - entry["time"] for entry in json.loads(payload)["detections"]]
        check("the feed reaches a little past the fade", any(35 <= age <= 45 for age in freshness),
              str([round(age) for age in freshness]))
        check("and not much further", all(age < 30 + 15 for age in freshness),
              str([round(age) for age in freshness]))

        camera = server.viewer.registry.cameras["camA"]
        for _ in range(55):
            server.viewer._note_alert(camera, "person", 0.9, time.time())
        status, payload = get(base + "/status")
        feed = json.loads(payload)["detections"]
        check("the alert feed carries the score the tile log shows",
              bool(feed) and all("score" in entry for entry in feed), str(feed[:1]))
        check("and holds enough for several lines on every camera",
              len(feed) == 50, f"{len(feed)} entries")
        check("each entry says which camera it belongs to",
              all(entry["id"] == "camA" for entry in feed))
    finally:
        if server is not None:
            server.stop()
        restore()
        acquire_patch.stop()


def check_beep(scratch: Path) -> None:
    """The beep waveform, because its volume is a setting of ours.

    Windows' plain Beep has no volume at all, so the tone is synthesised and the
    volume is an amplitude in it. That makes "how loud" a thing that can be read
    back and checked, rather than something only an ear could confirm.
    """
    print("\nThe beep")
    import io
    import struct as packer
    import wave

    from tapo.console import beep_wav

    def peaks(volume):
        blob = beep_wav(880, 120, volume)
        with wave.open(io.BytesIO(blob)) as handle:
            channels, width, rate = handle.getnchannels(), handle.getsampwidth(), handle.getframerate()
            count = handle.getnframes()
            frames = handle.readframes(count)
        samples = packer.unpack(f"<{len(frames) // 2}h", frames)
        return max(abs(value) for value in samples), (channels, width, rate, count)

    top, shape = peaks(0.6)
    check("the beep is a short mono 16-bit tone",
          shape[0] == 1 and shape[1] == 2 and shape[2] == 22050
          and abs(shape[3] - int(22050 * 0.12)) <= 1, str(shape))
    wanted = int(32767 * 0.6 * 0.7)
    check("and its peak follows the volume", wanted * 0.97 <= top <= wanted, f"{top} vs {wanted}")
    louder, _ = peaks(1.0)
    quieter, _ = peaks(0.25)
    check("louder really is louder", louder > top > quieter, f"{louder} {top} {quieter}")
    silent, _ = peaks(0.0)
    check("and zero volume is silence", silent == 0, str(silent))
    check("above 100% is not allowed to clip past full scale", peaks(4.0)[0] <= int(32767 * 0.7) + 1,
          str(peaks(4.0)[0]))

    # The tone has to live in a file: Windows refuses SND_MEMORY with SND_ASYNC,
    # and playing it on the calling thread would stall the detector. A file per
    # volume step is written once and reused.

    import tapo.console as console
    original = console.BEEP_DIR
    console.BEEP_DIR = scratch / "beeps"
    try:
        path = console._beep_file(880, 180, 0.6)
        check("the beep is written as a file", path.is_file() and path.stat().st_size > 1000,
              str(path))
        check("once per volume step, not once per beep",
              console._beep_file(880, 180, 0.58) == path and console._beep_file(880, 180, 0.62) == path,
              "5% steps share a file")
        check("and a different volume is a different file",
              console._beep_file(880, 180, 0.2) != path)
        # What the name claims: pc_beep returns before writing at zero volume.
        tones = set(console.BEEP_DIR.glob("*.wav"))
        console.pc_beep(880, 180, 0.0)
        check("zero volume never reaches the audio device",
              set(console.BEEP_DIR.glob("*.wav")) == tones)
    finally:
        console.BEEP_DIR = original


def check_alert_listen(scratch: Path) -> None:
    """An alert plays the camera's own microphone, for as long as the settings say.

    Three things are worth pinning: the WAV that reaches the sound card carries the
    volume that was asked for (Windows' own `Beep` ignores volume entirely, so this
    is the only place it can happen, and a volume above one must clip rather than
    wrap), a camera's own seconds and volume beat the shared ones, and the alert
    policy calls it on a ring and stays quiet on a muted one.
    """
    print("\nAlert listening")
    import array as _array
    import io as _io
    import time as _time
    import wave as _wave

    from tapo import listen as listen_module
    from tapo.listen import BYTES_PER_SECOND, CHUNK_SECONDS, AlertListener, wav_bytes

    original_dir = listen_module.LISTEN_DIR
    listen_module.LISTEN_DIR = scratch / "listen"

    def read_wav(blob: bytes):
        with _wave.open(_io.BytesIO(blob), "rb") as handle:
            return (handle.getnchannels(), handle.getsampwidth(), handle.getframerate(),
                    _array.array("h", handle.readframes(handle.getnframes())))

    try:
        quiet = _array.array("h", [1000, -1000, 32767, -32768]).tobytes()
        channels, width, rate, samples = read_wav(wav_bytes(quiet, 1.0))
        check("the sound handed to Windows is 8 kHz 16-bit mono, what the decoder gives",
              (channels, width, rate) == (1, 2, 8000), f"{channels} {width} {rate}")
        check("and at full volume it is the samples unchanged",
              list(samples) == [1000, -1000, 32767, -32768], str(list(samples)))
        check("half volume halves the samples",
              list(read_wav(wav_bytes(quiet, 0.5))[3]) == [500, -500, 16383, -16384],
              str(list(read_wav(wav_bytes(quiet, 0.5))[3])))
        check("a volume above one is the sound card's own level and nothing louder",
              list(read_wav(wav_bytes(quiet, 2.0))[3]) == [1000, -1000, 32767, -32768],
              str(list(read_wav(wav_bytes(quiet, 2.0))[3])))
        check("and zero is silence, not the mixer deciding for us",
              list(read_wav(wav_bytes(quiet, 0.0))[3]) == [0, 0, 0, 0],
              str(list(read_wav(wav_bytes(quiet, 0.0))[3])))
        check("a volume that is not a number falls back rather than failing the alert",
              list(read_wav(wav_bytes(quiet, "loud"))[3]) == [1000, -1000, 32767, -32768])

        camera = {"id": "camA", "host": "10.0.0.9", "beep": True, "alerts": {"motion": True}}
        listener = AlertListener({"alert_listen_seconds": 15.0, "alert_listen_volume": 1.0},
                                 None, play=lambda path: None)
        check("the shared values are fifteen seconds at full volume",
              listener.settings(camera) == {"enabled": True, "seconds": 15.0, "volume": 1.0},
              str(listener.settings(camera)))
        own = listener.settings(dict(camera, listen_seconds=4, listen_volume=0.3))
        check("a camera may ask for its own length and volume",
              own == {"enabled": True, "seconds": 4.0, "volume": 0.3}, str(own))
        check("a length nobody wants to hear is floored, not obeyed",
              listener.settings(dict(camera, listen_seconds=0))["seconds"] == 0.5,
              str(listener.settings(dict(camera, listen_seconds=0))))
        off = AlertListener({"alert_listen": False}, None, play=lambda path: None)
        check("and the whole thing can be switched off",
              off.settings(camera)["enabled"] is False
              and off.alerted(camera, "person", 0.9, 0.0) is False)

        # a camera that alerts: the microphone is opened once, played in chunks, and
        # handed back when the listen is over.
        played: list[bytes] = []
        handed = {"reads": 0}

        class _Source:
            def __init__(self):
                self.stopped = threading.Event()

            def copy_read(self, cursor: list, timeout: float = 0.25) -> bytes:
                handed["reads"] += 1
                if handed["reads"] <= 2:
                    return b"\x00\x01" * int(BYTES_PER_SECOND * CHUNK_SECONDS / 2)
                _time.sleep(0.01)
                return b""

            def snapshot(self):
                return {"state": "live", "error": "", "clients": 1}


        class _Audio:
            def __init__(self):
                self.acquired = 0
                self.released = 0

            def acquire(self, camera_id):
                self.acquired += 1
                return _Source()

            def release(self, source):
                self.released += 1

            def is_current(self, source):
                return not source.stopped.is_set()

        audio = _Audio()
        listener = AlertListener({"alert_listen_seconds": 0.5, "alert_listen_volume": 1.0},
                                 audio, play=lambda path: played.append(Path(path).read_bytes()))
        started = listener.alerted(camera, "person", 0.9, 0.0)
        for _ in range(100):
            if not listener.status()["playing"]:
                break
            _time.sleep(0.05)
        listener.stop()
        check("an alert starts a listen", started is True)
        check("the microphone is opened once and handed back afterwards",
              audio.acquired == 1 and audio.released == 1,
              f"acquired {audio.acquired}, released {audio.released}")
        check("played microphone chunks are removed after playback",
              not list(Path(listener.directory).glob("listen-*.wav")))
        if played:
            check("the played WAV carries the decoded PCM and its format",
                  read_wav(played[0])[:3] == (1, 2, 8000)
                  and list(read_wav(played[0])[3]) == [256] * 4000)
        state = listener.status()
        check("the status page says what is playing and what it played",
              state["listens"] == {"camA": 1} and state["recent"]
              and state["recent"][-1]["camera"] == "camA", str(state))

        # a second alert while one is running extends it rather than opening another
        audio2 = _Audio()
        listener = AlertListener({"alert_listen_seconds": 30.0}, audio2, play=lambda path: None)
        listener.alerted(camera, "person", 0.9, 0.0)
        _time.sleep(0.15)
        listener.alerted(camera, "pet", 0.8, 0.0)
        check("a second alert on a camera already playing extends that listen",
              audio2.acquired == 1 and listener.status()["playing"]["camA"]["extends"] == 1,
              f"acquired {audio2.acquired}, {listener.status()['playing']}")
        listener.stop()
        _time.sleep(0.3)
        check("and stopping the viewer ends it", not listener.status()["playing"])

        # the policy: a ring listens, a muted camera does not
        heard: list[str] = []
        from tapo.alerts import Alerts
        policy = Alerts({"alert_volume": 0.6}, ring=lambda volume: None,
                        listen=lambda cam, kind, score, when: heard.append(kind))
        policy.motion(camera, at=1000.0)
        check("a ring asks the listener to play that camera", heard == ["motion"], str(heard))
        policy.motion(dict(camera, beep=False), at=2000.0)
        check("a muted camera stays silent, which is what mute means here",
              heard == ["motion"], str(heard))
        # Chunking preserves sample order without repeating seams.
        ramp = _array.array("h", (index % 30000 - 15000 for index in range(12000))).tobytes()

        class _RampSource(_Source):
            def __init__(self):
                super().__init__()
                self.at = 0

            def copy_read(self, cursor: list, timeout: float = 0.25) -> bytes:
                if self.at >= len(ramp):
                    _time.sleep(0.01)
                    return b""
                chunk = ramp[self.at:self.at + 8000]
                self.at += len(chunk)
                return chunk

            def snapshot(self):
                return {"state": "live", "error": "", "clients": 1}

        class _RampAudio(_Audio):
            def acquire(self, camera_id):
                return _RampSource()

            def release(self, source):
                pass

        blocks: list[bytes] = []
        listener = AlertListener({"alert_listen_seconds": 2.0}, _RampAudio(),
                                 play=lambda path: blocks.append(Path(path).read_bytes()))
        listener.alerted(camera, "person", 0.9, 0.0)
        for _ in range(80):
            if not listener.status()["playing"]:
                break
            _time.sleep(0.05)
        samples = _array.array("h")
        for blob in blocks:
            samples.extend(read_wav(blob)[3])
        check("every microphone sample is played once and in order",
              samples.tobytes() == ramp, f"in 12000 samples, out {len(samples)}")

        # Pace a buffered second by sample duration, using an isolated virtual clock.
        from tapo.listen import SoundOutput
        clock = [0.0]
        completed = threading.Event()
        starts = []
        class _TimedSource(_RampSource):
            def copy_read(self, cursor, timeout=0.25):
                chunk = super().copy_read(cursor, timeout)
                if not chunk:
                    clock[0] += timeout
                return chunk
        class _TimedAudio(_Audio):
            def acquire(self, camera_id):
                return _TimedSource()
            def release(self, source):
                completed.set()
        def advance(stop, seconds):
            clock[0] += seconds
            return stop.is_set()
        paced = AlertListener({"alert_listen_seconds": 2}, _TimedAudio(),
                              play=lambda path: starts.append(clock[0]),
                              clock=lambda: clock[0], wait=advance,
                              output=SoundOutput(clock=lambda: clock[0]))
        paced.alerted(camera, "person", 0.9, 0)
        finished = completed.wait(3)
        paced.stop()
        check("buffered PCM starts only after the previous chunk's duration",
              finished and len(starts) == 3
              and all(b - a >= CHUNK_SECONDS - 1e-9 for a, b in zip(starts, starts[1:], strict=False)),
              str(starts))

        started_chunk = threading.Event()
        cancelled_chunks, stops = [], []
        def capture_chunk(path):
            cancelled_chunks.append(Path(path).read_bytes())
            started_chunk.set()
        cancelled = AlertListener({"alert_listen_seconds": 30}, _RampAudio(),
                                  play=capture_chunk, stop_play=lambda: stops.append(True),
                                  output=SoundOutput())
        cancelled.alerted(camera, "person", 0.9, 0)
        started = started_chunk.wait(3)
        cancelled.cancel("camA")
        cancelled.stop()
        check("mute stops current output, discards queued PCM and cleans its files",
              started and len(cancelled_chunks) == 1 and len(stops) == 1
              and not list(Path(cancelled.directory).glob("listen-*.wav")))

        # An expired worker may still be releasing its source when the next alert arrives.
        cleaning, allow_cleanup = threading.Event(), threading.Event()
        new_acquired = threading.Event()
        class _CleanupAudio(_Audio):
            def __init__(self):
                self.acquired = self.released = 0
            def acquire(self, camera_id):
                self.acquired += 1
                if self.acquired == 2:
                    new_acquired.set()
                return _RampSource()
            def release(self, source):
                self.released += 1
                if self.released == 1:
                    cleaning.set()
                    allow_cleanup.wait(3)
        cleanup_audio = _CleanupAudio()
        replacing = dict(camera, listen_seconds=0.5)
        handoff = AlertListener({}, cleanup_audio, play=lambda path: None,
                                output=SoundOutput())
        handoff.alerted(replacing, "person", 0.9, 0)
        reached_cleanup = cleaning.wait(3)
        replacing["listen_seconds"] = 30
        handoff.alerted(replacing, "person", 0.9, 0)
        replacement_started = new_acquired.wait(3)
        state = handoff.status()
        allow_cleanup.set()
        handoff.stop()
        check("an alert during old-worker cleanup starts a new listen, not a lost extension",
              reached_cleanup and replacement_started and state["listens"]["camA"] == 2
              and state["playing"]["camA"]["extends"] == 0
              and cleanup_audio.acquired == cleanup_audio.released == 2)

        # Muting a camera mid-listen stops it: the bell means no noise.
        class _Silent(_Source):
            def copy_read(self, cursor: list, timeout: float = 0.25) -> bytes:
                _time.sleep(0.01)
                return b""

            def snapshot(self):
                return {"state": "live", "error": "", "clients": 1}

        class _Holding(_Audio):
            def acquire(self, camera_id):
                return _Silent()

            def release(self, source):
                pass

        muting = dict(camera, listen_seconds=30.0)
        listener = AlertListener({"alert_listen_seconds": 30.0}, _Holding(),
                                 play=lambda path: None)
        listener.alerted(muting, "person", 0.9, 0.0)
        _time.sleep(0.3)
        muting["beep"] = False
        for _ in range(40):
            if not listener.status()["playing"]:
                break
            _time.sleep(0.1)
        check("muting a camera while it listens stops that listen",
              not listener.status()["playing"], str(listener.status()["playing"]))

        # A microphone that will not open is reported, not waited out.
        class _Broken(_Source):
            def copy_read(self, cursor: list, timeout: float = 0.25) -> bytes:
                _time.sleep(0.01)
                return b""

            def snapshot(self):
                return {"state": "error", "error": "cannot open (connection refused)",
                        "clients": 1}

        class _BrokenAudio(_Audio):
            def acquire(self, camera_id):
                return _Broken()

            def release(self, source):
                pass

        listener = AlertListener({"alert_listen_seconds": 30.0}, _BrokenAudio(),
                                 play=lambda path: None)
        listener.alerted(camera, "person", 0.9, 0.0)
        for _ in range(60):
            if not listener.status()["playing"]:
                break
            _time.sleep(0.1)
        recent = listener.status()["recent"]
        check("a microphone that will not open is reported rather than waited out",
              bool(recent) and "cannot open" in recent[-1].get("error", ""), str(recent[-1:]))
        # Browser and alert readers retain independent cursors in one shared buffer.
        from tapo.audio import AudioSource
        source = AudioSource({"id": "camA", "host": "10.0.0.9"}, {})
        browser_like, listener_like = [0], [0]
        with source.condition:
            source.buffer.extend(b"abcdef")
            source.produced += 6
        first = source.copy_read(browser_like)
        second = source.copy_read(listener_like)
        check("a second consumer gets the bytes without taking them from the first",
              first == b"abcdef" and second == b"abcdef", str((first, second)))
        check("and neither of them is handed the same second twice",
              source.copy_read(browser_like) == b"" and source.copy_read(listener_like) == b"")
    finally:
        listen_module.LISTEN_DIR = original_dir
