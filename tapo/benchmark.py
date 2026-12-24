"""Replay preserved calibration clips without changing models or app settings.

Run ``python -m tapo.benchmark --manifest MANIFEST --provider current --output
REPORT --samples 12 --repeats 3`` before changing the installed CPU backend.
Repeat with ``--provider cpu`` or ``--provider directml`` after the Detector
supports explicit providers. ``current`` deliberately calls only Detector(name).

Reports and optional ``--frames-output BUNDLE.npz`` must be outside the repository.
The bundle streams low-lane BGR frames and raw network outputs for repeat zero;
its keys match frame records in the JSON. It contains private camera images.
``--paced`` schedules each clip at manifest ``sample_fps`` (default 1 FPS), not
at the source video's FPS. It changes neither sampling nor the running app.

Samples span each video's frame indices evenly, in ascending order. Clips are
sorted by camera/path and interleaved one sample at a time; the starting clip
rotates each repeat. Only one native frame is retained at a time. Video seeking
and decoding are measured separately from resize, YOLOX preprocessing, network
execution (including provider transfers), and prediction decoding/NMS. These
are replay costs, not live-stream decoder or application duty-cycle estimates.
CPU seconds use process_time, including all process threads, never wall time.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from tapo.detect.model import Detector
from tapo.detect.yolox import decode, normalise_box, preprocess

_REPOSITORY = Path(__file__).resolve().parents[1]
_STAGES = ("video_decode", "resize", "preprocess", "network", "postprocess", "total")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _timed[T, **P](stages: dict, name: str, operation: Callable[P, T],
                  *args: P.args, **kwargs: P.kwargs) -> T:
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        return operation(*args, **kwargs)
    finally:
        stages[name] = {"wall_seconds": time.perf_counter() - wall,
                        "cpu_seconds": time.process_time() - cpu}


def _stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "sum": 0.0, "mean": None, "p50": None, "p95": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {"count": len(values), "sum": sum(values), "mean": statistics.fmean(values),
            "p50": percentile(0.5), "p95": percentile(0.95)}


def _peak_memory() -> dict:
    """OS high-water mark; not sampled RSS and not dedicated GPU memory."""
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        try:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p,
                                                   ctypes.POINTER(Counters), ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                             ctypes.byref(counters), counters.cb):
                raise ctypes.WinError(ctypes.get_last_error())
            return {"peak_working_set_bytes": counters.PeakWorkingSetSize,
                    "working_set_bytes": counters.WorkingSetSize,
                    "peak_pagefile_bytes": counters.PeakPagefileUsage,
                    "method": "GetProcessMemoryInfo", "error": None}
        except (AttributeError, OSError) as error:
            return {"method": "GetProcessMemoryInfo", "error": str(error)}
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"peak_working_set_bytes": int(peak if sys.platform == "darwin" else peak * 1024),
                "method": "getrusage.ru_maxrss", "error": None}
    except (ImportError, OSError) as error:
        return {"method": None, "error": str(error)}


def _runtime() -> dict:
    installed = {}
    for name in ("onnxruntime", "onnxruntime-directml", "numpy", "opencv-python"):
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    result = {"python": sys.version, "platform": platform.platform(),
              "pid": os.getpid(), "logical_processors": os.cpu_count(),
              "numpy": np.__version__, "opencv": cv2.__version__, "packages": installed}
    try:
        import onnxruntime
        result.update(onnxruntime=onnxruntime.__version__,
                      available_providers=onnxruntime.get_available_providers())
    except ImportError as error:
        result.update(onnxruntime=None, available_providers=[], error=str(error))
    return result


def _outside_repository(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.is_relative_to(_REPOSITORY):
        raise ValueError(f"private benchmark outputs must be outside the repository: {path}")
    return path


def _open_video(path: str) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"cannot open video: {path}")
    return capture


def _prepare_clips(manifest: dict, samples: int) -> list[dict]:
    if manifest.get("schema") != 1 or not isinstance(manifest.get("clips"), list):
        raise ValueError("expected calibration manifest schema 1 with a clips list")
    if not manifest["clips"]:
        raise ValueError("manifest contains no clips")
    clips = []
    for number, source in enumerate(sorted(manifest["clips"],
                                           key=lambda item: (item["camera"], item["path"]))):
        path = Path(source["path"]).expanduser().resolve()
        actual_hash = _sha256(path)
        if actual_hash.lower() != str(source["sha256"]).lower():
            raise ValueError(f"source SHA256 differs from manifest: {path}")
        capture = _open_video(str(path))
        try:
            count_value = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(count_value) or count_value < 1:
                raise ValueError(f"video has no usable frame count: {path}")
            count = int(count_value)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"video has no usable source FPS: {path}")
            cadence = float(source.get("sample_fps", manifest.get("sample_fps", 1.0)))
            if not math.isfinite(cadence) or cadence <= 0:
                raise ValueError(f"sample_fps must be positive and finite: {path}")
            chosen = min(samples, count)
            indices = ([0] if chosen == 1 else
                       [index * (count - 1) // (chosen - 1) for index in range(chosen)])
            clips.append({**source, "path": str(path), "sha256": actual_hash,
                          "benchmark_clip": number, "source_fps": fps,
                          "source_frame_count": count, "sample_fps": cadence,
                          "frame_indices": indices, "backend": capture.getBackendName(),
                          "source_width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          "source_height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))})
        finally:
            capture.release()
    return clips


def _read_frame(capture: cv2.VideoCapture, index: int) -> tuple[np.ndarray, dict]:
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise ValueError(f"video decoder could not seek to frame {index}")
    ok, image = capture.read()
    if not ok or image is None:
        raise ValueError(f"video decoder could not read frame {index}")
    reported_index = capture.get(cv2.CAP_PROP_POS_FRAMES) - 1
    if not math.isfinite(reported_index) or abs(reported_index - index) > 0.5:
        raise ValueError(f"requested frame {index}, decoder reported {reported_index}")
    milliseconds = capture.get(cv2.CAP_PROP_POS_MSEC)
    return image, {"decoded_frame_index": int(round(reported_index)),
                   "decoder_timestamp_seconds": milliseconds / 1000
                   if math.isfinite(milliseconds) and milliseconds >= 0 else None}


def _low_lane(image: np.ndarray) -> np.ndarray:
    # Match capture's width cap and interpolation, never upscale smaller sources.
    if image.shape[1] > 640:
        height = max(1, round(image.shape[0] * 640 / image.shape[1]))
        image = cv2.resize(image, (640, height), interpolation=cv2.INTER_AREA)
    return image


def _predict(image: np.ndarray, detector: Detector, stages: dict) -> tuple[np.ndarray, list[dict]]:
    tensor, ratio = _timed(stages, "preprocess",
                           lambda: preprocess(image, detector.input_size))
    raw = _timed(stages, "network", lambda: detector.run(tensor))
    if raw is None:
        raise RuntimeError(detector.error or "detector returned no output")
    return raw, _timed(stages, "postprocess", lambda: [
        {"class": item["class"], "class_index": item["class_index"],
         "score": item["score"], "box": normalise_box(item["box"], image.shape)}
        for item in decode(raw, ratio, detector.input_size)])


def _bundle_array(bundle: zipfile.ZipFile, key: str, array: np.ndarray) -> None:
    with bundle.open(key + ".npy", "w", force_zip64=True) as destination:
        np.save(destination, array, allow_pickle=False)


def _summarise_run(run: dict) -> None:
    frames = run["frames"]
    run["attempted"] = len(frames)
    run["successful"] = sum(frame["error"] is None for frame in frames)
    run["errors"] = run["attempted"] - run["successful"]
    run["stage_metrics"] = {
        stage: {"wall_ms": _stats([frame["stages"][stage]["wall_seconds"] * 1000
                                   for frame in frames if stage in frame["stages"]]),
                "process_cpu_ms": _stats([frame["stages"][stage]["cpu_seconds"] * 1000
                                          for frame in frames if stage in frame["stages"]])}
        for stage in _STAGES}
    run["inference_latency_ms"] = _stats([
        frame["stages"]["network"]["wall_seconds"] * 1000
        for frame in frames if frame["error"] is None])
    run["process_cpu_seconds"] = sum(frame["stages"]["total"]["cpu_seconds"] for frame in frames)
    run["lateness_ms"] = _stats([frame["lateness_seconds"] * 1000 for frame in frames
                                 if frame["lateness_seconds"] is not None])
    run["deadline_overruns"] = sum(bool(frame.get("deadline_overrun")) for frame in frames)
    run["observed_start_intervals_seconds"] = _stats([
        right["started_seconds"] - left["started_seconds"]
        for left, right in zip(frames, frames[1:], strict=False)
        if left["benchmark_clip"] == right["benchmark_clip"]])


def _execute(args: argparse.Namespace, report: dict, manifest: dict,
             bundle: zipfile.ZipFile | None) -> None:
    clips = _prepare_clips(manifest, args.samples)
    report["clips"] = clips
    detectors = {}
    for name in dict.fromkeys(clip["model"] for clip in clips):
        # This positional-only invocation is the pre-migration baseline contract.
        detector = (Detector(name) if args.provider == "current" else
                    Detector(name, provider=args.provider))
        detectors[name] = detector
        stages = {}
        loaded = _timed(stages, "load", detector.load)
        entry = {"model": name, "path": str(detector.path), "load": stages["load"],
                 "sha256": _sha256(detector.path) if detector.path.is_file() else None,
                 "status": detector.status()}
        report["models"].append(entry)
        if not loaded:
            raise RuntimeError(detector.error or f"could not load {name}")
        entry["input_size"] = list(detector.input_size)
        session = detector.session
        entry["session_providers"] = session.get_providers() if session is not None else []
        entry["session_provider_options"] = session.get_provider_options() if session is not None else {}
        if args.provider != "current":
            expected = "DmlExecutionProvider" if args.provider == "directml" else "CPUExecutionProvider"
            if not entry["session_providers"] or entry["session_providers"][0] != expected:
                raise RuntimeError(f"requested {args.provider}, got {entry['session_providers']}")
    # Warm actual footage for every clip/model, outside measured repeats.
    for clip in clips:
        capture = _open_video(clip["path"])
        stages = {}
        try:
            image, _ = _timed(stages, "video_decode",
                              _read_frame, capture, clip["frame_indices"][0])
            image = _timed(stages, "resize", _low_lane, image)
            _predict(image, detectors[clip["model"]], stages)
            report["warmup"].append({"benchmark_clip": clip["benchmark_clip"], "stages": stages})
        finally:
            capture.release()
    epoch = time.perf_counter()
    for repeat in range(args.repeats):
        order = clips[repeat % len(clips):] + clips[:repeat % len(clips)]
        report["repeat_order"].append([clip["benchmark_clip"] for clip in order])
        cameras = {}
        captures = {}
        try:
            for clip in order:
                if clip["camera"] not in cameras:
                    cameras[clip["camera"]] = {
                        "camera": clip["camera"], "repeat": repeat, "frames": [], "video_open": [],
                        "expected": sum(len(item["frame_indices"]) for item in clips
                                        if item["camera"] == clip["camera"])}
                    report["runs"].append(cameras[clip["camera"]])
                run = cameras[clip["camera"]]
                timings = {}
                captures[clip["benchmark_clip"]] = _timed(
                    timings, "open", _open_video, clip["path"])
                run["video_open"].append({"benchmark_clip": clip["benchmark_clip"], **timings["open"]})
            repeat_start = time.perf_counter()
            for sample in range(max(len(clip["frame_indices"]) for clip in clips)):
                for clip in order:
                    if sample >= len(clip["frame_indices"]):
                        continue
                    deadline = repeat_start + sample / clip["sample_fps"] if args.paced else None
                    if deadline is not None:
                        time.sleep(max(0.0, deadline - time.perf_counter()))
                    started, cpu_started = time.perf_counter(), time.process_time()
                    index = clip["frame_indices"][sample]
                    frame = {"benchmark_clip": clip["benchmark_clip"], "sample": sample,
                             "frame_index": index, "timestamp_seconds": index / clip["source_fps"],
                             "source_epoch_seconds": float(clip["start"]) + index / clip["source_fps"],
                             "model": clip["model"], "started_seconds": started - epoch,
                             "deadline_seconds": deadline - epoch if deadline is not None else None,
                             "lateness_seconds": max(0.0, started - deadline) if deadline is not None else None,
                             "stages": {}, "predictions": [], "error": None}
                    cameras[clip["camera"]]["frames"].append(frame)
                    stages = frame["stages"]
                    image: np.ndarray | None = None
                    raw: np.ndarray | None = None
                    try:
                        image, details = _timed(stages, "video_decode", _read_frame,
                                                captures[clip["benchmark_clip"]], index)
                        frame.update(details)
                        image = _timed(stages, "resize", _low_lane, image)
                        frame["shape"] = list(image.shape)
                        frame["frame_sha256"] = hashlib.sha256(memoryview(image)).hexdigest()
                        raw, frame["predictions"] = _predict(image, detectors[clip["model"]], stages)
                    except Exception as error:
                        frame["error"] = f"{type(error).__name__}: {error}"
                    finished = time.perf_counter()
                    stages["total"] = {"wall_seconds": finished - started,
                                       "cpu_seconds": time.process_time() - cpu_started}
                    frame["finished_seconds"] = finished - epoch
                    frame["deadline_overrun"] = (finished > deadline + 1 / clip["sample_fps"]
                                                  if deadline is not None else None)
                    if (bundle is not None and repeat == 0 and frame["error"] is None
                            and image is not None and raw is not None):
                        key = f"clip{clip['benchmark_clip']:04d}_sample{sample:04d}"
                        frame["bundle_keys"] = {"frame": key + "_frame", "raw": key + "_raw"}
                        _bundle_array(bundle, key + "_frame", image)
                        _bundle_array(bundle, key + "_raw", raw)
        finally:
            for capture in captures.values():
                capture.release()
            for run in cameras.values():
                _summarise_run(run)
    for entry in report["models"]:
        entry["final_status"] = detectors[entry["model"]].status()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="schema-1 calibration manifest JSON")
    parser.add_argument("--provider", choices=("current", "cpu", "directml"), default="current",
                        help="current uses the unmodified Detector constructor (default)")
    parser.add_argument("--output", required=True, help="JSON report path outside repository")
    parser.add_argument("--samples", type=int, default=12, help="evenly spaced frames per clip (default: 12)")
    parser.add_argument("--repeats", type=int, default=3, help="measured replay repetitions (default: 3)")
    parser.add_argument("--paced", action="store_true", help="fixed manifest sample_fps cadence (default: 1 FPS)")
    parser.add_argument("--frames-output", help="optional private NPZ of repeat-zero frames and raw predictions")
    args = parser.parse_args(argv)
    if args.samples < 1 or args.repeats < 1:
        parser.error("--samples and --repeats must be positive")
    try:
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        output = _outside_repository(args.output)
        frames_output = _outside_repository(args.frames_output) if args.frames_output else None
        protected = {manifest_path}
        protected.update(Path(clip["path"]).expanduser().resolve() for clip in manifest.get("clips", []))
        if manifest.get("review_database"):
            protected.add(Path(manifest["review_database"]).expanduser().resolve())
        from tapo.detect.model import MODELS_DIR
        protected.update((MODELS_DIR / clip["model"]).resolve() for clip in manifest.get("clips", []))
        if output in protected or frames_output in protected or output == frames_output:
            raise ValueError("outputs must not overwrite the manifest, sources, models, review DB or each other")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    report = {"schema": 1, "manifest": str(manifest_path), "manifest_sha256": _sha256(manifest_path),
              "started_epoch_seconds": time.time(),
              "requested_provider": args.provider, "samples_requested": args.samples,
              "repeats_requested": args.repeats, "paced": args.paced,
              "runtime": _runtime(), "frames_output": str(frames_output) if frames_output else None,
              "clips": [], "models": [], "warmup": [], "repeat_order": [], "runs": [], "errors": [],
              "notes": ["Low lane uses the existing 640px width cap, preserving aspect ratio; 16:9 is 640x360.",
                        "network is Detector.run wall/CPU time, including provider transfers and synchronization.",
                        "Stage CPU seconds are process-wide, including native worker threads, not CPU utilization.",
                        "total includes frame hashing/metadata; stage times exclude optional NPZ writing.",
                        "Global elapsed/CPU includes source provenance, model loading, warmup, pacing and NPZ writing.",
                        "Camera process_cpu_seconds sums measured frame spans, excludes sleeps and video opening.",
                        "Seeking replay clips is not a measurement of continuous RTSP decoding.",
                        "Decoder timestamps are backend-reported; nominal timestamps use frame index/source FPS.",
                        "Percentiles use linear interpolation; failed stages are counted in stage_metrics.",
                        "Peak memory is the process lifetime OS high-water mark, not GPU VRAM.",
                        "Predictions use existing score floor/NMS; no labels are inferred or thresholds changed."]}
    started, cpu_started = time.perf_counter(), time.process_time()
    bundle = None
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if frames_output is not None:
            frames_output.parent.mkdir(parents=True, exist_ok=True)
            bundle = zipfile.ZipFile(frames_output, "w", compression=zipfile.ZIP_STORED, allowZip64=True)
        _execute(args, report, manifest, bundle)
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        if bundle is not None:
            bundle.close()
        report["elapsed_seconds"] = time.perf_counter() - started
        report["process_cpu_seconds"] = time.process_time() - cpu_started
        report["peak_memory"] = _peak_memory()
        report["attempted"] = sum(run.get("attempted", 0) for run in report["runs"])
        report["successful"] = sum(run.get("successful", 0) for run in report["runs"])
        report["frame_errors"] = sum(run.get("errors", 0) for run in report["runs"])
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{output}: {report['successful']}/{report['attempted']} frames, "
          f"{report['elapsed_seconds']:.3f}s elapsed, {report['process_cpu_seconds']:.3f}s process CPU")
    return 1 if report["errors"] or report["frame_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
