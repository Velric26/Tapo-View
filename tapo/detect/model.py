"""Loading the detector's model, once, and saying clearly when it cannot.

`onnxruntime` is imported here rather than at module scope: the viewer, the
collector and the review screen all work without it, and a missing runtime should
mean "no detector", never "no viewer".
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import TYPE_CHECKING, Protocol

from tapo import APP_DIR
from tapo.console import log
from tapo.detect.yolox import INPUT_SIZE

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from onnxruntime import InferenceSession


class DetectionModel(Protocol):
    """The model behavior used by the runner, including injected models."""

    @property
    def name(self) -> str: ...

    @property
    def loaded(self) -> bool: ...

    @property
    def error(self) -> str: ...

    @property
    def input_size(self) -> tuple[int, int]: ...

    def load(self) -> bool: ...

    def run(self, tensor: NDArray[np.float32]) -> NDArray[np.float32] | None: ...

    def status(self) -> dict: ...


MODELS_DIR = APP_DIR / "models"
DEFAULT_MODEL = "yolox_nano.onnx"
THREADS = 2                     # leave the rest of the machine to the viewer


class ModelUnavailable(RuntimeError):
    """The detector cannot run, with a reason worth showing a person."""


class Detector:
    """One ONNX session, shared by every camera watching the same model.

    Loading and inference share a reentrant lock: concurrent lazy callers cannot
    create duplicate sessions, and DirectML never runs one session concurrently.
    The reported provider is the session's first EP, not a claim that every graph
    node runs there; unsupported nodes may still use CPU while DirectML is active.
    """

    def __init__(self, name: str = DEFAULT_MODEL, *, provider: str = "auto",
                 device_id: int = 0):
        if provider not in ("auto", "cpu", "directml"):
            raise ValueError("detect_provider must be auto, cpu or directml")
        if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
            raise ValueError("detect_gpu_device must be a non-negative integer")
        self.name = name or DEFAULT_MODEL
        self.path = MODELS_DIR / self.name
        self.session: InferenceSession | None = None
        self.input_size = INPUT_SIZE            # replaced by what the graph asks for
        self.error = ""
        self.requested_provider = provider
        self.provider = ""
        self.device_id = device_id
        self.fallback_reason = ""
        self.available_providers: list[str] = []
        self.runtime_version = ""
        self.lock = threading.RLock()
        self.inferences = 0
        self.errors = 0
        self.total_seconds = 0.0

    @property
    def loaded(self) -> bool:
        return self.session is not None

    def load(self) -> bool:
        """Open the model once. Returns False with a visible reason on failure."""
        with self.lock:
            return self._load()

    def _load(self) -> bool:
        """Load while holding the same lock used by inference."""
        if self.session is not None:
            return True
        if not self.path.is_file():
            self.error = (f"no model at {self.path} - the detector stays off. "
                          f"Put {DEFAULT_MODEL} there, or set detect_model.")
            log(f"detector: {self.error}")
            return False
        try:
            import onnxruntime
        except ImportError:
            self.error = "onnxruntime is not installed"
            log(f"detector: {self.error}")
            return False
        self.runtime_version = onnxruntime.__version__
        self.available_providers = list(onnxruntime.get_available_providers())
        self.fallback_reason = ""
        self.provider = ""
        use_dml = self.requested_provider != "cpu"
        if use_dml and "DmlExecutionProvider" not in self.available_providers:
            reason = (f"DirectML is unavailable in onnxruntime {self.runtime_version}; "
                      f"available providers: {', '.join(self.available_providers)}")
            if self.requested_provider == "directml":
                self.error = reason
                log(f"detector: {self.error}")
                return False
            self._fallback(reason)
            use_dml = False

        def open_session(directml: bool) -> InferenceSession:
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = THREADS
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            if directml:
                options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
                options.enable_mem_pattern = False
                return onnxruntime.InferenceSession(
                    str(self.path), sess_options=options,
                    providers=[("DmlExecutionProvider", {"device_id": self.device_id}),
                               "CPUExecutionProvider"])
            return onnxruntime.InferenceSession(
                str(self.path), sess_options=options, providers=["CPUExecutionProvider"])

        try:
            try:
                session = open_session(use_dml)
            except Exception as error:
                if not use_dml or self.requested_provider == "directml":
                    raise
                self._fallback(f"DirectML device {self.device_id} could not load "
                               f"{self.name}: {error}")
                session = open_session(False)
            self._sync_provider(session)
            if use_dml and self.provider != "DmlExecutionProvider":
                reason = (f"DirectML device {self.device_id} did not become active; "
                          f"onnxruntime selected {self.provider or 'no provider'}")
                if self.requested_provider == "directml":
                    self.fallback_reason = reason
                    raise ModelUnavailable(reason)
                if not self.fallback_reason:
                    self._fallback(reason)
            if self.provider not in ("DmlExecutionProvider", "CPUExecutionProvider"):
                raise ModelUnavailable(f"unexpected execution provider: {self.provider or 'none'}")
            if self.requested_provider == "cpu" and self.provider != "CPUExecutionProvider":
                raise ModelUnavailable(f"CPU requested but onnxruntime selected {self.provider}")
            if self.requested_provider == "directml":
                # ORT otherwise retries EPFail on CPU within run(), invisibly.
                session.disable_fallback()
            # The graph, not the model name, owns the input dimensions.
            shape = session.get_inputs()[0].shape
            if len(shape) == 4 and all(isinstance(dimension, int) for dimension in shape[2:4]):
                self.input_size = (int(shape[2]), int(shape[3]))
        except Exception as error:
            self.error = f"cannot load {self.name} ({self.requested_provider}): {error}"
            log(f"detector: {self.error}")
            return False
        self.session = session
        self.error = ""
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()[:16]
        log(f"detector: {self.name} loaded ({self.path.stat().st_size} bytes, sha256 {digest}...), "
            f"input {self.input_size[0]}x{self.input_size[1]} from {shape}, "
            f"provider {self.provider}, runtime {self.runtime_version}"
            + (f", device {self.device_id} (unsupported nodes may use CPU)"
               if self.provider == "DmlExecutionProvider" else ""))
        return True

    def _fallback(self, reason: str) -> None:
        self.fallback_reason = reason
        log(f"detector: {reason} - falling back to CPUExecutionProvider")

    def _sync_provider(self, session: InferenceSession) -> None:
        """Observe native ORT fallback instead of reporting the requested EP."""
        providers = session.get_providers()
        actual = providers[0] if providers else ""
        previous = self.provider
        self.provider = actual
        if (self.requested_provider == "auto" and previous == "DmlExecutionProvider"
                and actual != previous):
            self._fallback(f"DirectML device {self.device_id} stopped being active; "
                           f"onnxruntime selected {actual or 'no provider'}")

    def run(self, tensor: NDArray[np.float32]) -> NDArray[np.float32] | None:
        """One inference, timed, over a preprocessed input."""
        with self.lock:
            if self.session is None and not self._load():
                return None
            session = self.session
            if session is None:
                return None
            # Dynamic exports accept wrong sizes but return incompatible anchors.
            if tuple(tensor.shape[2:4]) != tuple(self.input_size):
                self.error = (f"input is {tuple(tensor.shape[2:4])} but {self.name} wants "
                              f"{self.input_size}")
                self.errors += 1
                log(f"detector: {self.error}")
                return None
            started = time.monotonic()
            try:
                import numpy as np
                self._sync_provider(session)
                if (self.requested_provider == "directml"
                        and self.provider != "DmlExecutionProvider"):
                    self.fallback_reason = ("strict DirectML session changed to "
                                            f"{self.provider or 'no provider'}")
                    self.session = None
                    raise ModelUnavailable(self.fallback_reason)
                try:
                    output = session.run(None, {"images": tensor})[0]
                finally:
                    self._sync_provider(session)
                if (self.requested_provider == "directml"
                        and self.provider != "DmlExecutionProvider"):
                    self.fallback_reason = ("strict DirectML inference fell back to "
                                            f"{self.provider or 'no provider'}")
                    self.session = None
                    raise ModelUnavailable(self.fallback_reason)
                if not isinstance(output, np.ndarray):
                    raise TypeError("model output must be a dense tensor")
            except Exception as error:                  # never kill a lane over this
                self.error = f"inference failed: {error}"
                self.errors += 1
                log(f"detector: {self.error}")
                return None
            self.error = ""
            self.inferences += 1
            self.total_seconds += time.monotonic() - started
            return output

    def status(self) -> dict:
        with self.lock:
            average = (self.total_seconds / self.inferences) if self.inferences else 0.0
            return {"model": self.name, "loaded": self.loaded, "error": self.error,
                    "inferences": self.inferences, "errors": self.errors,
                    "milliseconds_per_inference": round(average * 1000, 1),
                    "path": str(self.path), "requested_provider": self.requested_provider,
                    "provider": self.provider, "device_id": self.device_id,
                    "fallback_reason": self.fallback_reason,
                    "available_providers": list(self.available_providers),
                    "runtime_version": self.runtime_version}
