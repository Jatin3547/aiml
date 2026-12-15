from __future__ import annotations

import threading
import time
from pathlib import Path
import cv2
import numpy as np

from .detector import ParkingDetector
from .recommendation import recommend_zone


class LiveCameraSession:
    """Capture frames in a worker thread; Streamlit polls snapshots separately."""

    def __init__(
        self,
        source: str,
        model_path: Path,
        rectangles,
        inference_interval: int = 3,
        loop_file: bool = False,
        model_name: str = "Custom CNN",
        zones: dict | None = None,
        *,
        detector: ParkingDetector | None = None,
        show_confidence: bool = False,
    ):
        self.source = source
        self.model_path = Path(model_path)
        self.rectangles = list(rectangles)
        self.inference_interval = max(1, int(inference_interval))
        self.loop_file = loop_file
        self.model_name = model_name
        self.zones = zones
        self._detector = detector
        self.show_confidence = show_confidence
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.frame: np.ndarray | None = None
        self.counts: dict | None = None
        self.recommendation: dict | None = None
        self.status = "starting"
        self.error: str | None = None
        self.frames_read = 0
        self.inferences = 0
        self.elapsed_seconds = 0.0

    @staticmethod
    def validate_source(source: str, *, loop_file: bool = False) -> str | int:
        source = source.strip()
        if loop_file and Path(source).is_file():
            return source
        if source.isdigit():
            return int(source)
        if not source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("Use a camera index or an rtsp(s)/http(s) camera stream URL.")
        return source

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.thread = threading.Thread(target=self._run, name="parksight-camera", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        capture = None
        started = time.perf_counter()
        try:
            source = self.validate_source(self.source, loop_file=self.loop_file)
            capture = open_capture(source)
            if not capture.isOpened():
                raise RuntimeError("Camera or stream could not be opened.")
            detector = self._detector or ParkingDetector(self.model_path, self.model_name)
            prepared = neighbor_pairs = None
            with self.lock:
                self.status = "connected"
            frame_number = 0
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    if self.loop_file:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    raise RuntimeError("Camera stream disconnected or stopped returning frames.")
                frame_number += 1
                if prepared is None:
                    prepared, neighbor_pairs = detector.prepare_spaces(
                        self.rectangles, frame.shape[1], frame.shape[0]
                    )
                with self.lock:
                    self.frames_read = frame_number
                if frame_number % self.inference_interval == 0 or frame_number == 1:
                    predictions = detector.predict(
                        frame, self.rectangles, prepared=prepared, neighbor_pairs=neighbor_pairs
                    )
                    annotated, counts, predictions = detector.annotate_predictions(
                        frame,
                        self.rectangles,
                        predictions,
                        show_confidence=self.show_confidence,
                        prepared=prepared,
                    )
                    recommendation = recommend_zone(predictions, self.zones)
                    with self.lock:
                        self.frame = annotated
                        self.counts = counts
                        self.recommendation = recommendation
                        self.inferences += 1
                        self.elapsed_seconds = time.perf_counter() - started
        except Exception as error:
            with self.lock:
                self.error = str(error)
                self.status = "error"
        finally:
            if capture is not None:
                capture.release()
            with self.lock:
                if self.status != "error":
                    self.status = "stopped"
                self.elapsed_seconds = time.perf_counter() - started

    def stop(self, timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                with self.lock:
                    self.status = "stopping"

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "frame": None if self.frame is None else self.frame.copy(),
                "counts": None if self.counts is None else dict(self.counts),
                "recommendation": None if self.recommendation is None else dict(self.recommendation),
                "status": self.status,
                "error": self.error,
                "frames_read": self.frames_read,
                "inferences": self.inferences,
                "elapsed_seconds": self.elapsed_seconds,
            }


def open_capture(source: str | int):
    """Use bounded open/read timeouts for URL streams where FFmpeg supports them."""
    if isinstance(source, str) and source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        try:
            return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
            ])
        except (TypeError, cv2.error):
            return cv2.VideoCapture(source)
    return cv2.VideoCapture(source)


def capture_initial_frame(source: str, *, loop_file: bool = False) -> tuple[bytes, int, int]:
    """Open a camera or stream, grab one PNG-encoded frame and dimensions, then release it."""
    validated = LiveCameraSession.validate_source(source, loop_file=loop_file)
    capture = open_capture(validated)
    try:
        if not capture.isOpened():
            raise RuntimeError("Camera or stream could not be opened.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError("Camera or stream opened, but returned no initial frame.")
    finally:
        capture.release()
    encoded_ok, png = cv2.imencode(".png", frame)
    if not encoded_ok:
        raise RuntimeError("Captured camera frame could not be encoded as PNG.")
    height, width = frame.shape[:2]
    return png.tobytes(), int(width), int(height)
