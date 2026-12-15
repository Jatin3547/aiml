from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .database import DetectionDatabase
from .detector import ParkingDetector
from .model_registry import model_display_name
from .recommendation import recommend_zone
from .video_processor import process_video


class VideoJob:
    def __init__(
        self,
        source: Path,
        output: Path,
        model_path: Path,
        rectangles,
        interval: int,
        max_frames: int | None,
        database: DetectionDatabase,
        source_label: str = "video",
        cleanup_source: bool = False,
        zones: dict | None = None,
        *,
        detector: ParkingDetector | None = None,
        show_confidence: bool = False,
    ):
        self.source = Path(source)
        self.output = Path(output)
        self.model_path = Path(model_path)
        self.rectangles = list(rectangles)
        self.interval = interval
        self.max_frames = max_frames
        self.database = database
        self.source_label = source_label
        self.cleanup_source = cleanup_source
        self.zones = zones
        self._detector = detector
        self.show_confidence = show_confidence
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.status = "ready"
        self.stage = "Ready"
        self.frames = 0
        self.total_frames = 0
        self.started_at: float | None = None
        self.processing_started_at: float | None = None
        self.elapsed_seconds = 0.0
        self.processing_fps = 0.0
        self.counts: dict | None = None
        self.latest_frame: np.ndarray | None = None
        self._last_preview_at: float = 0.0
        self.summary: dict | None = None
        self.error: str | None = None

    def start(self) -> None:
        if self.status != "ready":
            raise RuntimeError("Video job can only be started once.")
        self.status = "running"
        self.stage = "Opening video" if self._detector is not None else "Initializing model"
        self.started_at = time.perf_counter()
        self.thread = threading.Thread(target=self._run, name="parksight-video", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            detector = self._detector
            if detector is None:
                with self.lock:
                    self.stage = "Initializing model"
                model_name = model_display_name(self.model_path)
                detector = ParkingDetector(self.model_path, model_name)
                detector.warmup()

            def set_stage(stage: str) -> None:
                with self.lock:
                    self.stage = stage
                    if stage == "Processing frames" and self.processing_started_at is None:
                        self.processing_started_at = time.perf_counter()

            def progress(frames: int, total: int) -> None:
                now = time.perf_counter()
                with self.lock:
                    self.frames, self.total_frames = frames, total
                    self.elapsed_seconds = now - self.started_at
                    if self.processing_started_at is not None and now > self.processing_started_at:
                        self.processing_fps = frames / (now - self.processing_started_at)

            def on_update(frames: int, total: int, counts: dict, annotated: np.ndarray) -> None:
                now = time.perf_counter()
                preview = None
                if (now - self._last_preview_at) >= 0.45 or frames <= 1:
                    self._last_preview_at = now
                    ah, aw = annotated.shape[:2]
                    if aw > 800:
                        scale = 800.0 / aw
                        preview = cv2.resize(annotated, (800, max(2, int(round(ah * scale)))), interpolation=cv2.INTER_AREA)
                    else:
                        preview = annotated.copy()
                with self.lock:
                    self.frames, self.total_frames = frames, total
                    self.counts = dict(counts)
                    if preview is not None:
                        self.latest_frame = preview
                    self.elapsed_seconds = now - self.started_at
                    if self.processing_started_at is not None and now > self.processing_started_at:
                        self.processing_fps = frames / (now - self.processing_started_at)

            summary = process_video(
                self.source,
                self.output,
                detector,
                self.rectangles,
                frame_interval=self.interval,
                max_frames=self.max_frames,
                progress=progress,
                should_stop=self.stop_event.is_set,
                on_update=on_update,
                show_confidence=self.show_confidence,
                stage_callback=set_stage,
            )
            recommendation = recommend_zone(summary.get("predictions", []), self.zones)
            summary["recommendation"] = recommendation
            self.database.add(self.source_label, detector.model_name, summary, recommendation.get("zone"))
            now = time.perf_counter()
            with self.lock:
                self.summary = summary
                self.counts = {
                    "total": summary["total"],
                    "available": summary["available"],
                    "occupied": summary["occupied"],
                    "unknown": summary["unknown"],
                }
                self.frames, self.total_frames = summary["frames"], summary["total_frames"]
                if self.processing_started_at is not None and now > self.processing_started_at:
                    self.processing_fps = self.frames / (now - self.processing_started_at)
                self.status = "cancelled" if summary["cancelled"] else "complete"
                self.stage = "Cancelled" if summary["cancelled"] else "Complete"
        except Exception as error:
            self.output.unlink(missing_ok=True)
            with self.lock:
                self.error = str(error)
                self.status = "error"
                self.stage = "Error"
        finally:
            if self.cleanup_source:
                self.source.unlink(missing_ok=True)
            with self.lock:
                if self.started_at is not None:
                    self.elapsed_seconds = time.perf_counter() - self.started_at

    def stop(self, timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=timeout)

    def snapshot(self) -> dict:
        with self.lock:
            now = time.perf_counter()
            running_elapsed = (
                now - self.started_at
                if self.status == "running" and self.started_at
                else self.elapsed_seconds
            )
            fps = self.processing_fps
            if self.status == "running" and self.processing_started_at and self.frames > 0 and now > self.processing_started_at:
                fps = self.frames / (now - self.processing_started_at)
            return {
                "status": self.status,
                "stage": self.stage,
                "frames": self.frames,
                "total_frames": self.total_frames,
                "elapsed_seconds": running_elapsed,
                "processing_fps": fps,
                "counts": None if self.counts is None else dict(self.counts),
                "latest_frame": None if self.latest_frame is None else self.latest_frame.copy(),
                "summary": self.summary,
                "error": self.error,
                "output": self.output if self.output.is_file() else None,
            }
