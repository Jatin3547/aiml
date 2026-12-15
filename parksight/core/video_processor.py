from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .detector import ParkingDetector


def process_video(
    source: str | Path,
    output: Path,
    detector: ParkingDetector,
    rectangles,
    frame_interval: int = 3,
    max_frames: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_update: Callable[[int, int, dict, np.ndarray], None] | None = None,
    *,
    show_confidence: bool = False,
    stage_callback: Callable[[str], None] | None = None,
) -> dict:
    """Process a video with bounded resources, precomputed ROIs, and batched CNN inference."""
    if frame_interval < 1:
        raise ValueError("Frame interval must be at least 1.")
    if max_frames is not None and max_frames < 1:
        raise ValueError("Maximum frames must be positive or None.")
    if stage_callback:
        stage_callback("Opening video")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video: {source}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 20.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width < 1 or height < 1:
            raise ValueError("Video does not report valid frame dimensions.")
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise ValueError("Could not create the processed video output. Check the output path and MP4 codec support.")

        if stage_callback:
            stage_callback("Preparing parking regions")
        has_prepared = hasattr(detector, "prepare_spaces")
        prepared, neighbor_pairs = detector.prepare_spaces(rectangles, width, height) if has_prepared else (None, None)

        latest_predictions = None
        frame_number = 0
        last_counts = {"total": len(rectangles), "available": 0, "occupied": 0, "unknown": len(rectangles)}
        cancelled = False
        if stage_callback:
            stage_callback("Processing frames")
        try:
            while max_frames is None or frame_number < max_frames:
                if should_stop and should_stop():
                    cancelled = True
                    break
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                ran_inference = latest_predictions is None or frame_number % frame_interval == 0
                if ran_inference:
                    if has_prepared:
                        latest_predictions = detector.predict(
                            frame, rectangles, prepared=prepared, neighbor_pairs=neighbor_pairs
                        )
                    else:
                        latest_predictions = detector.predict(frame, rectangles)
                if has_prepared:
                    annotated, last_counts, _ = detector.annotate_predictions(
                        frame,
                        rectangles,
                        latest_predictions,
                        show_confidence=show_confidence,
                        prepared=prepared,
                    )
                else:
                    annotated, last_counts, _ = detector.annotate_predictions(frame, rectangles, latest_predictions)
                writer.write(annotated)
                frame_number += 1
                if progress:
                    progress(frame_number, total)
                if on_update and (ran_inference or frame_number == 1):
                    on_update(frame_number, total, last_counts, annotated)
        finally:
            if stage_callback:
                stage_callback("Finalizing video")
            writer.release()
        if frame_number == 0:
            raise ValueError("No decodable frames were found in the video.")
    finally:
        capture.release()
    return {
        "frames": frame_number,
        "total_frames": total,
        "cancelled": cancelled,
        "predictions": latest_predictions or [],
        **last_counts,
    }
