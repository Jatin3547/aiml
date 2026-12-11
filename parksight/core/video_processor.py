from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2

from .detector import ParkingDetector


def process_video(source: str | Path, output: Path, detector: ParkingDetector, rectangles, frame_interval: int = 3, max_frames: int | None = None, progress: Callable[[int, int], None] | None = None) -> dict:
    """Process a video with bounded resources and batched ROI inference."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release(); raise ValueError("Could not create the processed video output.")
    latest_predictions = None; frame_number = 0; last_counts = {"total": len(rectangles), "available": 0, "occupied": 0, "unknown": len(rectangles)}
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or (max_frames is not None and frame_number >= max_frames): break
            if latest_predictions is None or frame_number % max(1, frame_interval) == 0:
                latest_predictions = detector.predict(frame, rectangles)
            latest, last_counts, _ = detector.annotate_predictions(frame, rectangles, latest_predictions)
            writer.write(latest)
            frame_number += 1
            if progress: progress(frame_number, total)
    finally:
        capture.release(); writer.release()
    return {"frames": frame_number, "total_frames": total, **last_counts}
