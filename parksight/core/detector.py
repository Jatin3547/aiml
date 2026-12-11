from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASS_NAMES = ("empty", "occupied")


class ParkingDetector:
    """CNN ROI classifier matching the original notebook preprocessing."""

    def __init__(self, model_path: Path, model_name: str = "Custom CNN") -> None:
        from keras.models import load_model

        self.model_path = model_path
        self.model_name = model_name
        self.model = load_model(model_path, compile=False)
        shape = self.model.input_shape
        self.height = int(shape[1] or 48)
        self.width = int(shape[2] or 48)
        self.channels = int(shape[3] or 1)

    def _batch(self, image: np.ndarray, rectangles: list[tuple[tuple[int, int], tuple[int, int]]]):
        batch: list[np.ndarray] = []
        valid: list[int] = []
        height, width = image.shape[:2]
        for index, ((x1, y1), (x2, y2)) in enumerate(rectangles):
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                continue
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            if self.channels == 1:
                roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            else:
                roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi = cv2.resize(roi, (self.width, self.height)).astype("float32")
            # Custom CNN was trained on [0, 1] grayscale; MobileNetV2 uses
            # the standard [-1, 1] RGB preprocessing range.
            roi = roi / 127.5 - 1.0 if self.channels == 3 else roi / 255.0
            batch.append(roi[..., None] if self.channels == 1 else roi)
            valid.append(index)
        if not batch:
            return np.empty((0, self.height, self.width, self.channels), dtype="float32"), valid
        return np.stack(batch), valid

    def predict(self, image: np.ndarray, rectangles: list[tuple[tuple[int, int], tuple[int, int]]]) -> list[dict[str, Any]]:
        batch, valid = self._batch(image, rectangles)
        results = [{"status": "invalid", "is_empty": False, "empty_probability": 0.0, "occupied_probability": 0.0} for _ in rectangles]
        if not len(valid):
            return results
        probabilities = np.asarray(self.model.predict(batch, verbose=0))
        for row, index in enumerate(valid):
            empty_probability = float(probabilities[row, 0])
            occupied_probability = float(probabilities[row, 1])
            results[index] = {
                "status": "ok",
                "is_empty": empty_probability >= occupied_probability,
                "empty_probability": empty_probability,
                "occupied_probability": occupied_probability,
            }
        return results

    def annotate_predictions(self, image: np.ndarray, rectangles: list[tuple[tuple[int, int], tuple[int, int]]], predictions: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, int], list[dict[str, Any]]]:
        output = image.copy()
        counts = {"total": len(rectangles), "available": 0, "occupied": 0, "unknown": 0}
        for number, (rectangle, prediction) in enumerate(zip(rectangles, predictions), 1):
            (x1, y1), (x2, y2) = rectangle
            if prediction["status"] != "ok":
                color, label = (0, 255, 255), f"{number}: invalid"
                counts["unknown"] += 1
            elif prediction["is_empty"]:
                color, label = (0, 255, 0), f"{number}: vacant {prediction['empty_probability']:.0%}"
                counts["available"] += 1
            else:
                color, label = (0, 0, 255), f"{number}: occupied {prediction['occupied_probability']:.0%}"
                counts["occupied"] += 1
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.putText(output, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
        cv2.rectangle(output, (0, 0), (output.shape[1], 36), (20, 20, 20), -1)
        cv2.putText(output, f"Vacant: {counts['available']}  Occupied: {counts['occupied']}  Unknown: {counts['unknown']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return output, counts, predictions

    def annotate(self, image: np.ndarray, rectangles: list[tuple[tuple[int, int], tuple[int, int]]]) -> tuple[np.ndarray, dict[str, int], list[dict[str, Any]]]:
        return self.annotate_predictions(image, rectangles, self.predict(image, rectangles))


def build_mobilenetv2(num_classes: int = 2):
    """Create the optional transfer-learning model; no weights are downloaded implicitly."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input

    # weights=None deliberately avoids downloading or redistributing pretrained
    # weights. Train the complete randomly initialized network on the supplied
    # dataset rather than freezing a random feature extractor.
    base = MobileNetV2(include_top=False, weights=None, input_shape=(96, 96, 3))
    base.trainable = True
    model = Sequential([Input((96, 96, 3)), base, GlobalAveragePooling2D(), Dense(64, activation="relu"), Dense(num_classes, activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
