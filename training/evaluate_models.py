"""Evaluate models on a held-out image-folder dataset."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not args.model:
        parser.error("pass at least one --model path to evaluate")
    classes = ["empty", "occupied"]
    dataset = tf.keras.utils.image_dataset_from_directory(
        args.test_dir, class_names=classes, image_size=(96, 96),
        batch_size=32, label_mode="int", shuffle=False,
    )
    images = np.concatenate([batch.numpy() for batch, _ in dataset], axis=0)
    labels = np.concatenate([batch.numpy() for _, batch in dataset], axis=0)
    for model_path in args.model:
        model = tf.keras.models.load_model(model_path, compile=False)
        shape = model.input_shape
        if isinstance(shape, list):
            raise ValueError(f"{model_path} has multiple inputs; only one-image models are supported")
        height, width, channels = (int(shape[1]), int(shape[2]), int(shape[3]))
        resized = tf.image.resize(images, (height, width))
        if channels == 1:
            prepared = tf.image.rgb_to_grayscale(resized).numpy().astype("float32") / 255.0
        elif channels == 3:
            prepared = resized.numpy().astype("float32") / 127.5 - 1.0
        else:
            raise ValueError(f"{model_path} has unsupported input channel count: {channels}")
        started = time.perf_counter()
        probabilities = model.predict(prepared, verbose=0)
        elapsed = (time.perf_counter() - started) / max(1, len(images))
        predictions = probabilities.argmax(axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average="binary", zero_division=0
        )
        report = {
            "model": str(model_path),
            "class_order": classes,
            "images": int(len(labels)),
            "accuracy": accuracy_score(labels, predictions),
            "precision_occupied": precision,
            "recall_occupied": recall,
            "f1_occupied": f1,
            "average_inference_seconds": elapsed,
            "confusion_matrix_empty_occupied": confusion_matrix(labels, predictions).tolist(),
            "size_bytes": model_path.stat().st_size,
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
