"""Evaluate models on the same labelled empty/occupied test folder."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parksight.core.model_registry import load_validated_metadata, metadata_path_for, model_display_name


def _resolve_preprocessing(model_path: Path, channels: int) -> tuple[bool, str]:
    if metadata_path_for(model_path).is_file():
        meta, errors = load_validated_metadata(model_path)
        if errors:
            raise ValueError(f"Invalid metadata for {model_path}: {'; '.join(errors)}")
        assert meta is not None
        return bool(meta["embedded_preprocessing"]), str(meta["normalization"])
    return False, "float32 [-1,1]" if channels == 3 else "float32 [0,1]"


def _preprocess_batch(images: tf.Tensor, channels: int, embedded: bool, normalization: str) -> tf.Tensor:
    if channels == 1:
        images = tf.image.rgb_to_grayscale(images)
    images = tf.cast(images, tf.float32)
    if embedded:
        return images
    norm = normalization.strip().lower()
    if norm in {"float32_0_1", "float32 [0,1]", "[0,1]"} or (not norm and channels == 1):
        return images / 255.0
    return images / 127.5 - 1.0


def evaluate(model_path: Path, test_dir: Path) -> dict:
    model = tf.keras.models.load_model(model_path, compile=False)
    shape = model.input_shape
    output_shape = model.output_shape
    if isinstance(shape, list) or len(shape) != 4 or shape[-1] not in (1, 3):
        raise ValueError(f"Unsupported image input shape for {model_path}: {shape}")
    if isinstance(output_shape, list) or len(output_shape) != 2 or output_shape[-1] != 2:
        raise ValueError(f"Expected two output classes for {model_path}, got {output_shape}")
    height, width, channels = int(shape[1]), int(shape[2]), int(shape[3])
    embedded, normalization = _resolve_preprocessing(model_path, channels)
    dataset = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=(height, width), batch_size=32, label_mode="int",
        shuffle=False, class_names=["empty", "occupied"],
    )
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    elapsed = 0.0
    image_count = 0
    for images, batch_labels in dataset:
        batch_inputs = _preprocess_batch(images, channels, embedded, normalization)
        started = time.perf_counter()
        probabilities = model.predict(batch_inputs, verbose=0)
        elapsed += time.perf_counter() - started
        predictions.append(np.asarray(probabilities).argmax(axis=1))
        labels.append(batch_labels.numpy())
        image_count += int(batch_labels.shape[0])
    if image_count == 0:
        raise ValueError(f"No test images found in {test_dir}; expected empty/ and occupied/ folders.")
    actual = np.concatenate(labels)
    predicted = np.concatenate(predictions)
    class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
        actual, predicted, labels=[0, 1], average=None, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(actual, predicted, average="macro", zero_division=0)
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(actual, predicted, average="weighted", zero_division=0)
    cm = confusion_matrix(actual, predicted, labels=[0, 1])
    false_occupied_count = int(cm[0, 1])
    false_vacant_count = int(cm[1, 0])
    return {
        "model": str(model_path),
        "display_name": model_display_name(model_path),
        "input_shape": shape,
        "classes": ["empty", "occupied"],
        "image_count": image_count,
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "empty_precision": float(class_precision[0]),
        "empty_recall": float(class_recall[0]),
        "empty_f1": float(class_f1[0]),
        "empty_support": int(class_support[0]),
        "occupied_precision": float(class_precision[1]),
        "occupied_recall": float(class_recall[1]),
        "occupied_f1": float(class_f1[1]),
        "occupied_support": int(class_support[1]),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "false_vacant_count": false_vacant_count,
        "false_occupied_count": false_occupied_count,
        "false_vacant_rate": float(false_vacant_count / max(1, int(class_support[1]))),
        "false_occupied_rate": float(false_occupied_count / max(1, int(class_support[0]))),
        "average_inference_seconds": float(elapsed / image_count),
        "confusion_matrix": cm.tolist(),
        "size_bytes": int(model_path.stat().st_size),
        "embedded_preprocessing": embedded,
        "normalization": normalization,
    }


def write_csv(results: list[dict], csv_path: Path) -> None:
    if not results:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows = []
    for row in results:
        flat = {k: v for k, v in row.items() if k not in {"confusion_matrix", "input_shape", "classes"}}
        flat["input_shape"] = "x".join(str(x) for x in row.get("input_shape", []) if x is not None)
        flat["classes"] = ",".join(row.get("classes", []))
        flat["confusion_matrix"] = json.dumps(row.get("confusion_matrix", []))
        flat_rows.append(flat)
    fieldnames = list(flat_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", required=True, help="Pass once per model; evaluates every model on the same held-out images.")
    parser.add_argument("--output", type=Path, help="Optional JSON file for the measured results.")
    parser.add_argument("--csv", type=Path, help="Optional CSV file for the measured results.")
    args = parser.parse_args()
    results = []
    for model_path in args.model:
        result = evaluate(model_path, args.test_dir)
        results.append(result)
        print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.csv:
        write_csv(results, args.csv)


if __name__ == "__main__":
    main()
