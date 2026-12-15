"""Reusable dataset splitting, leakage checks, model builders, and metadata helpers for ParkSight Colab training."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def assign_cnrpark_split(camera: str, date_str: str, time_hhmm: str) -> str:
    """Preserve the 6,413-image Camera B 2015-07-08 test split and split Camera A by time."""
    cam = str(camera).strip().upper()
    date_clean = str(date_str).replace("-", "").strip()
    time_clean = str(time_hhmm).replace(":", "").replace(".", "").strip()[:4]
    if cam == "B" and date_clean == "20150708":
        return "test_historical"
    if cam == "A" and date_clean == "20150703":
        return "train" if time_clean < "1300" else "val"
    return "exclude"


def assign_cnrext_split(camera_id: str | int) -> str:
    """Split CNR-EXT by unseen camera IDs to prevent adjacent-frame and same-camera leakage."""
    digits = "".join(ch for ch in str(camera_id) if ch.isdigit())
    cam_num = int(digits) if digits else -1
    if cam_num in {8, 9}:
        return "test_independent"
    if cam_num == 7:
        return "val"
    if 1 <= cam_num <= 6:
        return "train"
    return "exclude"


def assign_pklot_split(parking_lot: str) -> str:
    """Split PKLot by parking lot / camera angle so test evaluates an unseen parking lot."""
    lot = str(parking_lot).strip().lower()
    if lot in {"parking2", "pucpr"}:
        return "test_independent"
    if lot in {"parking1b", "ufpr05"}:
        return "val"
    if lot in {"parking1a", "ufpr04"}:
        return "train"
    return "exclude"


def compute_image_hashes(image_bgr: np.ndarray, raw_bytes: bytes | None = None) -> tuple[str, str]:
    """Return (sha256_hex, dhash_64_hex) for exact and near-duplicate detection."""
    if raw_bytes is not None:
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
    else:
        ok, encoded = cv2.imencode(".png", image_bgr)
        sha256 = hashlib.sha256(encoded.tobytes() if ok else image_bgr.tobytes()).hexdigest()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return sha256, f"{bits:016x}"


def deduplicate_and_verify_splits(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Enforce zero SHA-256 and zero capture_group overlap across splits.
    Priority order: test_historical > test_independent > val > train.
    """
    priority = {"test_historical": 0, "test_independent": 1, "val": 2, "train": 3}
    ordered = sorted(records, key=lambda r: priority.get(r["split"], 99))

    seen_sha_by_split: dict[str, set[str]] = {k: set() for k in priority}
    groups_by_split: dict[str, set[str]] = {k: set() for k in priority}
    protected_shas: set[str] = set()
    protected_groups: set[str] = set()

    kept: list[dict[str, Any]] = []
    removed_duplicates = 0
    removed_leakage = 0

    for rec in ordered:
        split = rec["split"]
        if split not in priority:
            continue
        sha = rec["sha256"]
        group = rec["capture_group"]
        if split in {"test_historical", "test_independent"}:
            if sha in seen_sha_by_split[split]:
                removed_duplicates += 1
                continue
            seen_sha_by_split[split].add(sha)
            groups_by_split[split].add(group)
            protected_shas.add(sha)
            protected_groups.add(group)
            kept.append(rec)
        else:
            if sha in protected_shas or group in protected_groups:
                removed_leakage += 1
                continue
            if split == "val" and (sha in seen_sha_by_split["val"]):
                removed_duplicates += 1
                continue
            if split == "train" and (
                sha in seen_sha_by_split["val"]
                or sha in seen_sha_by_split["train"]
                or group in groups_by_split["val"]
            ):
                if sha in seen_sha_by_split["train"]:
                    removed_duplicates += 1
                else:
                    removed_leakage += 1
                continue
            seen_sha_by_split[split].add(sha)
            groups_by_split[split].add(group)
            kept.append(rec)

    # Assert strict disjointness across all splits
    split_names = list(priority.keys())
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            sha_overlap = seen_sha_by_split[s1] & seen_sha_by_split[s2]
            group_overlap = groups_by_split[s1] & groups_by_split[s2]
            if sha_overlap or group_overlap:
                raise AssertionError(
                    f"Leakage detected between {s1} and {s2}: {len(sha_overlap)} sha overlaps, {len(group_overlap)} group overlaps."
                )

    counts = Counter((r["split"], r["label_name"]) for r in kept)
    summary = {
        "total_kept": len(kept),
        "removed_duplicates": removed_duplicates,
        "removed_leakage": removed_leakage,
        "counts": {f"{s}/{l}": c for (s, l), c in sorted(counts.items())},
        "leakage_verified_zero_overlap": True,
    }
    return kept, summary


def extract_pklot_crop(image: np.ndarray, contour_points: list[list[float]]) -> np.ndarray:
    """Perspective-rectify a 4-point PKLot contour matching ParkSight's crop geometry."""
    pts = np.asarray(contour_points, dtype=np.float32)
    if pts.shape[0] != 4:
        x0 = max(0, int(np.floor(pts[:, 0].min())))
        y0 = max(0, int(np.floor(pts[:, 1].min())))
        x1 = min(image.shape[1], int(np.ceil(pts[:, 0].max())))
        y1 = min(image.shape[0], int(np.ceil(pts[:, 1].max())))
        return image[y0:y1, x0:x1]

    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)
    if cv2.contourArea(ordered.reshape((-1, 1, 2)), oriented=True) < 0:
        ordered = ordered[[0, 3, 2, 1]]

    top = np.linalg.norm(ordered[1] - ordered[0])
    bottom = np.linalg.norm(ordered[2] - ordered[3])
    right = np.linalg.norm(ordered[2] - ordered[1])
    left = np.linalg.norm(ordered[3] - ordered[0])
    out_w = max(8, round((top + bottom) / 2))
    out_h = max(8, round((left + right) / 2))
    target = np.asarray([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(ordered, target)
    return cv2.warpPerspective(image, transform, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def build_custom_cnn_v3(
    input_size: int = 128,
    channels: int = 3,
    dropout_rate: float = 0.35,
    l2_weight: float = 1e-4,
    embedded_preprocessing: bool = False,
):
    """Build lightweight Custom CNN V3 without pretrained backbones or Lambda layers."""
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    reg = regularizers.l2(l2_weight) if l2_weight > 0 else None
    inputs = tf.keras.Input(shape=(input_size, input_size, channels), name="parking_patch")
    x = inputs
    if embedded_preprocessing:
        x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(x)

    # Stem block
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    # Multi-scale separable blocks
    for filters, spatial_drop in ((64, 0.10), (128, 0.15), (192, 0.20)):
        x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False, depthwise_regularizer=reg, pointwise_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False, depthwise_regularizer=reg, pointwise_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=2)(x)
        if spatial_drop > 0:
            x = layers.SpatialDropout2D(spatial_drop)(x)

    x = layers.SeparableConv2D(256, 3, padding="same", use_bias=False, depthwise_regularizer=reg, pointwise_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(max(0.15, dropout_rate - 0.10))(x)
    outputs = layers.Dense(2, activation="softmax", dtype="float32", name="occupancy_probs")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="parksight_custom_cnn_colab_v3")


def build_mobilenetv2_v2(
    input_size: int = 224,
    weights: str | None = "imagenet",
    dropout_rate: float = 0.35,
    embedded_preprocessing: bool = True,
):
    """Build MobileNetV2 V2 with optional embedded Rescaling(1/127.5, -1.0) and float32 head."""
    import tensorflow as tf
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2

    inputs = tf.keras.Input(shape=(input_size, input_size, 3), name="parking_patch_rgb")
    x = inputs
    if embedded_preprocessing:
        x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(x)

    base = MobileNetV2(include_top=False, weights=weights, input_shape=(input_size, input_size, 3))
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(max(0.15, dropout_rate - 0.10))(x)
    outputs = layers.Dense(2, activation="softmax", dtype="float32", name="occupancy_probs")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="parksight_mobilenetv2_colab_v2"), base


def build_metadata_dict(
    *,
    model_name: str,
    architecture: str,
    input_height: int,
    input_width: int,
    input_channels: int,
    normalization: str,
    embedded_preprocessing: bool,
    training_dataset: str,
    dataset_split_info: dict[str, Any],
    training_configuration: dict[str, Any],
    tensorflow_version: str,
    keras_version: str,
    evaluation_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a complete metadata dictionary conforming to ParkSight's validation schema."""
    return {
        "model_name": model_name,
        "architecture": architecture,
        "input_height": int(input_height),
        "input_width": int(input_width),
        "input_channels": int(input_channels),
        "color_format": "grayscale" if int(input_channels) == 1 else "rgb",
        "input_dtype": "float32",
        "normalization": normalization,
        "class_order": ["empty", "occupied"],
        "output_format": "softmax_2",
        "embedded_preprocessing": bool(embedded_preprocessing),
        "training_dataset": training_dataset,
        "dataset_split_info": dataset_split_info,
        "training_configuration": training_configuration,
        "tensorflow_version": tensorflow_version,
        "keras_version": keras_version,
        "evaluation_metrics": evaluation_metrics or {},
        "training_date": datetime.now(timezone.utc).isoformat(),
    }


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
