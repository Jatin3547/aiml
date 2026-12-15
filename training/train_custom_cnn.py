"""Train a robust grayscale custom CNN from the prepared, group-separated CNRPark data."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_model(input_size: int = 96) -> tf.keras.Model:
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import (BatchNormalization, Conv2D, Dense, Dropout,
                                         GlobalAveragePooling2D, Input, MaxPooling2D,
                                         SeparableConv2D)

    return Sequential([
        Input((input_size, input_size, 1)),
        Conv2D(32, 3, padding="same", use_bias=False), BatchNormalization(), tf.keras.layers.Activation("relu"),
        MaxPooling2D(),
        SeparableConv2D(64, 3, padding="same", use_bias=False), BatchNormalization(), tf.keras.layers.Activation("relu"),
        MaxPooling2D(),
        SeparableConv2D(128, 3, padding="same", use_bias=False), BatchNormalization(), tf.keras.layers.Activation("relu"),
        MaxPooling2D(),
        SeparableConv2D(160, 3, padding="same", use_bias=False), BatchNormalization(), tf.keras.layers.Activation("relu"),
        GlobalAveragePooling2D(),
        Dense(96, activation="relu"), Dropout(0.35),
        Dense(2, activation="softmax"),
    ], name="parksight_custom_cnn_v2")


def build_dataset(directory: Path, input_size: int, batch_size: int, *, training: bool, seed: int):
    images = tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=(input_size, input_size),
        color_mode="grayscale",
        batch_size=batch_size,
        label_mode="int",
        shuffle=training,
        seed=seed,
        class_names=["empty", "occupied"],
    )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    images = images.with_options(options)
    if not training:
        return images.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=1).prefetch(1)

    # These transforms are applied only to the training stream, never validation/test.
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.5, fill_mode="reflect"),
        tf.keras.layers.RandomTranslation(0.10, 0.10, fill_mode="reflect"),
        tf.keras.layers.RandomZoom((-0.18, 0.18), (-0.18, 0.18), fill_mode="reflect"),
        tf.keras.layers.RandomContrast(0.25),
        tf.keras.layers.RandomBrightness(0.18, value_range=(0.0, 1.0)),
    ], name="training_only_augmentation")

    def distort(images_batch: tf.Tensor, labels: tf.Tensor):
        images_batch = tf.cast(images_batch, tf.float32) / 255.0
        images_batch = augment(images_batch, training=True)
        batch = tf.shape(images_batch)[0]
        # Mild projective jitter simulates a changed camera angle without adding
        # black wedges. The inverse mapping coefficients follow TensorFlow's op.
        rand = lambda lo, hi: tf.random.uniform((batch,), lo, hi)
        transforms = tf.stack([
            1.0 + rand(-0.06, 0.06), rand(-0.035, 0.035), rand(-6.0, 6.0),
            rand(-0.035, 0.035), 1.0 + rand(-0.06, 0.06), rand(-6.0, 6.0),
            rand(-0.00055, 0.00055), rand(-0.00055, 0.00055),
        ], axis=1)
        projective = tf.raw_ops.ImageProjectiveTransformV3(
            images=images_batch,
            transforms=transforms,
            output_shape=tf.constant([input_size, input_size], tf.int32),
            interpolation="BILINEAR",
            fill_mode="REFLECT",
            fill_value=0.0,
        )
        use_warp = tf.random.uniform((batch, 1, 1, 1)) < 0.55
        images_batch = tf.where(use_warp, projective, images_batch)

        # Add a soft, local darkening patch to mimic common cast shadows.
        yy, xx = tf.meshgrid(tf.linspace(0.0, 1.0, input_size), tf.linspace(0.0, 1.0, input_size), indexing="ij")
        cx = tf.random.uniform((batch, 1, 1), 0.1, 0.9)
        cy = tf.random.uniform((batch, 1, 1), 0.1, 0.9)
        rx = tf.random.uniform((batch, 1, 1), 0.2, 0.65)
        ry = tf.random.uniform((batch, 1, 1), 0.2, 0.65)
        strength = tf.random.uniform((batch, 1, 1), 0.0, 0.3)
        ellipse = tf.cast(((xx[None] - cx) / rx) ** 2 + ((yy[None] - cy) / ry) ** 2 < 1.0, tf.float32)
        images_batch = tf.clip_by_value(images_batch * (1.0 - strength[..., None] * ellipse[..., None]), 0.0, 1.0)
        return images_batch, labels

    # Shuffle individual samples after directory batching; no dataset is cached in RAM.
    return (images.unbatch().shuffle(2048, seed=seed, reshuffle_each_iteration=True)
            .batch(batch_size).map(distort, num_parallel_calls=1).prefetch(1).with_options(options))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mobilenet"))
    parser.add_argument("--output", type=Path, default=Path("models/custom_cnn_v2.keras"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--input-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="replace existing model/checkpoint/metadata at the output path")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.input_size) < 1:
        parser.error("epochs, batch-size and input-size must be positive")
    checkpoint = args.output.with_name(args.output.stem + ".best.keras")
    training_metadata_path = args.output.with_suffix(".training.json")
    if not args.overwrite and any(path.exists() for path in (args.output, checkpoint, training_metadata_path)):
        parser.error("Output model/checkpoint/metadata already exists; choose a new --output path or pass --overwrite")
    train_dir, val_dir = args.data_dir / "train", args.data_dir / "val"
    for directory in (train_dir, val_dir):
        if not all((directory / label).is_dir() for label in ("empty", "occupied")):
            parser.error(f"Expected empty/ and occupied/ folders under {directory}; prepare the local CNRPark data first")
    metadata_path = args.data_dir / "dataset_metadata.json"
    metadata = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        protocol = metadata.get("split_protocol", {})
        test_group = protocol.get("test", "")
        if not test_group or "camera b" not in test_group.lower():
            parser.error("Dataset metadata does not confirm a separate held-out camera test group")

    tf.keras.utils.set_random_seed(args.seed)
    train_count = Counter(path.parent.name for path in train_dir.rglob("*") if path.is_file())
    class_counts = {label: train_count[label] for label in ("empty", "occupied")}
    if not all(class_counts.values()):
        parser.error("Training set must contain samples from both classes")
    total = sum(class_counts.values())
    class_weight = {index: total / (2.0 * class_counts[label]) for index, label in enumerate(("empty", "occupied"))}
    train = build_dataset(train_dir, args.input_size, args.batch_size, training=True, seed=args.seed)
    validation = build_dataset(val_dir, args.input_size, args.batch_size, training=False, seed=args.seed)
    validation_counts = {label: sum(1 for path in (val_dir / label).glob("*.*")) for label in ("empty", "occupied")}
    steps_per_epoch = math.ceil(total / args.batch_size)
    validation_steps = math.ceil(sum(validation_counts.values()) / args.batch_size)

    model = make_model(args.input_size)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=1, factor=0.3, min_lr=1e-6, verbose=1),
    ]
    history = model.fit(train, validation_data=validation, epochs=args.epochs,
                        steps_per_epoch=steps_per_epoch, validation_steps=validation_steps,
                        class_weight=class_weight, callbacks=callbacks, verbose=2)
    if checkpoint.is_file():
        model = tf.keras.models.load_model(checkpoint, compile=False)
    model.save(args.output)
    result = {
        "architecture": "Custom CNN v2, 96x96 grayscale, separable convolutions and global average pooling",
        "class_order": ["empty", "occupied"],
        "input_shape": [args.input_size, args.input_size, 1],
        "normalization": "float32 [0,1]",
        "training_augmentation": ["horizontal/vertical flip", "full rotation", "translation", "independent zoom", "contrast", "brightness", "projective warp", "soft local shadow"],
        "dataset_dir": str(args.data_dir),
        "train_counts": class_counts,
        "validation_counts": validation_counts,
        "test_split_protocol": metadata.get("split_protocol", {}).get("test") if metadata_path.is_file() else None,
        "class_weight": class_weight,
        "epochs_requested": args.epochs,
        "epochs_run": len(history.history.get("loss", [])),
        "best_validation_loss": min(history.history.get("val_loss", [float("nan")])),
        "best_validation_accuracy": max(history.history.get("val_accuracy", [float("nan")])),
        "model_bytes": args.output.stat().st_size,
        "python_platform": platform.platform(),
        "tensorflow": tf.__version__,
        "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
        "dataset_files_not_redistributed": True,
    }
    training_metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
