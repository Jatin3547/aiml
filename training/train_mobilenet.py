"""Train a MobileNetV2 transfer learner on a prepared empty/occupied dataset."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_mobilenetv2(num_classes: int = 2, weights: str | None = "imagenet"):
    """Create an ImageNet-initialized MobileNetV2 transfer-learning classifier."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input

    base = MobileNetV2(include_top=False, weights=weights, input_shape=(96, 96, 3))
    base.trainable = False
    model = Sequential([Input((96, 96, 3)), base, GlobalAveragePooling2D(), Dense(64, activation="relu"), Dense(num_classes, activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def dataset(path: Path, batch_size: int, *, shuffle: bool, seed: int):
    data = tf.keras.utils.image_dataset_from_directory(
        path, image_size=(96, 96), batch_size=batch_size, label_mode="int",
        shuffle=shuffle, seed=seed, class_names=["empty", "occupied"],
    )
    normalize = lambda images, labels: (tf.cast(images, tf.float32) / 127.5 - 1.0, labels)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return data.map(normalize, num_parallel_calls=1).with_options(options).prefetch(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mobilenet"))
    parser.add_argument("--output", type=Path, default=Path("models/mobilenetv2.keras"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fine-tune-layers", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.fine_tune_layers < 0:
        parser.error("epochs/batch-size must be positive and fine-tune-layers nonnegative")
    train_dir, val_dir = args.data_dir / "train", args.data_dir / "val"
    if not all((train_dir / label).is_dir() and (val_dir / label).is_dir() for label in ("empty", "occupied")):
        parser.error(f"Expected train/val empty and occupied folders under {args.data_dir}; run training/prepare_cnrpark.py first")
    batch = args.batch_size
    train = dataset(train_dir, batch, shuffle=True, seed=42)
    validation = dataset(val_dir, batch, shuffle=False, seed=42)
    label_counts = Counter("empty" if Path(filename).parent.name == "empty" else "occupied" for filename in tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=(1, 1), batch_size=batch, label_mode="int", shuffle=False, class_names=["empty", "occupied"],
    ).file_paths)
    total = sum(label_counts.values())
    class_weight = {0: total / (2 * label_counts["empty"]), 1: total / (2 * label_counts["occupied"])}
    model = build_mobilenetv2(weights="imagenet")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output.with_name(args.output.stem + ".best.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=1, factor=0.3, min_lr=1e-6),
    ]
    histories = {"frozen_backbone": model.fit(train, validation_data=validation, epochs=args.epochs, callbacks=callbacks, class_weight=class_weight, verbose=2).history}
    if args.fine_tune_layers:
        base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
        base.trainable = True
        for layer in base.layers[:-args.fine_tune_layers]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        histories["fine_tuning"] = model.fit(train, validation_data=validation, epochs=max(1, min(3, args.epochs)), callbacks=callbacks, class_weight=class_weight, verbose=2).history
    if checkpoint.is_file():
        model = tf.keras.models.load_model(checkpoint, compile=False)
    model.save(args.output)
    metadata = {
        "architecture": "MobileNetV2 transfer learning; ImageNet initialization",
        "input": [96, 96, 3], "class_order": ["empty", "occupied"], "preprocessing": "RGB float32 [-1,1]",
        "dataset": str(args.data_dir), "class_counts_train": dict(label_counts), "class_weight": class_weight,
        "epochs_requested": args.epochs, "fine_tune_layers": args.fine_tune_layers,
        "best_validation_loss_all_stages": min(min(stage.get("val_loss", [float("nan")])) for stage in histories.values()),
        "training_history": histories,
        "model_bytes": args.output.stat().st_size,
    }
    args.output.with_suffix(".training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
