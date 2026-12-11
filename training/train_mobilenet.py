"""Train MobileNetV2 from random initialization on user-supplied images.

Expected layout: data/mobilenet/{train,val}/{empty,occupied}. Nothing is
downloaded automatically; obtain and use a dataset under terms that permit it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import callbacks

from parksight.core.detector import build_mobilenetv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/mobilenet"))
    parser.add_argument("--output", type=Path, default=Path("models/mobilenetv2.keras"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    classes = ["empty", "occupied"]
    train = tf.keras.utils.image_dataset_from_directory(
        args.data_dir / "train", class_names=classes, image_size=(96, 96),
        batch_size=args.batch_size, label_mode="int", shuffle=True, seed=42,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        args.data_dir / "val", class_names=classes, image_size=(96, 96),
        batch_size=args.batch_size, label_mode="int", shuffle=False,
    )

    def normalize(images, labels):
        return tf.cast(images, tf.float32) / 127.5 - 1.0, labels

    autotune = tf.data.AUTOTUNE
    train = train.map(normalize, num_parallel_calls=autotune).prefetch(autotune)
    validation = validation.map(normalize, num_parallel_calls=autotune).prefetch(autotune)
    model = build_mobilenetv2()
    model.fit(
        train,
        validation_data=validation,
        epochs=args.epochs,
        callbacks=[callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved MobileNetV2 trained from random initialization to {args.output}")


if __name__ == "__main__": main()
