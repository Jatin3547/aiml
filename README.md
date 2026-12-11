# ParkSight

ParkSight is a local Streamlit application for classifying configured parking spaces as vacant or occupied with a user-supplied CNN model. Upload an image or video, define parking-space rectangles in pixel coordinates, and review annotated predictions, zone recommendations, and local detection history.

This release contains application and training code only. It does not include the original pretrained model, sample images or video, datasets, coordinate files, or any automatic model downloads.

## Features

- Image classification with annotated results and space-count summaries.
- Video processing with configurable inference intervals and a frame limit.
- Optional single-frame capture from a local camera or stream.
- Parking-space rectangles configured as JSON and downloadable for reuse.
- Zone recommendation based on the model's actual predictions.
- Local SQLite history with CSV export.
- MobileNetV2 training from random initialization on your own licensed image data.
- Held-out model evaluation for accuracy, occupied-space precision/recall/F1, confusion matrix, inference time, and file size.
- Windows setup and launch scripts.

## Architecture

```mermaid
flowchart LR
    U[User image, video, or camera frame] --> C[Coordinates in pixel JSON]
    U --> S[Streamlit interface]
    C --> S
    S --> D[Model adapter]
    M[User-trained .keras model] --> D
    D --> O[Annotations and counts]
    O --> Z[Zone recommendation]
    O --> H[Local SQLite history]
    T[User-provided train and validation folders] --> R[MobileNetV2 training script]
    R --> M
```

## Screenshots

No original-project screenshots, sample predictions, or demo media are included because their redistribution terms were not established. Use media you are authorized to share when preparing a local demonstration.

## Requirements and installation

- Windows, macOS, or Linux
- Python 3.11 (64-bit recommended)
- `uv` for dependency and environment setup

### Windows

From this directory, run:

```bat
setup.bat
start_parksight.bat
```

### Any platform with `uv`

```sh
uv sync
uv run streamlit run app.py
```

Streamlit prints the local URL to open in your browser. The app creates its local history database on first launch; data and generated outputs are ignored by Git.

## Model setup

No model is distributed with this repository. The dashboard remains usable without a model: you can open it, upload files, and prepare coordinate JSON. Inference controls are disabled until a supported model is available in `models/`.

### Train MobileNetV2

Obtain image data only from a source whose terms permit your intended use. Verify its license, attribution requirements, and any limits on model redistribution yourself. Keep the source dataset outside Git; `data/` is ignored.

Use this folder structure, with classes named exactly `empty` and `occupied`:

```text
data/mobilenet/
├── train/
│   ├── empty/
│   └── occupied/
└── val/
    ├── empty/
    └── occupied/
```

Keep recordings or camera sessions separated between training and validation to reduce leakage. Then train a MobileNetV2 model from random initialization (no ImageNet weights are downloaded):

```sh
uv run python training/train_mobilenet.py \
  --data-dir data/mobilenet \
  --output models/mobilenetv2.keras \
  --epochs 10
```

The model uses 96×96 RGB inputs scaled to `[-1, 1]`; output class 0 is `empty` and class 1 is `occupied`. Training quality depends on the data and is not guaranteed. No accuracy is claimed by this repository.

You may also provide a compatible Keras `.keras` or `.h5` model under `models/`. It must accept a single RGB or grayscale image input and return two probabilities ordered as `[empty, occupied]`. The app scales RGB inputs to `[-1, 1]` and grayscale inputs to `[0, 1]`.

### Evaluate a model

Prepare a separate held-out test set:

```text
data/test/
├── empty/
└── occupied/
```

Run:

```sh
uv run python training/evaluate_models.py \
  --test-dir data/test \
  --model models/mobilenetv2.keras
```

The printed metrics are computed from that test directory. Do not use training or validation images as a substitute for an independent test set.

## Coordinates and use

Each rectangle is written as `[[x1, y1], [x2, y2]]` in image or video pixel coordinates. A list of rectangles looks like:

```json
[
  [[10, 20], [100, 80]],
  [[115, 20], [205, 80]]
]
```

For zone recommendations, optionally map zone names to 1-based space numbers, for example `{"North row": [1, 2], "South row": [3]}`. Use coordinates that match the uploaded camera view and resolution.

## Limitations

- The classifier labels rectangles supplied by the user; it does not discover parking-space boundaries automatically.
- Predictions depend on the model, camera, lighting, and data used for training. Review results before relying on them.
- Video processing runs locally and may be slow for long or high-resolution files. Use the frame limit and inference interval controls.
- Live camera capture depends on the camera/stream being reachable by the computer running Streamlit.
- The app does not bundle example media, pretrained weights, or datasets. Upload your own media and configure matching coordinates.

## Provenance and attribution

The ParkSight dashboard modules, training/evaluation scripts, Windows launchers, and ParkSight documentation in this publication were independently added by Jatin Raj in the local ParkSight implementation commit (`8ae095b`). The model adapter follows the documented empty/occupied classification convention and coordinate workflow of the earlier project.

The project that preceded ParkSight was published by Rafał Pompa at [RiP3rQ/parking-spot-detection-cnn](https://github.com/RiP3rQ/parking-spot-detection-cnn). Its notebooks, source history, trained model, sample images/video, prediction outputs, and coordinate files are not included here. The inspected source repository contains no explicit license, so this publication does not claim redistribution rights for those materials. Attribution is provided as project lineage, not as a claim of ownership or permission.

This fresh repository has no project-level software license selected. Dependencies are installed from their upstream package distributions and remain subject to their own licenses. Dataset and model rights depend on the sources you choose.
