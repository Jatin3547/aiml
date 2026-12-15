# ParkSight — CNN-Based Smart Parking Space Detection

ParkSight is a Streamlit computer-vision application that classifies marked parking bays as **vacant**, **occupied**, or **uncertain/blocked** using a single production **Custom CNN** (`models/custom_cnn_colab_v3.keras`). It supports image analysis, custom video annotation with live FPS/progress tracking, continuous live-camera processing, an interactive perspective-aware bay editor, persistent SQLite occupancy history, zone recommendations, and a dedicated **Model Performance** dashboard.

> **Important scope note:** ParkSight classifies user-marked parking boundaries on fixed cameras. It does not perform automatic bay detection, and fixed coordinate configurations do not track shifting or panning cameras across frames.

---

## Problem Statement & Proposed Solution

Manual visual inspection of parking lots does not scale across multi-lane lots, varied camera heights, and changing weather or lighting. Generic single-angle classifiers also degrade when spaces are angled in camera perspective, straddled diagonally by one vehicle, or run eagerly on laptop CPUs.

ParkSight solves this with a single lightweight **Custom CNN (`128 × 128` RGB, `196,098` parameters, `928,442` bytes)** integrated into an optimized inference pipeline:

- **Single-model architecture:** Automatically validates and runs `models/custom_cnn_colab_v3.keras` via `custom_cnn_colab_v3.metadata.json` (`float32` normalization `[0, 1]` applied once, zero runtime model dropdowns). Legacy and experimental models (Original CNN, Custom CNN V2, MobileNetV1, MobileNetV2 V2) were evaluated during development only and removed from the normal user interface.
- **Interactive corner-editable parking markings:** Users draw rectangles directly on an image, the auto-extracted first frame of an uploaded video, or a captured camera frame, then drag individual corners into angled quadrilaterals, resize sides, move, or rotate shapes with undo/redo and JSON persistence.
- **Perspective transformation:** Non-axis-aligned quadrilaterals and rotated rectangles are warped via `cv2.getPerspectiveTransform` / `cv2.warpPerspective` into aligned bay patches before CNN classification.
- **Multi-space diagonal obstruction & orientation verification:** Combines 90-degree orientation verification on elongated or borderline crops (`0.35–0.50` uncertainty threshold) with neighbor-boundary contrast + border-half CNN checks so partially blocked spaces next to an occupied bay are flagged **Amber (`Uncertain / Blocked`)** and withheld from vacant recommendations.
- **Cached TFLite XNNPACK CPU acceleration:** Reuses a warmed `@st.cache_resource` TFLite `float32` CPU engine and precomputed static ROI homographies across video and live-camera frames, delivering `61.43 FPS` (benchmarked on the `380 × 452` sample loop, interval `3`, `300` frames).

---

## Application Pages & Workflows

1. **Dashboard:** Active `Custom CNN` status, input contract, recent occupancy summaries, and page navigation.
2. **Image Detection:** Bundled or custom uploaded images (`JPG`/`JPEG`/`PNG`), interactive shape marking, saved/uploaded configuration loading, optional confidence labels, green (`Vacant`) / red (`Occupied`) / amber (`Uncertain/Blocked`) outlines, zone recommendation, PNG download, and opt-in per-space tensor/crop diagnostics.
3. **Video Detection:** Custom video uploads (`MP4`/`MOV`/`AVI`/`MKV`) or sample video; automatically extracts the first frame into the interactive editor, supports saving/reusing fixed-camera coordinate JSONs across clips, processes in a background thread (`VideoJob`) with stage indicator, live counts, FPS readout, cancellation with playable partial MP4 output, and full MP4 playback/download.
4. **Live Camera:** Captures an initial frame directly from a local webcam index (`0`) or RTSP/HTTP stream URL (or uses a static calibration image / looping sample-video simulation), marks bays once, and runs continuous occupancy inference in a worker thread with clean resource release. *(Physical webcam and live RTSP hardware streams were not verified in this QA environment.)*
5. **Parking Configuration:** Six-control JavaScript canvas (`Draw Rectangle`, `Select / Edit`, `Undo`, `Redo`, `Delete Selected`, `Clear All`) supporting direct corner dragging, side resizing, rotation, movement, automatic space IDs, zone editing, version-2 JSON export, and legacy coordinate compatibility.
6. **Detection History:** SQLite-backed occupancy records with date, model, source, and zone filters, availability trend charts, and filtered CSV export. Legacy historical rows retain their original model labels.
7. **Model Performance:** Displays `Custom CNN` architecture, `15`-epoch training/validation curves, held-out Colab metrics (`11,998`-patch independent & `6,413`-patch historical splits), local CPU throughput benchmarks, dataset breakdown (`94,675` prepared patches), and the application-level regression audit (`bcdaa19`) distinguishing base CNN patch metrics from full-scene multi-space pipeline performance.

---

## Architecture

```text
Streamlit UI (app.py + pages/*.py)
  ├─ parksight.ui.common             (single-model cache, config save/load, zone table)
  ├─ parksight.ui.coordinate_canvas  (six-control interactive polygon/rectangle editor)
  ├─ parksight.core.model_registry   (Custom CNN resolution & metadata contract validation)
  ├─ parksight.core.detector         (TFLite XNNPACK CPU engine, multi-view & clean badges)
  ├─ parksight.core.geometry         (precomputed ROIs, perspective warp, border intrusion)
  ├─ parksight.core.video_job        (background video worker, stages, live FPS, cancel)
  ├─ parksight.core.video_processor  (MP4 decoding/encoding & batched ROI inference)
  ├─ parksight.core.live_camera      (initial frame capture & threaded camera stream worker)
  ├─ parksight.core.spaces           (v2 shapes, bounds/convexity checks, legacy parsing)
  ├─ parksight.core.coordinates      (source/display pointer mapping & JSON parsing)
  ├─ parksight.core.recommendation   (zone availability summary & best-zone ranking)
  └─ parksight.core.database         (SQLite persistence & filtered CSV export)
```

---

## Custom CNN Architecture, Training & Verified Results

- **Model artifact:** `models/custom_cnn_colab_v3.keras` (`928,442` bytes, `196,098` parameters)
- **Architecture:** `128 × 128 × 3` RGB input (`float32` normalized to `[0, 1]` externally, `embedded_preprocessing: false`) → `Conv2D` stem → `SeparableConv2D` blocks with BatchNorm & ReLU → Global Average Pooling → Dropout (`0.35`) → Dense `2`-class softmax (`["empty", "occupied"]`).
- **Training setup:** Trained for `15` epochs in Google Colab GPU (`AdamW`, `lr=0.001`, `weight_decay=1e-4`, `batch_size=64`, mixed precision during training, promoted to `float32` TFLite XNNPACK on local CPU) on `94,675` leakage-verified patches merged from **CNRPark**, **CNRPark+EXT**, and **PKLot** (`27,219` train empty / `28,883` train occupied; `9,784` val empty / `10,378` val occupied; duplicate SHA-256/dHash & capture-group leakage removed).

### Verified Evaluation Metrics

| Evaluation Stage / Benchmark | Scope | Result |
|---|---|---|
| **Peak Training Accuracy** | `56,102` training patches (Epoch 14) | **98.36%** |
| **Peak Validation Accuracy** | `20,162` validation patches (Epoch 13) | **96.91%** |
| **Base CNN Independent Test (Colab)** | `11,998` unseen CNR-EXT (cams 8–9) & PKLot (`parking2`/PUCPR) patches | **98.51%** (`Macro F1: 0.9851`, False vacant: `46`, False occupied: `133`) |
| **Base CNN Historical Test (Colab)** | `6,413` CNRPark Camera B patches (`2015-07-08`) | **87.24%** (`Macro F1: 0.8372`, False vacant: `492`, False occupied: `326`) |
| **Updated Local Pipeline (Historical)** | `6,413` CNRPark Camera B patches (uncertain NOT counted correct) | **87.20%** overall / **88.26%** confident (`False vacant: 445`, `Uncertain: 77`) |
| **Sample Parking Image Audit** | `39` spaces (`assets/parkingarea.png` incl. diagonal car) | **94.87%** strict / **100.00%** confident (`False vacant: 0`, `Uncertain: 2`) |
| **Sample Video Audit** | `140` space-frame observations across `10` sampled frames | **99.29%** strict / **100.00%** confident (`False vacant: 0`, `Uncertain: 1`) |
| **Sample Video Processing Speed** | `380 × 452`, `14` spaces, interval `3`, `300` frames, Windows CPU | **61.43 FPS** (`4.88s` loop; cached `VideoJob`: `5.01s`, `60.03 FPS`) |

> Note: Held-out patch metrics measure performance on those benchmark splits and do not guarantee identical accuracy in every parking lot, weather condition, or camera angle. Full evaluation JSON/CSV/PNG artifacts are stored under `data/evaluation/`.

---

## Installation & Startup (Portable Setup)

**Requirements:** Python `3.11+` (`3.11.18` verified), [`uv`](https://docs.astral.sh/uv/), and Node.js `18+` (optional, for running JS editor unit tests). Dependencies in `uv.lock` install `TensorFlow 2.21.0`, `Keras 3.15.1` (required by the saved Custom CNN serializer config), `Streamlit`, `OpenCV`, `NumPy`, `Pandas`, and `Scikit-learn`.

### Windows (`setup.bat` & `start_parksight.bat`)

To prevent OneDrive sync locks on virtual environments, `setup.bat` creates the environment outside the project folder at `%LOCALAPPDATA%\ParkSight\venv` by default (override by setting `UV_PROJECT_ENVIRONMENT` before running):

```cmd
setup.bat
start_parksight.bat
```

Then open `http://localhost:8501`. On a fresh clone, SQLite history initializes automatically under `data/parksight.sqlite3` upon the first saved detection. Set `PARKSIGHT_DATA_DIR` before launching if you want to isolate runtime data and saved configurations.

### Linux / macOS / Manual `uv`

```bash
uv venv .venv --python 3.11
uv sync --locked
.venv/bin/python -m parksight.startup
```

---

## Automated Tests

Using the configured environment on Windows:

```powershell
& "$env:LOCALAPPDATA\ParkSight\venv\Scripts\python.exe" -m compileall -q app.py pages parksight training tests
& "$env:LOCALAPPDATA\ParkSight\venv\Scripts\python.exe" -m unittest discover -s tests -v
node --test tests/test_coordinate_editor.mjs
```

---

## Project Structure

```text
parking-spot-detection-cnn/
├── app.py                          # Streamlit multi-page entrypoint
├── main.py                         # Package placeholder CLI entry
├── pyproject.toml                  # Project dependencies & Python >= 3.11 spec
├── uv.lock                         # Locked dependency graph (Keras 3.15.1, TF 2.21.0)
├── setup.bat                       # Portable Windows environment setup (uv sync --locked)
├── start_parksight.bat             # Portable Windows launcher
├── pages/                          # 7 Streamlit pages (Dashboard, Image, Video, Live, Config, History, Performance)
├── parksight/
│   ├── startup.py                  # Streamlit launcher module
│   ├── mime_compat.py              # Windows MIME registry fix for ES module components
│   ├── core/                       # Detector (TFLite CPU + multi-view), geometry, spaces, video job, DB
│   └── ui/                         # Shared helpers + six-control interactive JS/CCv2 editor
├── models/
│   ├── custom_cnn_colab_v3.keras           # Production Custom CNN weights (928,442 B)
│   ├── custom_cnn_colab_v3.metadata.json   # Verified preprocessing & input metadata contract
│   ├── custom_cnn_colab_v3.config.json     # Hyperparameter training configuration
│   └── custom_cnn_colab_v3.history.json    # 15-epoch training & validation metrics
├── data/
│   └── evaluation/                 # Non-sensitive JSON/CSV/PNG evaluation & audit reports
├── training/
│   ├── colab/                      # 01 dataset prep, 02 CNN V3, 03 MobileNetV2, 04 evaluation notebooks
│   ├── colab_common.py             # Shared Colab dataset splitting & model builder utilities
│   ├── prepare_colab_bundle.py     # Helper to stage local data/models for Google Drive
│   └── validate_and_import_models.py # Model metadata, contract & pipeline validator
├── docs/                           # Colab guide, demo script, manual checklist, test report, viva Q&A
└── tests/                          # Python unit/integration suites + Node JS editor geometry tests
```

---

## Known Limitations

- **Fixed-camera assumption:** Marked coordinates are pixel regions on stationary views; moving or handheld panning cameras are not re-tracked between frames.
- **Partial isolated intrusions:** Because `Custom CNN` is trained as a binary single-bay classifier, isolated partial vehicle intrusions covering under ~20% of a bay without an occupied adjacent neighbor may score below the `0.35` uncertainty threshold.
- **Unverified hardware in offline QA:** Physical webcam hardware and external network RTSP camera streams were not available during local verification; continuous streaming was verified via looping sample/synthetic video feeds.

---

## Datasets, Attribution & Licensing

### Training Datasets

- **CNRPark & CNRPark+EXT** — Used under the Open Data Commons Open Database License (**ODbL v1.0**; academic citation: G. Amato, F. Carrara, F. Falchi, C. Gennaro, C. Meghini, C. Vairo, *"Deep learning for decentralized parking lot occupancy detection"*, *Expert Systems with Applications*, Vol. 72, pp. 327–334, 2017, [https://cnrpark.it/](https://cnrpark.it/)). Dataset archives remain local and are not redistributed in Git.
- **PKLot** — Used under Creative Commons Attribution 4.0 International (**CC BY 4.0**; P. Almeida, L. S. Oliveira, A. Britto Jr., E. Silva Jr., A. Koerich, *"PKLot – A robust dataset for parking lot classification"*, *Expert Systems with Applications*, Vol. 42(11), pp. 4937–4949, 2015, [https://web.inf.ufpr.br/vri/databases/parking-lot-database/](https://web.inf.ufpr.br/vri/databases/parking-lot-database/)).

### Upstream Repository Attribution & Redistribution Status

ParkSight adapts coordinate conventions inspired by Rafał Pompa's earlier project (`https://github.com/RiP3rQ/parking-spot-detection-cnn`). That upstream repository does not contain an explicit open-source `LICENSE` file; therefore no redistribution permission is assumed for upstream notebooks (`src/*.ipynb`), inherited model weights (`empty_parking_spot_detector.keras`), or inherited sample images/videos (`assets/*`), and no new software license is asserted over inherited material.
