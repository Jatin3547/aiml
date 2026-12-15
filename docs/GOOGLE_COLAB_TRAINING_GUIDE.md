# ParkSight — Google Colab GPU Training Guide

This step-by-step guide explains how to train **Custom CNN V3 (Colab)** and **MobileNetV2 V2 (Colab)** on a free Google Colab GPU and safely bring the trained models back into your local Windows ParkSight application.

---

## 1. How to open Google Colab

1. Open [https://colab.research.google.com/](https://colab.research.google.com/) in your browser and sign in with your Google account.
2. You will upload the four notebook files located in your local project folder:
   - `training/colab/01_dataset_preparation.ipynb`
   - `training/colab/02_train_custom_cnn.ipynb`
   - `training/colab/03_train_mobilenetv2.ipynb`
   - `training/colab/04_evaluate_models.ipynb`

---

## 2. How to upload the notebooks

1. In Google Colab, click **File → Upload notebook** (or choose the **Upload** tab in the welcome popup).
2. Upload all four `.ipynb` files from `training\colab\`, or upload them to a folder in your Google Drive (for example `MyDrive/ParkSight/notebooks/`) and double-click each one to open it with **Google Colaboratory**.

---

## 3. How to select a GPU runtime

1. In the open Colab notebook, click **Runtime → Change runtime type** in the top menu.
2. Set **Runtime type** to **Python 3**.
3. Set **Hardware accelerator** to **T4 GPU** (or any available free GPU).
4. Click **Save**.

> **Note:** `01_dataset_preparation.ipynb` only downloads and prepares images, so it works on either CPU or GPU. `02_train_custom_cnn.ipynb`, `03_train_mobilenetv2.ipynb`, and `04_evaluate_models.ipynb` should use a GPU runtime.

---

## 4. How to verify GPU availability

Run **Cell 1** in any notebook. It runs `nvidia-smi` and `tf.config.list_physical_devices("GPU")`:
- If a GPU is active, you will see your GPU name (for example `Tesla T4`) and `Mixed precision enabled: mixed_float16`.
- If no GPU is attached, re-check **Runtime → Change runtime type**.

---

## 5. How to mount Google Drive

Run **Cell 2** in each notebook (`drive.mount("/content/drive")`).
- Click **Connect to Google Drive** in the popup, select your Google account, and approve access.
- All prepared datasets, checkpoints, trained models, and evaluation graphs are saved under:
  `/content/drive/MyDrive/ParkSight/`

---

## 6. How to transfer existing dataset manifests and model files

Before running the Colab notebooks, run this helper command on your Windows laptop inside the project folder to bundle your local CNRPark archive, dataset metadata, and the three existing models (`empty_parking_spot_detector.keras`, `custom_cnn_v2.keras`, `mobilenetv2.keras`):

```powershell
cd "<path-to>\parking-spot-detection-cnn"
& "$env:LOCALAPPDATA\ParkSight\venv\Scripts\python.exe" training\prepare_colab_bundle.py
```

This creates `outputs\colab_upload_bundle\` (and `outputs\colab_upload_bundle.zip`) containing:
- `raw/CNRPark-Patches-150x150.zip`
- `manifests/local_cnrpark_dataset_metadata.json`
- `existing_models/empty_parking_spot_detector.keras`
- `existing_models/custom_cnn_v2.keras`
- `existing_models/mobilenetv2.keras`

Upload the contents of `outputs\colab_upload_bundle\` into `MyDrive/ParkSight/` in Google Drive so you end up with:
- `MyDrive/ParkSight/raw/CNRPark-Patches-150x150.zip`
- `MyDrive/ParkSight/manifests/local_cnrpark_dataset_metadata.json`
- `MyDrive/ParkSight/existing_models/*.keras`

*(Optional)* If you have manually labelled custom parking-space crops, place them in:
- `MyDrive/ParkSight/custom_crops/train/empty/` and `occupied/`
- `MyDrive/ParkSight/custom_crops/val/empty/` and `occupied/`
- `MyDrive/ParkSight/custom_crops/test/empty/` and `occupied/`

---

## 7. Exact notebook execution order

Run the notebooks strictly in this order:

1. **First:** `01_dataset_preparation.ipynb`
2. **Second:** `02_train_custom_cnn.ipynb`
3. **Third:** `03_train_mobilenetv2.ipynb`
4. **Fourth:** `04_evaluate_models.ipynb`

---

## 8. Which configuration to select for an initial experiment

In `01_dataset_preparation.ipynb` (**Cell 3**):
- Start with `DATASET_PRESET = "small"` for your first test run.
  - This uses your uploaded `CNRPark-Patches-150x150.zip` plus a balanced subset of `CNR-EXT-Patches-150x150.zip` (~450 MB download), verifies the full pipeline end-to-end in a few minutes, and avoids running out of free Colab disk space.
- Once your initial run works cleanly, switch to `DATASET_PRESET = "medium"` (adds balanced `PKLot` across sunny, cloudy, and rainy lots) or `"full"` (full datasets; ensure at least ~15 GB free Drive/Colab space if using `PKLot.tar.gz`).

---

## 9. How to prepare the dataset (`01_dataset_preparation.ipynb`)

1. Open `01_dataset_preparation.ipynb` and run all cells top-to-bottom (**Runtime → Run all**).
2. Confirm that **Cell 7** prints `"leakage_verified_zero_overlap": true` and lists exact `empty` and `occupied` counts for:
   - `train`
   - `val`
   - `test_historical` (your 6,413-image CNRPark Camera B 2015-07-08 benchmark)
   - `test_independent` (unseen CNR-EXT cameras 8 & 9 and, in medium/full presets, unseen PKLot lot `parking2`/`PUCPR`)
3. Check the visual preview grid in **Cell 8** to make sure crops look normal and properly oriented.

---

## 10. How to start Custom CNN V3 training (`02_train_custom_cnn.ipynb`)

1. Open `02_train_custom_cnn.ipynb` on a **GPU runtime**.
2. In **Cell 3**, keep the default recommended settings for your main run:
   - `INPUT_SIZE = 128`, `CHANNELS = 3`, `BATCH_SIZE = 32`, `EPOCHS = 40`, `OPTIMIZER_NAME = "adamw"`
   - Optional: set `RUN_ABLATION_EXPERIMENTS = True` to run short 8-epoch validation comparisons across `96x96x1`, `96x96x3`, `128x128x3`, and `160x160x3`.
3. Click **Runtime → Run all**.
4. Inspect the augmented sample grid saved by **Cell 4** to confirm that vehicles remain inside occupied crops.

---

## 11. How to start MobileNetV2 V2 training (`03_train_mobilenetv2.ipynb`)

1. Open `03_train_mobilenetv2.ipynb` on a **GPU runtime**.
2. In **Cell 3**, keep the default settings:
   - `INPUT_SIZE = 224`, `BATCH_SIZE = 32`, `PHASE1_EPOCHS = 15`, `PHASE2_EPOCHS = 15`, `FINE_TUNE_LAYERS = 40`
   - BatchNormalization layers stay frozen automatically during Phase 2 fine-tuning, and preprocessing (`Rescaling(1/127.5, -1.0)`) is embedded cleanly inside the model.
3. Click **Runtime → Run all**.

---

## 12. How to monitor training accuracy and loss

- Watch the per-epoch `loss`, `accuracy`, `val_loss`, and `val_accuracy` output printed below the training cell.
- Early stopping monitors `val_loss` and automatically restores the best weights.
- After training finishes, **Cell 7** plots and saves the accuracy and loss graphs to Google Drive (`MyDrive/ParkSight/exports/.../*.png`).

---

## 13. How to resume interrupted training

If Google Colab disconnects or times out during training:
1. Reconnect to a GPU runtime and re-run **Cells 1–3** (plus **Cell 4–5** to redefine dataset/model builders).
2. Make sure `RESUME_TRAINING = True` in **Cell 3**.
3. Run the training cell again:
   - It automatically loads `*.last.keras` and `*.state.json` from `MyDrive/ParkSight/exports/.../checkpoints/` and resumes from the last completed epoch.
   - **Important note on resuming:** Model weights and Adam/AdamW optimizer momentum states are restored from `*.last.keras`, while `ReduceLROnPlateau` patience counters restart from 0 for the remaining epochs.

---

## 14. How to evaluate all five models (`04_evaluate_models.ipynb`)

1. Open `04_evaluate_models.ipynb` on a **GPU runtime**.
2. Click **Runtime → Run all**.
3. The notebook evaluates all available models (up to all 5: Original Custom CNN, Custom CNN Improved, Existing MobileNetV2, Custom CNN V3 Colab, MobileNetV2 V2 Colab) on:
   - `manifest_test_historical.csv` (the 6,413-image CNRPark Camera B subset)
   - `manifest_test_independent.csv` (unseen cameras & unseen parking lots)
   - Subgroup slices by dataset, camera, parking lot, weather, and angle.
4. At the end, **Cell 5** creates a single download archive:
   `MyDrive/ParkSight/exports/parksight_colab_export.zip`

---

## 15. How to download trained model files

1. Open Google Drive and navigate to `MyDrive/ParkSight/exports/`.
2. Download `parksight_colab_export.zip` to your Windows laptop (for example into `Downloads\parksight_colab_export.zip`).
   - Do **not** download raw dataset image folders into Git or redistribute dataset archives without reviewing ODbL 1.0 (CNRPark) and CC BY 4.0 (PKLot) terms.

---

## 16. How to validate, import, and activate the models locally

Run the ParkSight validation and import script from PowerShell on your Windows laptop:

```powershell
cd "<path-to>\parking-spot-detection-cnn"
& "$env:LOCALAPPDATA\ParkSight\venv\Scripts\python.exe" training\validate_and_import_models.py --zip "$HOME\Downloads\parksight_colab_export.zip" --evaluate-local
```

What this script does automatically:
1. Extracts the ZIP into a temporary directory (so your existing working models are never overwritten if anything fails).
2. Verifies `.keras` loading, metadata JSON fields, input shape, class order `["empty", "occupied"]`, and zero double-preprocessing.
3. Runs inference checks on synthetic batches, `assets\parkingarea.png` (straight bays), perspective-rectified angled/trapezoid regions, and `assets\parking_crop_loop.mp4`.
4. Measures local Windows CPU inference time fairly on your laptop hardware.
5. Copies validated models (`custom_cnn_colab_v3.keras`, `mobilenetv2_colab_v2.keras`, and their `.metadata.json` / `.history.json` files) into `models\`, imports `data\model_comparison_independent.json`, and updates `data\model_comparison.json` with local CPU measurements across all installed models.

*(If you placed the files into `models\` manually instead of using `--zip`, run:)*

```powershell
.\.venv\Scripts\python.exe training\validate_and_import_models.py --validate-installed
```

---

## 17. How to start the local ParkSight application and verify performance

1. Launch ParkSight locally:

   ```powershell
   .\start_parksight.bat
   ```

2. Open the local URL shown in the terminal (for example `http://localhost:8501`).
3. Visit **Model comparison** in the sidebar to inspect:
   - Measured metrics on the local held-out CNRPark test set (with fair Windows CPU inference times).
   - Imported independent unseen-camera / unseen-lot Colab evaluation metrics.
   - Vacant-space and occupied-space precision/recall/F1, false-vacant error rates, and confusion matrices.
4. Visit **Image detection**, **Video detection**, and **Live camera** to select `Custom CNN V3 (Colab)` or `MobileNetV2 V2 (Colab)` from the **Detection model** dropdown and verify predictions using the existing mouse-based parking-space editor.
