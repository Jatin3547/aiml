# ParkSight functionality test report

**Date:** 12 December 2026
**Repository:** existing local checkout; base commit `07af1ee8fa23f63227fed7c43c9c7cd52420b549`
**Testing scope:** current Windows checkout only. No remote, Git history, FleetGuard project, original model/media, existing virtual environment, or regular SQLite history was modified.

## Current status

The 38-case feature catalog was re-evaluated against the current code and available direct evidence. Some controls that require real browser interaction are marked partial or blocked; AppTest page rendering is not described as a browser test.

| Status | Count |
|---|---:|
| PASS | 22 |
| PARTIAL | 14 |
| BLOCKED | 2 |
| NOT IMPLEMENTED | 0 |
| FAIL | 0 |

Additional automated/regression checks: **13 unit tests passed**, `compileall` passed, and all 8 app/page entry points rendered with zero AppTest exceptions. The browser helper could not reach the local Streamlit service (`127.0.0.1` returned `ERR_CONNECTION_REFUSED`), so mouse gestures, real file-picker upload/download, and repeated browser navigation remain unverified. The physical webcam and IP camera were unavailable.

## Machine and data

- Windows 10, Python 3.11, TensorFlow 2.21, Keras 3.14, Streamlit 1.68, OpenCV 4.13; TensorFlow had no GPU support on this machine.
- At inspection, 16.85 GB RAM was installed with 1.67 GB available; C: had 12.5 GB free. CPU training used batch size 2.
- Original CNN remains `assets/empty_parking_spot_detector.keras` (47,849,108 bytes); sample video 12,266,016 bytes; sample image 441,181 bytes. Existing SQLite history remained at 8 rows and 12,288 bytes. The original `.venv` remains present.
- Dataset and trained MobileNetV2 weights are local under ignored `data/` and `models/`; they are not Git content. The dataset page identifies CNRPark as ODbL 1.0; see [official CNRPark terms/source](https://cnrpark.it/). The dataset must be cited and its obligations reviewed before redistribution.

## MobileNetV2 training

The official CNRPark 150×150 patch archive (36.6 MB) was prepared locally. Split groups avoid adjacent-capture leakage: train = Camera A, 2015-07-03 before 13:00; validation = later capture times from that camera/date; test = Camera B, 2015-07-08; all other groups excluded.

| Split | Empty | Occupied | Total |
|---|---:|---:|---:|
| Train | 1,266 | 1,743 | 3,009 |
| Validation | 1,284 | 1,878 | 3,162 |
| Test | 1,632 | 4,781 | 6,413 |

MobileNetV2 used ImageNet initialization, 96×96 RGB input scaled to [-1,1], a frozen-backbone stage followed by fine-tuning of the last 10 layers, class weights, checkpointing, early stopping and learning-rate reduction. It trained for 4 frozen-stage epochs and 3 fine-tuning epochs. The real saved `models/mobilenetv2.keras` is 9,940,595 bytes. Its validation loss reached approximately 0.0088; that is a validation value, not the held-out test score. The dashboard detects and uses the local model. Training/test folders and model weights are ignored by Git.

## Measured model comparison

Both models used the same 6,413 held-out patches, class order `[empty, occupied]`, and their appropriate preprocessing. Inference time is model prediction time per image, averaged from batches of 32 on CPU; image decoding is outside the timed interval.

| Model | Accuracy | Macro P | Macro R | Macro F1 | Occupied P | Occupied R | Occupied F1 | ms/image | Size bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 0.8007 | 0.7376 | 0.7412 | 0.7394 | 0.8693 | 0.8624 | 0.8658 | 4.79 | 47,849,108 |
| MobileNetV2 | 0.8227 | 0.7779 | 0.8419 | 0.7938 | 0.9519 | 0.8028 | 0.8710 | 8.63 | 9,940,595 |

Confusion matrices (`actual rows`, `predicted columns`, class order empty/occupied): Custom CNN `[[1012,620],[658,4123]]`; MobileNetV2 `[[1438,194],[943,3838]]`. The test set is occupied-heavy, so accuracy alone is not sufficient. The original CNN training-data provenance is unavailable; independence from this test set cannot be established. These are measured subset results, not a generalization guarantee.

## End-to-end workflow evidence

- Actual sample-image AppTest inference: Custom CNN 39 total / 31 available / 8 occupied; MobileNetV2 39 / 33 / 6. Both satisfy the count invariant.
- Full sample MP4: 10,188 of 10,188 frames processed at interval 10 in 168.4 seconds. The 57,509,047-byte output reopened successfully at 380×452. The temporary output was removed after verification; the pre-existing output was untouched.
- Separate cancellation integration: stopped after 26 frames; produced a readable partial MP4, logged one isolated QA history row, and preserved counts.
- Continuous input simulation: sample video loop produced 9 frames, 4 inferences, live counts and a recommendation, then stopped with no worker error. This is simulated video input, not physical camera testing.
- Coordinate scaling unit checks covered 1000×400 displayed/source ratios and 1920×1080 and 800×600 mappings. The CCv2 mouse interaction itself could not be verified in a browser.
- SQLite persistence/count invariant and empty CSV header passed isolated unit tests. Image detections used an isolated QA data directory; regular history remains unchanged.
- `start_parksight.bat` launched successfully on port 8504 with an isolated DB. A restricted Windows MIME registry initially prevented Streamlit startup; `parksight.startup` now seeds standard MIME types before Streamlit import.

## Feature case results (original T01–T38)

| ID | Check | Status | Evidence / remaining limit |
|---|---|---|---|
| T01 | Python/runtime imports | PASS | Existing venv packages loaded. |
| T02 | Locked dependency state | PARTIAL | Streamlit minimum and lock metadata agree at >=1.49; locked release is 1.68. Offline lock regeneration could not resolve uncached ipykernel metadata across the Python matrix; no dependency installation occurred. |
| T03 | Jupyter kernel selection | PARTIAL | Venv Python kernel exists; dedicated setup kernel was not installed. |
| T04 | Setup/start scripts | PASS | Startup batch launched isolated app; setup was reviewed but not rerun. |
| T05 | Browser navigation and dashboard | BLOCKED | Browser automation could not reach local service; AppTest pages are a separate check. |
| T06 | Original CNN load/shape | PASS | Actual predictions succeed; original file size preserved. |
| T07 | Class mapping/preprocessing | PASS | CNN grayscale [0,1], MobileNet RGB [-1,1], labels [empty,occupied]. |
| T08 | Sample image inference | PASS | AppTest produced 39/31/8 for Custom CNN. |
| T09 | Confidence/error analysis | PARTIAL | Confidence is prediction confidence; scene ground truth is unavailable. |
| T10 | Overlay and count rendering | PASS | Inference result and count cards rendered in AppTest. |
| T11 | PNG/JPG/JPEG decoding | PARTIAL | PNG actual inference checked; browser-uploaded format matrix unavailable. |
| T12 | Custom image and matching coordinates | PASS | AppTest uploaded PNG and matching JSON, then actual inference returned 39/31/8/0. A real browser file dialog remains untested. |
| T13 | Corrupt image/empty coordinates | PARTIAL | Parsing/validation paths present; corrupt UI upload not exercised. |
| T14 | Processed image download | PARTIAL | Download control/result exist; actual browser download not exercised. |
| T15 | Rectangle edit/IDs/zones | PARTIAL | Canvas component and editable zone table render; mouse input not exercised. |
| T16 | JSON parse and bounds | PASS | Unit tests cover raw/wrapped JSON, malformed values and bounds. |
| T17 | Space IDs and zones | PARTIAL | One-based IDs and zone assignments render; full editor round trip awaits browser. |
| T18 | Overlap detection | PASS | Unit test covers overlapping geometry. |
| T19 | Mouse drawing/scaling | PARTIAL | Scaling math passes; actual canvas pointer gestures unavailable. |
| T20 | Complete sample video | PASS | All 10,188 frames; output reopened at 380×452. |
| T21 | Intervals/progress/elapsed | PASS | Full interval-10 job reports frames/time/progress. |
| T22 | Bad/custom video uploads | PARTIAL | Corrupt-video error unit test passes; browser upload not tested. |
| T23 | Video playback/download | PARTIAL | OpenCV verified MP4 playback; browser download not tested. |
| T24 | Video cancellation | PASS | 26-frame cancellation produced a playable partial output and cleaned resources. |
| T25 | Continuous live processing | PASS | Looping sample drove repeated inference, preview state and stop. |
| T26 | Physical webcam/USB/IP | BLOCKED | Hardware and authorized camera URL unavailable; do not claim tested. |
| T27 | Recommendation logic | PASS | Unit cases cover availability, ties, empty/unknown zones. |
| T28 | MobileNet training/model selection | PASS | Real trained model saved and both model selections inferred. |
| T29 | Dataset/saved weights | PASS | CNR subset prepared; model is actual training output, not fabricated. |
| T30 | Common held-out evaluation | PASS | Both models evaluated on the same 6,413 images. |
| T31 | Comparison dashboard | PARTIAL | Table, charts and confusion matrices render without exceptions; actual browser chart interaction not observed. |
| T32 | SQLite write/read/persistence | PASS | Isolated DB unit tests and QA records passed; original DB preserved. |
| T33 | Empty history/CSV | PASS | Empty CSV schema header verified by unit test. |
| T34 | History filters/trends/export | PARTIAL | Date/model/source/zone controls render; browser filter/download not exercised. |
| T35 | Original assets/history preservation | PASS | CNN/sample sizes, DB row count and `.venv` verified. |
| T36 | Performance measurement | PASS | Test metrics and full video timing recorded above. |
| T37 | Git/security artifact checks | PASS | Ignore rules exclude local DB, datasets, models, outputs and credentials; 30 changed/untracked text files scanned with no credential-pattern matches. |
| T38 | Regression suite | PASS | Existing regression tests plus the new shape suite passed (20 total); compileall passed. |

## New checks

| Check | Result |
|---|---|
| All seven navigation pages plus app entry | PASS: 8/8 AppTest pages, no exception. |
| Both model image workflows | PASS: actual predictions and count invariant. |
| Custom image + coordinate JSON upload | PASS in AppTest; matching sample pair returned 39/31/8/0 and rendered the PNG download control. |
| Video worker cancellation and MP4 readability | PASS. |
| Shape JSON v2 round trip and legacy rectangle JSON | PASS: source dimensions, IDs, zones and vertices preserved; legacy files still load. |
| 3145×2343 bounds and geometry validation | PASS: edge-boundary spaces accepted; out-of-bounds, self-intersecting shapes, and invalid rotated rectangles rejected. |
| Pointer coordinate mapping | PASS in unit tests for content offsets/scaling and rotated display quads; actual mouse input remains browser-unverified. |
| Geometry crop paths | PASS: axis-aligned crop exactly matches original slicing; perspective quad and polygon mask produce valid crops. |
| Updated sample image inference | PASS: 39 total, 31 available, 8 occupied, 0 unknown; invariant holds. |
| Updated video detector path | PASS: 60/10,188 frames processed at interval 3; output reopened as playable MP4; 14 predictions per frame. |
| Updated live sample simulation | PASS: 5 continuous frames / 5 inferences; 14 configured spaces; count invariant held; clean stop with no error. |
| Streamlit AppTest after shape integration | PASS: app and Parking Configuration, Image Detection, Video Detection, and Live Camera pages had zero exceptions. |
| Latest local preservation audit | PASS: original CNN/model files, sample image/video, and `.venv` remain present at their recorded sizes; SQLite history contains 11 rows, all retained. |
| Live continuous sample simulation and cleanup | PASS; physical camera remains blocked. |
| Model comparison metrics generated | PASS; metrics saved locally under ignored data. |
| New transfer-learning dataset split leakage guard | PASS: capture-group split rules unit tested. |
| Streamlit floor and lock metadata | PARTIAL: pyproject/lock agree at 1.49 and locked Streamlit is 1.68; offline uv regeneration could not resolve uncached cross-version metadata. |
| Windows MIME-registry restricted startup | PASS: startup shim and batch launch tested. |
| Browser upload/draw/download/navigation | BLOCKED: Streamlit started on 127.0.0.1:8504 and AppTest passed, but the desktop browser reported ERR_CONNECTION_TIMED_OUT for that local endpoint. |

## Known limits

- Physical cameras and IP streams were not available. Verify real hardware, stream URL timeout behavior and disconnect cleanup on the target device.
- The desktop browser could not connect to the local service at 127.0.0.1:8504 even though the server started; therefore actual canvas gestures, file dialogs, downloads, repeated navigation and chart interactions remain unverified. AppTest checks page execution only and does not simulate mouse gestures. Use the updated manual checklist in a browser that can reach the Streamlit process.
- Detection on polygon and perspective crops is implemented and exercised at the geometry/preprocessing level. No separate polygon-labeled ground-truth dataset was used to quantify whether non-rectangular ROI extraction improves classification quality.
- The original CNN's training dataset/provenance is unknown, so the shared-test comparison may not be independent for that model.
- CNRPark is a small, older, occupied-heavy capture subset; cross-site and modern camera performance is unknown.
- ParkSight classifies configured crops; it does not detect bay boundaries automatically.
- Original inherited model/notebook/media redistribution terms are not established by a top-level license in this checkout. This local development work does not grant permission to redistribute those materials.

## 12 December 2026 — compact mouse editor follow-up

The configuration interface now exposes only **Draw Rectangle**, **Select / Edit**, **Undo**, **Redo**, **Delete Selected**, and **Clear All**. Drawing is the initial mode. Selection supports whole-shape movement, independent corner edits, side resizing, and rotation. Four-corner edits are retained as perspective quadrilaterals for the existing rectification pipeline; existing polygon configurations and detection geometry remain supported. The image/video/configuration pages use the shared editor, and Live Camera provides it for sample-video and uploaded calibration-image setup.

| Verification | Result |
|---|---|
| Existing Python unit suite | PASS: 20 tests. |
| New editor geometry suite | PASS: 6 tests for drag direction, unique IDs, independent corner edit, side resizing, bounded movement, and rotation. The suite first exposed a side-resize interval bug; the implementation was corrected and all six tests then passed. |
| Streamlit AppTest | PASS: `app.py`, Parking Configuration, Image Detection, Video Detection, and Live Camera rendered with zero exceptions. |
| Browser pointer/keyboard interaction | BLOCKED: the available desktop browser cannot reach the locally started Streamlit endpoint. AppTest does not execute the component's browser-side JavaScript. Verify drawing, handles, keyboard shortcuts, JSON round-trip, and repeated interactions using the manual checklist in a reachable browser. |

The earlier measured CNN, video, model-comparison, and database results above are unchanged; this editor-only follow-up did not retrain models or alter the existing history database.

## 12 December 2026 — Custom CNN investigation

### Findings

- Inspected `src/step2_build_simple_keras_model.ipynb` and `src/step3_validate_empty_parking_spots.ipynb`. The legacy network is Conv2D(32) → Conv2D(64) → max-pooling/dropout → flatten → Dense(128) → softmax(2). The notebook's label order is `[empty, occupied]`; it trains grayscale 48×48 crops as `float32` in `[0,1]`.
- The loaded legacy model accepts `(48,48,1)` and returns two probabilities. Current ROI handling performs OpenCV BGR-to-gray, 48×48 resize, and `[0,1]` normalization, matching the notebook. For perspective spaces, the shared geometry code rectifies the quadrilateral before the same resize. No class reversal, threshold adjustment, or MobileNet preprocessing change was made.
- The perspective warp uses `BORDER_REPLICATE`, so it does not introduce black borders. A non-square rectified ROI is resized to the required square model input, just as the notebook resized its crop to 48×48; this can change aspect ratio, but it is not a mismatch between the legacy model's training and inference code. Independent aspect changes and projective jitter are included in v2 training augmentation.
- The exact original-CNN training data and training history are unavailable. The notebook describes a random stratified train/test split but does not identify the data archive; independence from CNRPark cannot be confirmed.
- CNRPark files were already locally prepared. The train/validation groups are Camera A on 2015-07-03 at separate capture times; the test set is Camera B on 2015-07-08. Windows TensorFlow 2.21 had no GPU, about 2.38 GB RAM available at inspection, and 9.11 GB free disk. No new dataset download occurred.

### Custom CNN (Improved) training

A separate 96×96 grayscale Custom CNN was trained without overwriting `assets/empty_parking_spot_detector.keras` or either MobileNetV2 file. Training-only augmentation applied rotations/flips, translations, independent zoom, contrast/brightness, mild projective warps, and soft local shadows. Batch size was 8 on CPU. Early stopping ended after 6/10 requested epochs and restored epoch 3, the lowest validation loss. Validation accuracy was 0.9813 and validation loss 0.0530; these are validation results, not test performance. The v2 model is 268,691 bytes. Training metadata is saved beside the local model; model/data files remain ignored by Git.

### Same held-out test set

All three models were evaluated on 6,413 patches (1,632 empty, 4,781 occupied), using class order `[empty, occupied]` and each model's matching preprocessing. CPU inference time is mean batched prediction time per image; timing is machine-specific.

| Model | Accuracy | Empty P / R / F1 | Occupied P / R / F1 | Macro F1 | ms/image | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Original Custom CNN (Legacy) | 0.8007 | 0.6060 / 0.6201 / 0.6130 | 0.8693 / 0.8624 / 0.8658 | 0.7394 | 4.08 | 47,849,108 |
| Custom CNN (Improved) | **0.8514** | 0.6842 / 0.7727 / **0.7258** | 0.9188 / 0.8783 / **0.8981** | **0.8119** | 4.44 | 268,691 |
| MobileNetV2 | 0.8227 | 0.6039 / **0.8811** / 0.7167 | **0.9519** / 0.8028 / 0.8710 | 0.7938 | 8.14 | 9,940,595 |

Confusion matrices (actual rows, predicted columns; empty then occupied): legacy `[[1012,620],[658,4123]]`; improved `[[1261,371],[582,4199]]`; MobileNetV2 `[[1438,194],[943,3838]]`. The legacy model labeled 620/1,632 empty crops as occupied (empty recall 0.6201). The improved model reduced that to 371; MobileNetV2 reduced it to 194. MobileNetV2 has the highest vacant recall; the improved CNN has the best accuracy, macro F1, and balanced vacant F1. The default selector follows vacant F1, then macro F1 and accuracy, selecting Custom CNN (Improved) for this measured comparison.

### Angled image spot check

The user supplied an angled image with red ROI outlines but no coordinate JSON. Four quadrilaterals were reconstructed from those visible outlines and manually labeled from the image (spaces 21, 19, and 17 vacant; space 18 occupied). This is a one-image manual spot check with approximate coordinates, not an independently curated benchmark.

| Space | Visual label | Legacy empty probability | Improved empty probability | MobileNetV2 empty probability |
|---|---|---:|---:|---:|
| 21 | Vacant | 0.6924 | 0.9924 | 0.9997 |
| 19 | Vacant | 0.0608 | 0.9883 | 1.0000 |
| 18 | Occupied | 0.0000 | 0.0000 | 0.0000 |
| 17 | Vacant | 0.3956 | 0.9953 | 0.9961 |

On these reconstructed ROIs, legacy was correct on 2/4; the improved CNN and MobileNetV2 were correct on 4/4. The original JSON is still needed to reproduce the user's exact coordinates. The unmodified legacy model again returned 39 total / 31 available / 8 occupied on the straight sample. Improved CNN returned 39/32/7; MobileNetV2 returned 39/33/6.

For a separate straight-sample spot check, all 39 crops were visually reviewed and spaces 16, 20, 24, 31, 36, and 38 were labeled occupied; the other 33 were labeled vacant. Against those manual labels, legacy scored 37/39 (94.87%), v2 38/39 (97.44%), and MobileNetV2 39/39 (100%). Confusion matrices (actual empty/occupied rows): legacy `[[31,2],[0,6]]`; v2 `[[32,1],[0,6]]`; MobileNetV2 `[[33,0],[0,6]]`. This is a small, single-image check, and a couple of cars touch adjacent configured crop edges; it is not a generalization benchmark. The expected 39/31/8 values are the legacy model's output, not the image's visually labeled ground truth.

### Diagnostics, integration, and regression

- Added a collapsed, disabled-by-default Image Detection diagnostics section with a space selector, original selected crop and outline, perspective crop, exact legacy 48×48 grayscale tensor, probability/class/confidence details, and same-space comparison for available models.
- Added `Custom CNN (Improved)`, `MobileNetV2`, and `Original Custom CNN (Legacy)` as separate choices. Updated video model labels and the comparison table/charts with vacant and occupied precision, recall, and F1. Original legacy weights remain unchanged.
- Updated held-out results in `data/model_comparison.json` (local/ignored) and README, demo, manual-test, and viva documentation.
- Regression suite: 22 Python tests and 6 editor JavaScript tests passed (28 total). This includes the 20 prior Python tests, six prior editor tests, and two new checks that assert exact grayscale CNN preprocessing and unchanged MobileNet RGB normalization.
- Streamlit AppTest: app, image, video, live camera, parking configuration, and model comparison pages rendered without exceptions. Enabling the diagnostics checkbox also completed without exceptions.
- Real v2 sample tests: image inference preserved the count invariant; a 45-frame sample-video run produced a readable MP4; a 30-frame VideoJob run completed with a playable MP4 and one correctly labeled isolated history entry; the looping sample drove four live inferences, counts, recommendation, and a clean stop. Existing isolated SQLite persistence tests passed. The regular database contains 22 rows at final inspection; it had 14 at initial inspection, and the 8 additional image rows were retained without cleanup. All automated video-job writes used an isolated QA database.
- Browser-side gestures and physical cameras were not tested. The local browser-to-Streamlit connection remains unavailable in this environment; AppTest does not execute browser pointer events.

### Remaining limitations

- The legacy model's weight provenance is unknown, so its CNRPark score may not be independent of training.
- CNRPark is an older, two-day, occupied-heavy dataset. The new model's strong validation accuracy did not transfer fully to the held-out camera/date; use the held-out results above and avoid claiming site-wide performance.
- The angled-image result uses visually reconstructed coordinates and four manual labels only. Supply the original JSON for an exact repeated test; more labeled locations and camera angles are needed before making a broader claim.
- V2 is local and ignored by Git; it is not part of the local source commit unless deliberately added under separate asset policy review.
