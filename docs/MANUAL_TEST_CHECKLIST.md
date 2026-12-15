# ParkSight manual test checklist

Use a disposable data directory for browser testing. Example PowerShell launch:

```powershell
$env:PARKSIGHT_DATA_DIR = "$PWD\data\qa-browser"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Navigation and dashboard

- [ ] Visit Dashboard, Image Detection, Video Detection, Live Camera, Parking Configuration, Detection History, and Model Comparison. Confirm no exception or blank page.
- [ ] Refresh and switch pages repeatedly; verify no stale result is presented as a new inference.
- [ ] Dashboard model/history information matches the disposable SQLite database.

## Image detection

- [ ] Run the sample with Custom CNN (Improved), MobileNetV2 and Original Custom CNN (Legacy) when available. Verify totals and that legacy still returns 39/31/8/0.
- [ ] Enable optional per-space diagnostics, inspect a vacant and occupied ID, and compare the original crop, perspective crop, exact legacy 48×48 grayscale tensor, probabilities and MobileNetV2 output.
- [ ] Upload PNG/JPG/JPEG; use matching configuration JSON; test malformed JSON and a corrupt image.
- [ ] Test numeric fallback, zones, recommendation, processed PNG preview/download.
- [ ] Repeat detection with changed input/model/configuration and verify displayed results correspond to the current inputs.

## Mouse-based configuration

- [ ] On a small and a large image (including 3145×2343), draw multiple rectangles in both drag directions and confirm drawing is the default mode.
- [ ] Switch to Select / Edit; move a shape, drag each corner independently to make a trapezoid, resize each side, and use the rotation handle.
- [ ] Verify selection handles, IDs, undo/redo, Delete/Backspace, Escape, Delete Selected, Clear All, Ctrl/Cmd+Z, and Ctrl/Cmd+Y.
- [ ] Assign/edit IDs and zones; download v2 JSON, upload it again, save locally, and reload it.
- [ ] Load a legacy rectangle list and a wrapped `coordinates` JSON file. Confirm a file with dimensions scales only when aspect ratios match.
- [ ] Try duplicate IDs, self-intersecting polygons, zero-area shapes, and points beyond the image edge; saving/detection should be disabled with a useful error.
- [ ] Confirm displayed image scaling, border, and page offset do not change source-pixel coordinates. Repeat with a portrait image and a browser zoom level other than 100%.

## Video detection

- [ ] Run sample video at interval 3 with a 300-frame limit. Verify progress/frame/time advance and counts sum to total spaces.
- [ ] Cancel while processing. Confirm status changes to cancelled, a partial video is playable/downloadable, temporary upload is removed, and history records one result.
- [ ] Run the full sample at interval 10. Verify 10,188 frames, playable MP4 and download.
- [ ] Upload a valid MP4 plus matching JSON; test corrupt video and missing coordinates.
- [ ] Draw/adjust shapes directly on the displayed first video frame and confirm the same geometry is used for the full clip.

## Live camera

- [ ] Choose Sample video simulation, start, wait for at least three inferences, verify frame preview/counts/recommendation, then stop.
- [ ] For physical testing, test laptop webcam, USB camera, and an authorized IP URL separately. Confirm disconnect message and resource cleanup. Do not report this as passed if hardware was unavailable.

## History and comparison

- [ ] Create detections, then filter by date range, model, source and recommended zone. Verify available/occupied trends update.
- [ ] Download filtered CSV and confirm it contains only visible filtered rows.
- [ ] Inspect comparison table/charts and both confusion matrices. Confirm selected model changes the matrix.
- [ ] Check model size and inference time; understand time is average model prediction time per image for this batched CPU evaluation.
- [ ] Confirm the default model follows the latest measured vacant F1, macro F1 and accuracy, while all three choices remain available when weights exist.

## Regression commands

```powershell
.\.venv\Scripts\python.exe -m compileall -q app.py pages parksight training tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use `training/evaluate_models.py` to regenerate comparison JSON. The CNRPark data and model files are local and ignored by Git. Read the source license and attribution before obtaining or redistributing the dataset.
