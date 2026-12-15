# ParkSight college demonstration

## Before the demo

1. From the repository directory, run `setup.bat` once if `.venv` is missing. Then start `start_parksight.bat`.
2. The locally trained Custom CNN (Improved) and MobileNetV2 weights are local and ignored by Git; the dataset and model weights are not included in version control.
3. Confirm the correct model appears in the dropdown and use a disposable database directory if you do not want demo detections added to your regular history.

## Suggested 8–10 minute walkthrough

1. **Dashboard:** explain that ParkSight classifies predefined parking-space regions. It does not automatically detect bay boundaries.
2. **Image Detection:** choose Custom CNN (Improved), then run the sample. The legacy model reproduces 39 total, 31 available, 8 occupied; the improved model returned 39/32/7 and MobileNetV2 returned 39/33/6. These are predictions, not ground-truth accuracy.
3. **Optional prediction debugging:** expand per-space diagnostics, enable it, and select an ID. Show the original selected crop, perspective crop, legacy CNN's final 48×48 grayscale tensor, probabilities and same-space comparisons with the improved CNN and MobileNetV2.
4. **Model selector:** explain that the default follows measured vacant F1, macro F1, and accuracy. On the held-out CNRPark test set, Custom CNN (Improved) leads in accuracy (0.8514), macro F1 (0.8119), and vacant F1 (0.7258); MobileNetV2 has higher vacant recall (0.8811), so it remains available.
5. **Parking Configuration:** choose a source image and draw several rectangles. Switch to Select / Edit, move a space, drag one corner to create a perspective quadrilateral, adjust a side, and rotate the selected space. Demonstrate undo/redo, delete, clear, zone assignment, and v2 JSON download. Explain that coordinates are stored in source-image pixels and legacy rectangle/polygon JSON remains readable.
6. **Video Detection:** run a bounded sample first to show progress, frame count, elapsed time and cancellation. Then process the full sample if time permits. The tested full run took 168.4 seconds on CPU for 10,188 frames and generated an MP4 that reopened at 380×452.
7. **Video shape setup:** select the sample or upload an MP4. Configure outlines on the displayed first frame; those outlines are applied to inference frames for that clip. Show the detected-space overlays and the downloadable processed video.
8. **Live Camera:** choose Sample video simulation, start continuous processing, show preview/counts/recommendation, then stop. State clearly that this is the camera pipeline using a file; physical webcam/IP hardware was not available in QA.
9. **Detection History:** show date/model/source/zone filters, occupancy trends and filtered CSV. Use this page to discuss SQLite persistence.
10. **Model Comparison:** show all three models on the same held-out dataset, vacant/occupied metrics, confusion matrices, inference time and size. Note the occupied-heavy test set and unknown legacy training provenance.

## Results to present accurately

The CNRPark test split contains 6,413 crops from Camera B on 2015-07-08: 1,632 empty and 4,781 occupied. Legacy CNN accuracy/macro F1 were 0.8007/0.7394; improved CNN 0.8514/0.8119; MobileNetV2 0.8227/0.7938. Improved CNN has the best vacant F1 (0.7258), while MobileNetV2 has the best vacant recall (0.8811). The original CNN's training data cannot be established as independent of this test set; present that caveat. Do not claim the notebook's old 95.38% as a fresh measurement.

## If a required asset is missing

The dashboard explains when a model or sample asset is unavailable. Use a trained model that exists locally; otherwise follow the dataset/model setup in the README. The comparison evaluates every available model against `data/mobilenet/test`. For the image/video demonstration, each upload needs matching coordinates. Do not substitute coordinates from another camera or resolution.
