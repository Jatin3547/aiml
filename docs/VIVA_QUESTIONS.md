# ParkSight viva questions

**What problem does ParkSight solve?** It estimates occupancy for configured parking bays from images, video frames and camera streams, then summarizes availability and suggests a zone.

**Does the CNN locate parking slots automatically?** No. A user draws or loads one rectangle for each bay. A separate coordinate file is needed for a different camera or image resolution.

**How does the original custom CNN work?** It receives a grayscale crop resized to 48×48 and normalized to [0,1]. Its two outputs are ordered `[empty, occupied]`.

**What changed in Custom CNN (Improved)?** It is a separately trained 96×96 grayscale CNN with separable convolutions and training-only rotation, translation, projective, zoom, lighting and shadow augmentation. It does not replace the original weights.

**Why MobileNetV2?** It is a compact transfer-learning backbone initialized from ImageNet weights. The project adds a two-class classification head, freezes the backbone first, then fine-tunes its last layers. It accepts RGB crops scaled to [-1,1].

**How was dataset leakage reduced?** Training and validation use separate capture time ranges from Camera A on one date. Testing uses Camera B on a later date. That holds the capture group out, but the small two-day subset cannot establish performance on arbitrary sites or weather.

**What were the measured comparison results?** On the 6,413-image held-out CNRPark patch set, legacy CNN accuracy/macro F1 were 0.8007/0.7394, improved CNN 0.8514/0.8119, and MobileNetV2 0.8227/0.7938. The improved CNN had the best vacant F1 (0.7258); MobileNetV2 had highest vacant recall (0.8811). The set is imbalanced, so class-specific and macro scores are important.

**Is the Custom CNN result independent?** The training provenance of the original pretrained model is unavailable, so its independence from the held-out set cannot be verified. The measured score is reported with that limitation; the notebook's old 95.38% is not reused.

**Which model is faster or smaller?** On the tested Windows CPU, Custom CNN averaged 4.79 ms per image and is 47,849,108 bytes. MobileNetV2 averaged 8.63 ms and is 9,940,595 bytes. Hardware, batching and software affect these measurements.

**How are camera and video tasks kept responsive?** Capture and video processing run on worker threads. Streamlit polls job state for previews, progress, counts and elapsed time; cancellation uses a stop event, and OpenCV resources are released in `finally` blocks.

**How are coordinates scaled?** Pointer coordinates from the displayed canvas are multiplied by source width/display width and source height/display height, then clamped to original image pixel bounds.

**How is the best zone chosen?** The system counts current empty/occupied/unknown predictions in each zone. It chooses the zone with the most available spaces; availability percentage breaks ties.

**Why SQLite?** It provides local persistence without a server. History filters and trend charts operate on records, and the selected rows can be exported to CSV.

**What does the recommendation mean?** It summarizes classifier predictions, not a guarantee that a bay is truly vacant. Lighting, overlap, camera calibration and domain shift can cause errors.

**What are the dataset terms?** The CNRPark page identifies the patch dataset as ODbL 1.0. The dataset is not checked into Git; cite the source and assess license obligations before distributing derived data.
