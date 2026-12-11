# ParkSight demo guide

1. Run `setup.bat`, then `start_parksight.bat`.
2. Upload an image from a camera or dataset you are permitted to use.
3. Add rectangles as pixel-coordinate JSON and download the configuration for reuse.
4. Train a model on properly licensed, locally stored data using `training/train_mobilenet.py`.
5. Place the trained `.keras` file under `models/`, then run image detection.
6. Upload a matching MP4 and coordinate JSON to demonstrate bounded video inference.
7. Show the recommendation and local detection history/CSV export.
8. Explain that model performance depends on the supplied data and has not been pre-evaluated by this publication.

No original sample media, pretrained model, or dataset is bundled. Do not add any of those files to a public repository unless you have confirmed permission.
