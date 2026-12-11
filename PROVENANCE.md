# Publication provenance audit

## Included

The following files first appeared in the ParkSight implementation commit `8ae095b`, authored as Jatin Raj. That commit adds the dashboard and these ParkSight modules/scripts; the files are not present in the parent repository tree:

- `app.py`
- `parksight/`
- `training/train_mobilenet.py`
- `training/evaluate_models.py`
- `setup.bat` and `start_parksight.bat`
- ParkSight demo and viva documentation

These files are published as the independent ParkSight application layer. The detector uses standard image preprocessing and the empty/occupied output convention expected by the project; it does not include or embed the original network weights.

## Adapted conventions and attribution

ParkSight consumes rectangle coordinates and empty/occupied predictions in the workflow documented by Rafał Pompa's earlier project. This fresh publication has no shared Git history and does not copy its notebooks or historical source files. The lineage is credited in `README.md` and linked to the original repository.

## Excluded because redistribution rights were not established

- The original Git history and original repository files.
- All `src/*.ipynb` notebooks.
- `assets/empty_parking_spot_detector.keras` and any other model weights.
- `assets/parkingarea.png`, `assets/parking_crop_loop.mp4`, prediction images/GIFs, and other sample media.
- Original parking coordinate JSON files.
- Any local `data/`, `outputs/`, downloaded dataset, SQLite database, or virtual environment.

The inspected original repository has no explicit license file. No permission to redistribute its source, model, or media is inferred from public availability. Those files remain only in the user's original local project.

## Third-party packages and model/data sources

No third-party code or model weights are vendored. Dependencies are declared in `pyproject.toml` and installed from upstream package distributions, each under its own license. The MobileNetV2 architecture is constructed by TensorFlow/Keras with `weights=None`; the training script does not download weights or datasets. Users must review data-source and model-use terms before training or sharing any resulting model.

## License status

No software license has been selected for this new repository. This publication does not add a license to the earlier work or grant rights in excluded material.
