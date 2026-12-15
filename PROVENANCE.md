# Publication Provenance & Redistribution Audit

## Included Independent Work

This repository contains the independently developed **ParkSight** application and Colab training/evaluation pipeline authored by Jatin Raj:

- `app.py` and `pages/` (7 Streamlit pages: Dashboard, Image Detection, Video Detection, Live Camera, Parking Configuration, Detection History, Model Performance)
- `parksight/` (`core/`, `ui/`, `startup.py`, `mime_compat.py`)
- `models/custom_cnn_colab_v3.keras` along with its verified `metadata.json`, `config.json`, and `history.json` sidecars
- `data/evaluation/` (non-sensitive JSON, CSV, and PNG evaluation artifacts and pipeline regression audit)
- `training/` (Colab GPU notebooks under `training/colab/`, `colab_common.py`, model validator, and helper scripts)
- `tests/` (Python `unittest` and Node.js editor test suites)
- `docs/`, `README.md`, `setup.bat`, `start_parksight.bat`, `pyproject.toml`, `uv.lock`, `.gitignore`, `.python-version`, and `.vscode/settings.json`

## Adapted Conventions & Upstream Attribution

ParkSight consumes coordinate definitions and empty/occupied bay conventions inspired by Rafał Pompa's earlier project (`https://github.com/RiP3rQ/parking-spot-detection-cnn`). That lineage is credited in `README.md`. This publication branches solely from the clean `origin/main` root (`5088aac`) and shares **no Git commit history** with the upstream repository.

## Excluded Material (Redistribution Rights Not Established / Local-Only)

- Original upstream Git history (`upstream/main`) and upstream source files (`src/*.ipynb`, `main.py`)
- Upstream legacy weights (`assets/empty_parking_spot_detector.keras`) and experimental/superseded models (`custom_cnn_v2.keras`, `mobilenetv2.keras`, `mobilenetv2_colab_v2.keras`)
- Upstream sample parking media and coordinates (`assets/parkingarea.png`, `assets/parking_crop_loop.mp4`, `assets/parking_spot_coordinates.json`, `assets/parking_video_spot_coordinates.json`, `assets/final_output/*`)
- Raw training datasets and archives (`CNRPark`, `CNRPark+EXT`, `PKLot`), local SQLite history (`data/parksight.sqlite3`), saved private camera configurations, generated `outputs/`, and Python virtual environments

The inspected upstream repository has no explicit open-source `LICENSE` file; no permission to redistribute its source, media, or legacy weights is inferred from public availability.

## Dataset Licenses & Attribution

- **CNRPark / CNRPark+EXT:** Open Data Commons Open Database License (**ODbL v1.0**; Amato et al., *Expert Systems with Applications* 72, 2017, https://cnrpark.it/). Raw image archives are excluded from Git.
- **PKLot:** Creative Commons Attribution 4.0 International (**CC BY 4.0**; Almeida et al., *Expert Systems with Applications* 42(11), 2015, https://web.inf.ufpr.br/vri/databases/parking-lot-database/).
- Third-party Python packages are installed from upstream distributions under their respective licenses via `uv sync --locked`.
