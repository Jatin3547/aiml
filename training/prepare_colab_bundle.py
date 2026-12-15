"""Create a clean bundle of existing local files to upload to Google Drive for Colab training."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_FILES: list[tuple[Path, str]] = [
    (Path("data/cnrpark/CNRPark-Patches-150x150.zip"), "raw/CNRPark-Patches-150x150.zip"),
    (Path("data/mobilenet/dataset_metadata.json"), "manifests/local_cnrpark_dataset_metadata.json"),
    (Path("assets/empty_parking_spot_detector.keras"), "existing_models/empty_parking_spot_detector.keras"),
    (Path("models/custom_cnn_v2.keras"), "existing_models/custom_cnn_v2.keras"),
    (Path("models/mobilenetv2.keras"), "existing_models/mobilenetv2.keras"),
]


def create_bundle(output_dir: Path, make_zip: bool = True) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    missing: list[str] = []
    for rel_src, rel_dst in DEFAULT_FILES:
        src = ROOT / rel_src
        dst = output_dir / rel_dst
        if not src.is_file():
            missing.append(str(rel_src))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel_dst)

    zip_path = None
    if make_zip and copied:
        zip_path = output_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for rel_dst in copied:
                bundle.write(output_dir / rel_dst, arcname=rel_dst)

    return {
        "bundle_dir": str(output_dir),
        "zip_path": str(zip_path) if zip_path else None,
        "copied": copied,
        "missing": missing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "colab_upload_bundle")
    parser.add_argument("--no-zip", action="store_true", help="Only populate folder without creating a .zip file")
    args = parser.parse_args()
    import json

    report = create_bundle(args.output, make_zip=not args.no_zip)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
