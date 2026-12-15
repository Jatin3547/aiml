"""Prepare a time/camera-separated CNRPark patch dataset without redistribution."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path


def split_name(camera: str, date: str, time_hhmm: str) -> str:
    """Hold out camera B on a later date; split camera A by capture time."""
    if camera == "B" and date == "20150708":
        return "test"
    if camera == "A" and date == "20150703":
        return "train" if time_hhmm < "1300" else "val"
    return "exclude"


def prepare(archive: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    counts: Counter[tuple[str, str]] = Counter()
    selected = []
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir() or not member.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            parts = Path(member.filename).parts
            if len(parts) != 3 or parts[0] not in {"A", "B"} or parts[1] not in {"free", "busy"}:
                continue
            match = re.fullmatch(r"(\d{8})_(\d{4})_(\d+)\.(?:jpg|jpeg|png)", parts[-1], re.IGNORECASE)
            if not match:
                continue
            date, capture_time, _slot = match.groups()
            split = split_name(parts[0], date, capture_time)
            if split == "exclude":
                continue
            label = "empty" if parts[1] == "free" else "occupied"
            relative = Path(split) / label / f"{parts[0]}_{Path(parts[-1]).name}"
            # Randomized/untrusted archive paths are never used as output paths.
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe output path derived from {member.filename}")
            selected.append((member, split, label, relative))
            counts[(split, label)] += 1

        for member, _split, _label, relative in selected:
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, destination.open("wb") as target:
                target.write(source.read())

    result = {f"{split}/{label}": count for (split, label), count in sorted(counts.items())}
    metadata = {
        "source": "CNRPark-Patches-150x150.zip",
        "license": "Open Data Commons Open Database License (ODbL) v1.0",
        "source_url": "https://cnrpark.it/",
        "citation": "Amato et al., Deep learning for decentralized parking lot occupancy detection, Expert Systems with Applications 72 (2017), 327-334.",
        "split_protocol": {
            "train": "Camera A, 2015-07-03 capture times before 13:00",
            "validation": "Camera A, 2015-07-03 capture times 13:00 onward",
            "test": "Camera B, 2015-07-08, unseen camera and capture date",
            "excluded": "All other groups",
        },
        "counts": result,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "dataset_files_not_redistributed": True,
    }
    (output / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/cnrpark/CNRPark-Patches-150x150.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/mobilenet"))
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"Dataset archive is missing: {args.archive}")
    print(json.dumps(prepare(args.archive, args.output), indent=2))


if __name__ == "__main__":
    main()
