"""Validate and safely import Google Colab trained models into local ParkSight."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parksight.core.detector import ParkingDetector
from parksight.core.model_registry import (
    discover_models,
    load_validated_metadata,
    metadata_path_for,
    model_display_name,
)
from parksight.core.recommendation import recommend_zone
from parksight.core.spaces import load_spaces, map_spaces_to_image, spaces_to_zones
from parksight.core.video_processor import process_video

COLAB_MODEL_FILENAMES = (
    "custom_cnn_colab_v3.keras",
)


def validate_single_model(model_path: Path, run_pipeline_checks: bool = True) -> dict[str, Any]:
    """Run full compatibility, preprocessing, and ParkSight inference checks on one model."""
    report: dict[str, Any] = {
        "model_path": str(model_path),
        "display_name": model_display_name(model_path),
        "valid": False,
        "checks": {},
        "errors": [],
    }
    if not model_path.is_file():
        report["errors"].append(f"Model file does not exist: {model_path}")
        return report
    report["checks"]["file_exists"] = True
    report["size_bytes"] = model_path.stat().st_size

    metadata, meta_errors = load_validated_metadata(model_path)
    if meta_errors or metadata is None:
        report["errors"].extend(meta_errors or ["Missing metadata"])
        return report
    report["checks"]["metadata_valid"] = True
    report["metadata_summary"] = {
        "model_name": metadata["model_name"],
        "input_shape": [metadata["input_height"], metadata["input_width"], metadata["input_channels"]],
        "color_format": metadata["color_format"],
        "normalization": metadata["normalization"],
        "embedded_preprocessing": metadata["embedded_preprocessing"],
        "class_order": metadata["class_order"],
    }

    try:
        detector = ParkingDetector(model_path, metadata["model_name"], metadata=metadata)
    except Exception as error:
        report["errors"].append(f"Model failed to load or match metadata: {error}")
        return report

    report["checks"]["keras_loaded"] = True
    report["checks"]["shape_matches_metadata"] = True

    # Preprocessing & normalization verification
    test_patch = np.full((64, 64, 3), 128, dtype=np.uint8)
    tensor = detector._model_input(test_patch)
    expected_shape = (metadata["input_height"], metadata["input_width"], metadata["input_channels"])
    if tuple(tensor.shape) != expected_shape or str(tensor.dtype) != "float32":
        report["errors"].append(f"Preprocessed tensor shape/dtype mismatch: {tensor.shape} {tensor.dtype} vs {expected_shape} float32")
        return report

    t_min, t_max = float(np.min(tensor)), float(np.max(tensor))
    if metadata["embedded_preprocessing"]:
        if t_max <= 1.0:
            report["errors"].append(
                f"Double-preprocessing risk: embedded_preprocessing=True but detector tensor range is [{t_min:.3f}, {t_max:.3f}]"
            )
            return report
    else:
        norm_lower = str(metadata["normalization"]).lower()
        if "[0,1]" in norm_lower or "0_1" in norm_lower:
            if t_min < -0.01 or t_max > 1.01:
                report["errors"].append(f"Expected [0,1] tensor range, got [{t_min:.3f}, {t_max:.3f}]")
                return report
        elif "[-1,1]" in norm_lower or "minus1_1" in norm_lower:
            if t_min < -1.01 or t_max > 1.01:
                report["errors"].append(f"Expected [-1,1] tensor range, got [{t_min:.3f}, {t_max:.3f}]")
                return report
    report["checks"]["preprocessing_verified"] = True

    # Synthetic batch prediction + local CPU latency benchmark
    batch = np.stack([detector._model_input(test_patch) for _ in range(16)])
    _ = detector._infer(batch[:2])  # warmup
    started = time.perf_counter()
    probs = detector._infer(batch)
    elapsed = time.perf_counter() - started
    if probs.shape != (16, 2) or not np.all(np.isfinite(probs)):
        report["errors"].append(f"Invalid prediction output shape or non-finite probabilities: {probs.shape}")
        return report
    report["checks"]["synthetic_prediction"] = True
    report["local_cpu_ms_per_patch_batch16"] = round((elapsed / 16.0) * 1000.0, 3)
    report["cpu_float32_promoted"] = bool(getattr(detector, "cpu_float32_promoted", False))

    if run_pipeline_checks:
        # 1. Straight sample image inference + counts + zone recommendation
        sample_img_path = ROOT / "assets" / "parkingarea.png"
        sample_cfg_path = ROOT / "assets" / "parking_spot_coordinates.json"
        if sample_img_path.is_file() and sample_cfg_path.is_file():
            img = cv2.imread(str(sample_img_path))
            spaces, cfg_w, cfg_h = load_spaces(sample_cfg_path)
            if cfg_w and cfg_h:
                spaces, _ = map_spaces_to_image(spaces, cfg_w, cfg_h, img.shape[1], img.shape[0])
            _annotated, counts, preds = detector.annotate(img, spaces)
            if counts["total"] != counts["available"] + counts["occupied"] + counts["unknown"] or any(p.get("status") == "invalid" for p in preds):
                report["errors"].append(f"Straight image count invariant failed: {counts}")
                return report
            rec = recommend_zone(preds, spaces_to_zones(spaces))
            report["straight_sample_counts"] = counts
            report["straight_sample_recommendation"] = rec["zone"]
            report["checks"]["straight_image_inference"] = True

            # 2. Angled / trapezoidal perspective-rectified ROI inference check
            angled_spaces = [
                {"id": "T1", "type": "quadrilateral", "points": [[120, 120], [220, 130], [205, 220], [105, 210]], "zone": "North"},
                {"id": "T2", "type": "rotated_rectangle", "points": [[240, 130], [320, 150], [300, 230], [220, 210]], "zone": "South"},
            ]
            _ang_img, ang_counts, ang_preds = detector.annotate(img, angled_spaces)
            if ang_counts["total"] != 2 or any(p.get("status") == "invalid" for p in ang_preds):
                report["errors"].append(f"Perspective quadrilateral inference failed: {ang_counts}")
                return report
            ang_rec = recommend_zone(ang_preds, spaces_to_zones(angled_spaces))
            report["perspective_roi_counts"] = ang_counts
            report["perspective_roi_recommendation"] = ang_rec["message"]
            report["checks"]["perspective_roi_inference"] = True

        # 3. Video detection smoke check (first 6 frames of sample loop video)
        sample_vid_path = ROOT / "assets" / "parking_crop_loop.mp4"
        sample_vid_cfg = ROOT / "assets" / "parking_video_spot_coordinates.json"
        if sample_vid_path.is_file() and sample_vid_cfg.is_file():
            cap = cv2.VideoCapture(str(sample_vid_path))
            ok, first_frame = cap.read()
            cap.release()
            if ok and first_frame is not None:
                v_spaces, v_w, v_h = load_spaces(sample_vid_cfg)
                if v_w and v_h:
                    v_spaces, _ = map_spaces_to_image(v_spaces, v_w, v_h, first_frame.shape[1], first_frame.shape[0])
                with tempfile.TemporaryDirectory() as tmp:
                    out_mp4 = Path(tmp) / "smoke.mp4"
                    v_summary = process_video(sample_vid_path, out_mp4, detector, v_spaces, frame_interval=3, max_frames=6)
                    if v_summary["frames"] != 6 or v_summary["total"] != v_summary["available"] + v_summary["occupied"] + v_summary["unknown"]:
                        report["errors"].append(f"Video smoke check failed: {v_summary}")
                        return report
                    report["video_smoke_counts"] = {k: v_summary[k] for k in ("frames", "total", "available", "occupied", "unknown")}
                    report["checks"]["video_smoke_inference"] = True

    report["valid"] = True
    return report


def verify_invalid_model_rejection() -> bool:
    """Confirm that missing/corrupt metadata prevents the production model from being exposed."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        (tmp_root / "models").mkdir(parents=True)
        (tmp_root / "models" / "custom_cnn_colab_v3.keras").write_bytes(b"invalid")
        available, issues = discover_models(tmp_root)
        return "Custom CNN" not in available and "Custom CNN" in issues


def import_from_directory(source_dir: Path, *, evaluate_local: bool = False) -> dict[str, Any]:
    """Validate Colab artifacts in source_dir before copying them into models/ and data/."""
    models_dir = ROOT / "models"
    data_dir = ROOT / "data"
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    candidate_models: list[Path] = []
    for filename in COLAB_MODEL_FILENAMES:
        direct = source_dir / filename
        nested = source_dir / "models" / filename
        if direct.is_file():
            candidate_models.append(direct)
        elif nested.is_file():
            candidate_models.append(nested)
        else:
            for found in source_dir.rglob(filename):
                candidate_models.append(found)
                break

    if not candidate_models:
        raise FileNotFoundError(f"No Colab model files ({', '.join(COLAB_MODEL_FILENAMES)}) found in {source_dir}")

    reports: list[dict[str, Any]] = []
    imported: list[str] = []
    rejected: list[str] = []

    for candidate in candidate_models:
        rep = validate_single_model(candidate, run_pipeline_checks=True)
        reports.append(rep)
        if rep["valid"]:
            target_model = models_dir / candidate.name
            target_meta = metadata_path_for(target_model)
            src_meta = metadata_path_for(candidate)
            shutil.copy2(candidate, target_model)
            shutil.copy2(src_meta, target_meta)
            # Also copy optional history/config json if present
            for suffix in (".history.json", ".config.json", ".training.json"):
                extra = candidate.with_suffix(suffix)
                if extra.is_file():
                    shutil.copy2(extra, target_model.with_suffix(suffix))
            imported.append(candidate.name)
        else:
            rejected.append(candidate.name)

    # Optionally import independent evaluation JSON if provided in bundle
    for eval_name in ("evaluation_results_independent.json", "model_comparison_independent.json"):
        matches = list(source_dir.rglob(eval_name))
        if matches and imported:
            shutil.copy2(matches[0], data_dir / "model_comparison_independent.json")
            break

    local_eval_path = None
    if evaluate_local and imported and (data_dir / "mobilenet" / "test").is_dir():
        from training.evaluate_models import evaluate, write_csv

        available, _ = discover_models(ROOT)
        results = [evaluate(path, data_dir / "mobilenet" / "test") for path in available.values()]
        local_eval_path = data_dir / "model_comparison.json"
        local_eval_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        write_csv(results, data_dir / "model_comparison.csv")

    return {
        "invalid_model_rejection_verified": verify_invalid_model_rejection(),
        "imported": imported,
        "rejected": rejected,
        "reports": reports,
        "local_comparison_updated": str(local_eval_path) if local_eval_path else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="Downloaded Colab export ZIP file")
    parser.add_argument("--source-dir", type=Path, help="Folder containing downloaded Colab models and metadata")
    parser.add_argument("--validate-installed", action="store_true", help="Validate Colab models already placed in models/")
    parser.add_argument("--evaluate-local", action="store_true", help="Re-run local CPU evaluation on data/mobilenet/test after successful import")
    args = parser.parse_args()

    if args.zip:
        if not args.zip.is_file():
            parser.error(f"ZIP file not found: {args.zip}")
        with tempfile.TemporaryDirectory() as tmp:
            extract_dir = Path(tmp)
            with zipfile.ZipFile(args.zip) as zf:
                zf.extractall(extract_dir)
            result = import_from_directory(extract_dir, evaluate_local=args.evaluate_local)
            print(json.dumps(result, indent=2))
            if result["rejected"] and not result["imported"]:
                sys.exit(1)
        return

    if args.source_dir:
        if not args.source_dir.is_dir():
            parser.error(f"Source directory not found: {args.source_dir}")
        result = import_from_directory(args.source_dir, evaluate_local=args.evaluate_local)
        print(json.dumps(result, indent=2))
        if result["rejected"] and not result["imported"]:
            sys.exit(1)
        return

    if args.validate_installed:
        reports = []
        for filename in COLAB_MODEL_FILENAMES:
            path = ROOT / "models" / filename
            if path.is_file():
                reports.append(validate_single_model(path, run_pipeline_checks=True))
        output = {
            "invalid_model_rejection_verified": verify_invalid_model_rejection(),
            "installed_colab_models_checked": len(reports),
            "reports": reports,
        }
        print(json.dumps(output, indent=2))
        if any(not r["valid"] for r in reports):
            sys.exit(1)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
