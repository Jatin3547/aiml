from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from parksight.core.detector import ParkingDetector
from parksight.core.model_registry import (
    PRODUCTION_MODEL_DISPLAY_NAME,
    discover_models,
    get_production_model,
    model_display_name,
    validate_model_metadata,
)
from parksight.core.spaces import load_spaces, map_spaces_to_image
from training.colab_common import (
    assign_cnrext_split,
    assign_cnrpark_split,
    assign_pklot_split,
    build_custom_cnn_v3,
    build_metadata_dict,
    build_mobilenetv2_v2,
    compute_image_hashes,
    deduplicate_and_verify_splits,
    extract_pklot_crop,
)
from training.validate_and_import_models import (
    import_from_directory,
    validate_single_model,
    verify_invalid_model_rejection,
)

ROOT = Path(__file__).resolve().parents[1]


class MetadataAndSingleModelRegistryTests(unittest.TestCase):
    def _sample_metadata(self, **overrides) -> dict:
        meta = build_metadata_dict(
            model_name="Custom CNN V3 (Colab)",
            architecture="Custom CNN V3",
            input_height=128,
            input_width=128,
            input_channels=3,
            normalization="float32 [0,1]",
            embedded_preprocessing=False,
            training_dataset="test",
            dataset_split_info={"train/empty": 10},
            training_configuration={"epochs": 1},
            tensorflow_version="2.21.0",
            keras_version="3.15.1",
        )
        meta.update(overrides)
        return meta

    def test_valid_metadata_passes_and_invalid_metadata_is_rejected(self):
        self.assertEqual(validate_model_metadata(self._sample_metadata()), [])
        self.assertTrue(validate_model_metadata(self._sample_metadata(class_order=["occupied", "empty"])))
        self.assertTrue(validate_model_metadata(self._sample_metadata(color_format="grayscale", input_channels=3)))
        self.assertTrue(validate_model_metadata(self._sample_metadata(normalization="unknown_norm")))
        bad = self._sample_metadata()
        bad.pop("embedded_preprocessing")
        self.assertTrue(validate_model_metadata(bad))

    def test_single_model_discovery_ignores_legacy_models_and_requires_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "assets").mkdir()
            (tmp_root / "models").mkdir()
            (tmp_root / "assets" / "empty_parking_spot_detector.keras").write_bytes(b"legacy")
            (tmp_root / "models" / "custom_cnn_v2.keras").write_bytes(b"v2")
            (tmp_root / "models" / "mobilenetv2.keras").write_bytes(b"mn")
            (tmp_root / "models" / "custom_cnn_colab_v3.keras").write_bytes(b"v3")

            available, issues = discover_models(tmp_root)
            self.assertEqual(available, {})
            self.assertIn(PRODUCTION_MODEL_DISPLAY_NAME, issues)

            (tmp_root / "models" / "custom_cnn_colab_v3.metadata.json").write_text(
                json.dumps(self._sample_metadata()), encoding="utf-8"
            )
            available2, issues2 = discover_models(tmp_root)
            self.assertEqual(list(available2.keys()), [PRODUCTION_MODEL_DISPLAY_NAME])
            self.assertEqual(issues2, {})
            name, path, meta = get_production_model(tmp_root)
            self.assertEqual(name, "Custom CNN")
            self.assertEqual(path.name, "custom_cnn_colab_v3.keras")
            self.assertEqual(meta["input_height"], 128)

    def test_display_name_for_production_model_is_custom_cnn(self):
        self.assertEqual(model_display_name(Path("models/custom_cnn_colab_v3.keras")), "Custom CNN")


class ColabModelPreprocessingAndProductionTests(unittest.TestCase):
    def test_production_custom_cnn_loads_and_matches_fp32_cpu_inference(self):
        prod_path = ROOT / "models" / "custom_cnn_colab_v3.keras"
        self.assertTrue(prod_path.is_file(), f"Missing production model: {prod_path}")
        det_fp32 = ParkingDetector(prod_path, "Custom CNN", optimize_cpu_mixed_precision=True)
        det_native = ParkingDetector(prod_path, "Custom CNN", optimize_cpu_mixed_precision=False)

        self.assertEqual((det_fp32.height, det_fp32.width, det_fp32.channels), (128, 128, 3))
        self.assertFalse(det_fp32.embedded_preprocessing)

        sample_img = ROOT / "assets" / "parkingarea.png"
        sample_cfg = ROOT / "assets" / "parking_spot_coordinates.json"
        if sample_img.is_file() and sample_cfg.is_file():
            img = cv2.imread(str(sample_img))
            spaces, cfg_w, cfg_h = load_spaces(sample_cfg)
            if cfg_w and cfg_h:
                spaces, _ = map_spaces_to_image(spaces, cfg_w, cfg_h, img.shape[1], img.shape[0])
            expected_len = 39
            run_sample_checks = True
        else:
            img = np.full((260, 420, 3), (88, 90, 92), dtype=np.uint8)
            spaces = [
                {"id": "1", "type": "rectangle", "points": [[20.0, 20.0], [160.0, 20.0], [160.0, 140.0], [20.0, 140.0]], "zone": "A"},
                {"id": "2", "type": "quadrilateral", "points": [[200.0, 30.0], [360.0, 25.0], [375.0, 160.0], [210.0, 165.0]], "zone": "B"},
            ]
            expected_len = 2
            run_sample_checks = False

        preds_fp32 = det_fp32.predict(img, spaces)
        preds_native = det_native.predict(img, spaces)
        self.assertEqual(len(preds_fp32), expected_len)
        self.assertEqual(
            [p["is_empty"] for p in preds_fp32],
            [p["is_empty"] for p in preds_native],
        )

        # Verify perspective-rectified angled/trapezoid ROI inference on production Custom CNN
        report = validate_single_model(prod_path, run_pipeline_checks=run_sample_checks)
        self.assertTrue(report["valid"], msg=report.get("errors"))
        if run_sample_checks:
            self.assertTrue(report["checks"].get("straight_image_inference"))
            self.assertTrue(report["checks"].get("perspective_roi_inference"))
            self.assertTrue(report["checks"].get("video_smoke_inference"))

    def test_custom_cnn_v3_and_mobilenet_v2_roundtrip_without_double_preprocessing(self):
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cnn_v3 = build_custom_cnn_v3(input_size=96, channels=3, embedded_preprocessing=False)
            cnn_path = tmp_dir / "custom_cnn_colab_v3.keras"
            cnn_v3.save(cnn_path)
            cnn_meta = build_metadata_dict(
                model_name="Custom CNN V3 (Colab)",
                architecture="Custom CNN V3",
                input_height=96,
                input_width=96,
                input_channels=3,
                normalization="float32 [0,1]",
                embedded_preprocessing=False,
                training_dataset="smoke",
                dataset_split_info={},
                training_configuration={},
                tensorflow_version=tf.__version__,
                keras_version=tf.keras.__version__,
            )
            cnn_path.with_suffix(".metadata.json").write_text(json.dumps(cnn_meta), encoding="utf-8")

            det_cnn = ParkingDetector(cnn_path, "Custom CNN")
            patch_bgr = np.full((32, 32, 3), 255, dtype=np.uint8)
            cnn_tensor = det_cnn._model_input(patch_bgr)
            self.assertAlmostEqual(float(cnn_tensor.max()), 1.0, places=5)
            self.assertAlmostEqual(float(cnn_tensor.min()), 1.0, places=5)

            # Verify embedded Rescaling path also works cleanly
            mn_v2, _ = build_mobilenetv2_v2(input_size=96, weights=None, embedded_preprocessing=True)
            mn_path = tmp_dir / "mobilenetv2_colab_v2.keras"
            mn_v2.save(mn_path)
            mn_meta = build_metadata_dict(
                model_name="MobileNetV2 V2 (Colab)",
                architecture="MobileNetV2 V2",
                input_height=96,
                input_width=96,
                input_channels=3,
                normalization="embedded_rescaling_0_255_to_minus1_1",
                embedded_preprocessing=True,
                training_dataset="smoke",
                dataset_split_info={},
                training_configuration={},
                tensorflow_version=tf.__version__,
                keras_version=tf.keras.__version__,
            )
            mn_path.with_suffix(".metadata.json").write_text(json.dumps(mn_meta), encoding="utf-8")

            det_mn = ParkingDetector(mn_path, "MobileNetV2 V2 (Colab)")
            mn_tensor = det_mn._model_input(patch_bgr)
            self.assertAlmostEqual(float(mn_tensor.max()), 255.0, places=3)

            mock_root = tmp_dir / "mock_app"
            (mock_root / "assets").mkdir(parents=True)
            for asset in ("parkingarea.png", "parking_spot_coordinates.json", "parking_crop_loop.mp4", "parking_video_spot_coordinates.json"):
                src = ROOT / "assets" / asset
                if src.is_file():
                    (mock_root / "assets" / asset).write_bytes(src.read_bytes())
            with patch("training.validate_and_import_models.ROOT", mock_root):
                imp = import_from_directory(tmp_dir, evaluate_local=False)
            self.assertEqual(imp["imported"], ["custom_cnn_colab_v3.keras"])
            self.assertEqual(imp["rejected"], [])
            avail, issues = discover_models(mock_root)
            self.assertEqual(list(avail.keys()), ["Custom CNN"])
            self.assertEqual(issues, {})

        self.assertTrue(verify_invalid_model_rejection())


class DatasetLeakageAndCropTests(unittest.TestCase):
    def test_split_assignments_separate_cameras_and_lots(self):
        self.assertEqual(assign_cnrpark_split("B", "20150708", "0900"), "test_historical")
        self.assertEqual(assign_cnrpark_split("A", "20150703", "1100"), "train")
        self.assertEqual(assign_cnrpark_split("A", "20150703", "1300"), "val")
        self.assertEqual(assign_cnrext_split("camera1"), "train")
        self.assertEqual(assign_cnrext_split("camera7"), "val")
        self.assertEqual(assign_cnrext_split("camera8"), "test_independent")
        self.assertEqual(assign_pklot_split("parking1a"), "train")
        self.assertEqual(assign_pklot_split("parking1b"), "val")
        self.assertEqual(assign_pklot_split("parking2"), "test_independent")

    def test_deduplicate_and_verify_splits_prevents_sha_and_group_leakage(self):
        img_a = np.full((24, 24, 3), 10, dtype=np.uint8)
        img_b = np.full((24, 24, 3), 200, dtype=np.uint8)
        sha_a, dhash_a = compute_image_hashes(img_a)
        sha_b, dhash_b = compute_image_hashes(img_b)

        records = [
            {"split": "test_historical", "label_name": "empty", "sha256": sha_a, "dhash": dhash_a, "capture_group": "g_test"},
            {"split": "train", "label_name": "empty", "sha256": sha_a, "dhash": dhash_a, "capture_group": "g_train_1"},
            {"split": "train", "label_name": "occupied", "sha256": sha_b, "dhash": dhash_b, "capture_group": "g_test"},
            {"split": "train", "label_name": "occupied", "sha256": sha_b, "dhash": dhash_b, "capture_group": "g_train_2"},
        ]
        kept, summary = deduplicate_and_verify_splits(records)
        self.assertTrue(summary["leakage_verified_zero_overlap"])
        self.assertEqual(summary["removed_leakage"], 2)
        self.assertEqual(len(kept), 2)

    def test_pklot_contour_perspective_crop(self):
        img = np.full((120, 140, 3), 180, dtype=np.uint8)
        crop = extract_pklot_crop(img, [[20, 20], [100, 30], [90, 90], [10, 80]])
        self.assertGreater(crop.shape[0], 10)
        self.assertGreater(crop.shape[1], 10)


class ColabNotebookValidationTests(unittest.TestCase):
    def test_all_four_colab_notebooks_are_valid_json_and_python_syntax(self):
        expected = [
            "01_dataset_preparation.ipynb",
            "02_train_custom_cnn.ipynb",
            "03_train_mobilenetv2.ipynb",
            "04_evaluate_models.ipynb",
        ]
        for filename in expected:
            nb_path = ROOT / "training" / "colab" / filename
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
            self.assertGreaterEqual(len(code_cells), 5)
            self.assertGreaterEqual(len(md_cells), 1)
            for cell in code_cells:
                src = "".join(cell["source"])
                py_lines = [ln if not ln.lstrip().startswith(("!", "%")) else "pass" for ln in src.splitlines()]
                ast.parse("\n".join(py_lines))


class StreamlitSingleModelAppTests(unittest.TestCase):
    def test_all_pages_render_without_model_selectors_and_clear_stale_state(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"PARKSIGHT_DATA_DIR": tmp}):
                # Verify image/video/live/dashboard/configuration/performance pages render cleanly without model dropdowns
                for page_rel in (
                    "app.py",
                    "pages/dashboard.py",
                    "pages/image_detection.py",
                    "pages/video_detection.py",
                    "pages/live_camera.py",
                    "pages/parking_configuration.py",
                    "pages/detection_history.py",
                    "pages/model_performance.py",
                ):
                    at = AppTest.from_file(str(ROOT / page_rel), default_timeout=30)
                    at.session_state["image_model"] = "Original Custom CNN (Legacy)"
                    at.session_state["video_model"] = "MobileNetV2"
                    at.session_state["live_model"] = "Custom CNN (Improved)"
                    at.run()
                    self.assertFalse(at.exception, msg=f"Exception on {page_rel}: {at.exception}")
                    labels = [sb.label for sb in at.selectbox]
                    self.assertNotIn("Detection model", labels, msg=f"Model dropdown unexpectedly found on {page_rel}")

                # Verify sample image detection works automatically when sample image exists locally
                at_img = AppTest.from_file(str(ROOT / "pages/image_detection.py"), default_timeout=30)
                at_img.run()
                self.assertNotIn("image_model", at_img.session_state)
                run_btn = next((b for b in at_img.button if b.label == "Run image detection"), None)
                if run_btn is not None:
                    run_btn.click().run(timeout=30)
                    self.assertFalse(at_img.exception)
                    self.assertTrue(at_img.session_state["image_counts"]["total"] == 39)
                    self.assertEqual(
                        at_img.session_state["image_counts"]["total"],
                        at_img.session_state["image_counts"]["available"]
                        + at_img.session_state["image_counts"]["occupied"]
                        + at_img.session_state["image_counts"]["unknown"],
                    )
                else:
                    self.assertFalse(at_img.exception)


if __name__ == "__main__":
    unittest.main()
