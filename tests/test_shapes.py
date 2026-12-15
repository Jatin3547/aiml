from __future__ import annotations

import json
import unittest

import cv2
import numpy as np

from parksight.core.coordinates import client_quad_to_source, client_to_source
from parksight.core.detector import ParkingDetector
from parksight.core.geometry import extract_space_patch, order_quadrilateral
from parksight.core.spaces import map_spaces_to_image, parse_spaces, rectangle_space, serialize_spaces, validate_spaces


class ShapeConfigurationTests(unittest.TestCase):
    def test_version_two_round_trip_and_legacy_read(self):
        spaces = [
            rectangle_space(((0, 0), (3145, 2343)), "A1", "North"),
            {"id": "A2", "type": "quadrilateral", "points": [[30, 20], [150, 30], [140, 100], [20, 90]], "zone": "South"},
            {"id": "A3", "type": "polygon", "points": [[300, 300], [400, 300], [350, 360]], "zone": "South"},
        ]
        payload = serialize_spaces(spaces, 3145, 2343)
        restored, width, height = parse_spaces(json.dumps(payload))
        self.assertEqual((width, height), (3145, 2343))
        self.assertEqual(restored, spaces)
        legacy, old_w, old_h = parse_spaces('{"coordinates":[[[0,0],[10,20]]],"zones":{"North":[1]}}')
        self.assertIsNone(old_w)
        self.assertIsNone(old_h)
        self.assertEqual(legacy[0]["points"], [[0.0, 0.0], [10.0, 0.0], [10.0, 20.0], [0.0, 20.0]])
        self.assertEqual(legacy[0]["zone"], "North")

    def test_validation_detects_outside_duplicate_and_self_intersection(self):
        spaces = [
            rectangle_space(((0, 0), (3145, 2343)), "edge"),
            rectangle_space(((3144, 200), (3146, 400)), "outside"),
            {"id": "bow", "type": "polygon", "points": [[10, 10], [90, 90], [10, 90], [90, 10]], "zone": ""},
        ]
        errors = validate_spaces(spaces, 3145, 2343)
        self.assertEqual([error["id"] for error in errors], ["outside", "bow"])
        good = {"id": "quad", "type": "quadrilateral", "points": [[3000, 2200], [3130, 2220], [3120, 2320], [2990, 2300]], "zone": "East"}
        self.assertEqual(validate_spaces([good], 3145, 2343), [])
        rotated = {"id": "rotated", "type": "rotated_rectangle", "points": [[50, 20], [90, 40], [70, 80], [30, 60]], "zone": ""}
        self.assertEqual(validate_spaces([rotated], 3145, 2343), [])
        rotated["points"] = [[50, 20], [90, 40], [72, 80], [30, 60]]
        self.assertIn("rotated rectangle", validate_spaces([rotated], 3145, 2343)[0]["error"])

    def test_scaling_occurs_once_and_rejects_aspect_mismatch(self):
        spaces = [rectangle_space(((10, 20), (100, 200)), 1)]
        mapped, changed = map_spaces_to_image(spaces, 1000, 2000, 2000, 4000)
        self.assertTrue(changed)
        self.assertEqual(mapped[0]["points"][2], [200.0, 400.0])
        with self.assertRaisesRegex(ValueError, "aspect ratios"):
            map_spaces_to_image(spaces, 1000, 2000, 2000, 3000)

    def test_content_box_mapping_handles_offset_and_scale(self):
        self.assertEqual(client_to_source(111, 72, 11, 12, 100, 60, 3145, 2343), (3145, 2343))
        self.assertEqual(client_quad_to_source(150, 125, [(100, 100), (200, 100), (200, 150), (100, 150)], 3145, 2343), (1572, 1172))
        rotated = [(100, 100), (100, 200), (50, 200), (50, 100)]
        self.assertEqual(client_quad_to_source(75, 150, rotated, 100, 200), (50, 100))


class GeometryTests(unittest.TestCase):
    def test_rectangle_crop_matches_source_slice(self):
        image = np.arange(100 * 120 * 3, dtype=np.uint8).reshape(100, 120, 3)
        space = rectangle_space(((10, 20), (50, 70)), "1")
        self.assertTrue(np.array_equal(extract_space_patch(image, space), image[20:70, 10:50]))

    def test_quadrilateral_rectification_and_polygon_mask(self):
        image = np.full((120, 140, 3), 255, dtype=np.uint8)
        quad = {"id": "q", "type": "quadrilateral", "points": [[20, 20], [100, 30], [90, 90], [10, 80]], "zone": ""}
        ordered = order_quadrilateral(quad["points"])
        self.assertEqual(ordered.shape, (4, 2))
        rectified = extract_space_patch(image, quad)
        self.assertTrue(rectified.shape[1] > rectified.shape[0])
        polygon = {"id": "p", "type": "polygon", "points": [[10, 10], [80, 10], [80, 80], [45, 45], [10, 80]], "zone": ""}
        patch = extract_space_patch(image, polygon)
        self.assertEqual(tuple(patch[10, 10]), (255, 255, 255))
        self.assertEqual(tuple(patch[65, 15]), (0, 0, 0))

    def test_detector_predicts_each_shape_and_draws_outline_overlays(self):
        class FakeModel:
            def predict(self, batch, verbose=0):
                self.batch = batch
                return np.tile(np.asarray([[0.8, 0.2]], dtype=np.float32), (len(batch), 1))

        detector = ParkingDetector.__new__(ParkingDetector)
        detector.height = detector.width = 48
        detector.channels = 1
        detector.model = FakeModel()
        image = np.full((120, 140, 3), 128, dtype=np.uint8)
        spaces = [
            rectangle_space(((5, 5), (35, 35)), "R"),
            {"id": "Q", "type": "quadrilateral", "points": [[45, 5], [85, 10], [80, 50], [40, 45]], "zone": ""},
            {"id": "P", "type": "polygon", "points": [[90, 5], [130, 5], [130, 45], [110, 30], [90, 45]], "zone": ""},
        ]
        predictions = detector.predict(image, spaces)
        self.assertEqual([item["space_id"] for item in predictions], ["R", "Q", "P"])
        self.assertEqual(detector.model.batch.shape, (3, 48, 48, 1))
        self.assertEqual(detector.model.batch[0].min(), np.float32(128 / 255))
        annotated, counts, _ = detector.annotate_predictions(image, spaces, predictions)
        self.assertEqual(counts, {"total": 3, "available": 3, "occupied": 0, "unknown": 0})
        self.assertTrue(np.any(annotated[5, 20] != image[5, 20]))
        self.assertEqual(counts["total"], counts["available"] + counts["occupied"] + counts["unknown"])

    def test_custom_cnn_debug_matches_legacy_grayscale_preprocessing(self):
        class FakeModel:
            def predict(self, batch, verbose=0):
                self.batch = batch
                return np.asarray([[0.7, 0.3]], dtype=np.float32)

        detector = ParkingDetector.__new__(ParkingDetector)
        detector.height = detector.width = 48
        detector.channels = 1
        detector.model_name = "Original Custom CNN (Legacy)"
        detector.model = FakeModel()
        image = np.zeros((40, 50, 3), dtype=np.uint8)
        image[:, :, :] = [10, 20, 30]  # BGR, as produced by OpenCV.
        space = rectangle_space(((5, 6), (25, 26)), "A")
        result = detector.debug_space(image, space)
        expected_gray = cv2.cvtColor(image[6:26, 5:25], cv2.COLOR_BGR2GRAY)
        expected_input = cv2.resize(expected_gray, (48, 48)).astype(np.float32)[..., None] / 255.0
        self.assertEqual(result["input_shape"], (48, 48, 1))
        self.assertEqual(result["input_dtype"], "float32")
        self.assertTrue(np.array_equal(detector.model.batch[0], expected_input))
        self.assertEqual(result["predicted_class"], "empty")
        self.assertAlmostEqual(result["confidence"], 0.7)
        self.assertAlmostEqual(result["probabilities"]["empty"], 0.7)
        self.assertAlmostEqual(result["probabilities"]["occupied"], 0.3)
        self.assertEqual(result["original_region"].shape[:2], (20, 20))

    def test_rgb_model_input_keeps_mobile_normalization(self):
        class FakeModel:
            def predict(self, batch, verbose=0):
                self.batch = batch
                return np.asarray([[0.2, 0.8]], dtype=np.float32)

        detector = ParkingDetector.__new__(ParkingDetector)
        detector.height = detector.width = 96
        detector.channels = 3
        detector.model_name = "MobileNetV2"
        detector.model = FakeModel()
        image = np.zeros((30, 30, 3), dtype=np.uint8)
        image[:, :] = [0, 0, 255]  # BGR red must become RGB [255,0,0].
        result = detector.debug_space(image, rectangle_space(((2, 2), (20, 20)), "B"))
        pixel = detector.model.batch[0, 0, 0]
        self.assertEqual(result["input_shape"], (96, 96, 3))
        self.assertTrue(np.allclose(pixel, [1.0, -1.0, -1.0]))
        self.assertEqual(result["predicted_class"], "occupied")


if __name__ == "__main__":
    unittest.main()
