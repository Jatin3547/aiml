from __future__ import annotations

import csv
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from parksight.core.coordinates import display_to_source, find_overlaps, parse_coordinates, validate_coordinates
from parksight.core.database import DetectionDatabase
from parksight.core.recommendation import recommend_zone
from parksight.core.video_processor import process_video
from training.prepare_cnrpark import split_name


class CoordinateTests(unittest.TestCase):
    def test_parse_list_and_wrapped_coordinates(self):
        expected = [((1, 2), (10, 20))]
        self.assertEqual(parse_coordinates('[[[1,2],[10,20]]]'), expected)
        self.assertEqual(parse_coordinates('{"coordinates":[[[1,2],[10,20]]]}'), expected)

    def test_reject_malformed_and_fractional_coordinates(self):
        for payload in ("no json", "[[[1.5,2],[10,20]]]"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_coordinates(payload)

    def test_dataset_splits_hold_out_capture_groups(self):
        self.assertEqual(split_name("A", "20150703", "1200"), "train")
        self.assertEqual(split_name("A", "20150703", "1300"), "val")
        self.assertEqual(split_name("B", "20150708", "0900"), "test")
        self.assertEqual(split_name("A", "20150708", "0900"), "exclude")

    def test_bounds_and_overlap(self):
        rectangles = [((0, 0), (10, 10)), ((8, 8), (20, 20)), ((20, 0), (30, 10))]
        self.assertEqual(validate_coordinates(rectangles, 30, 20), [])
        self.assertEqual(find_overlaps(rectangles), [(1, 2)])
        self.assertEqual(validate_coordinates([((0, 0), (31, 10))], 30, 20), [1])

    def test_scaled_pointer_coordinates_map_back_to_source_pixels(self):
        self.assertEqual(display_to_source(250, 100, 500, 200, 1000, 400), (500, 200))
        self.assertEqual(display_to_source(120, 90, 400, 300, 1920, 1080), (576, 324))
        self.assertEqual(display_to_source(-1, 1000, 400, 300, 800, 600), (0, 600))


class RecommendationTests(unittest.TestCase):
    def test_counts_unique_valid_indexes_and_picks_available_zone(self):
        predictions = [
            {"status": "ok", "is_empty": False},
            {"status": "ok", "is_empty": True},
            {"status": "invalid", "is_empty": False},
        ]
        result = recommend_zone(predictions, {"A": [0, 0, 99], "B": [1, 2]})
        self.assertEqual(result["zone"], "B")
        self.assertEqual(result["zones"]["A"]["total"], 1)
        self.assertEqual(result["zones"]["B"]["available"], 1)

    def test_empty_zone_and_empty_prediction_messages_differ(self):
        self.assertIn("No parking spaces", recommend_zone([])["message"])
        self.assertIn("No parking spaces are assigned", recommend_zone([{"status": "ok", "is_empty": True}], {"A": []})["message"])

    def test_available_count_then_percentage_breaks_ties(self):
        predictions = [
            {"status": "ok", "is_empty": True}, {"status": "ok", "is_empty": True},
            {"status": "ok", "is_empty": False}, {"status": "ok", "is_empty": False},
            {"status": "ok", "is_empty": True}, {"status": "ok", "is_empty": True},
            {"status": "ok", "is_empty": False},
        ]
        result = recommend_zone(predictions, {"50%": [0, 1, 2, 3], "66%": [4, 5, 6]})
        self.assertEqual(result["zone"], "66%")
        self.assertEqual(result["zones"]["50%"]["availability_pct"], 50.0)

    def test_vacant_occupied_and_unknown_results(self):
        all_vacant = [{"status": "ok", "is_empty": True}] * 2
        self.assertEqual(recommend_zone(all_vacant)["zone"], "All spaces")
        all_occupied = [{"status": "ok", "is_empty": False}] * 2
        self.assertIn("occupied", recommend_zone(all_occupied)["message"])
        self.assertEqual(recommend_zone([{"status": "invalid"}])["zone"], None)


class DatabaseTests(unittest.TestCase):
    def test_persistence_validation_and_empty_csv_header(self):
        with tempfile.TemporaryDirectory() as directory:
            database = DetectionDatabase(Path(directory) / "history.sqlite3")
            empty_csv = list(csv.reader(io.StringIO(database.csv())))
            self.assertEqual(empty_csv[0], ["id", "created_at", "source", "model", "total_spaces", "available_spaces", "occupied_spaces", "unknown_spaces", "occupancy_pct", "recommended_zone"])
            counts = {"total": 3, "available": 1, "occupied": 1, "unknown": 1}
            database.add("image", "test model", counts, "A")
            self.assertEqual(len(database.rows()), 1)
            self.assertEqual(len(DetectionDatabase(Path(directory) / "history.sqlite3").rows()), 1)
            with self.assertRaises(ValueError):
                database.add("image", "test model", {"total": 3, "available": 3, "occupied": 1, "unknown": 0}, None)
            self.assertEqual(len(database.rows()), 1)


class VideoTests(unittest.TestCase):
    def test_unreadable_video_fails_with_clear_error(self):
        with tempfile.TemporaryDirectory() as directory:
            bad_video = Path(directory) / "invalid.mp4"
            bad_video.write_bytes(b"not a video")
            with self.assertRaisesRegex(ValueError, "Could not open video"):
                process_video(bad_video, Path(directory) / "result.mp4", object(), [])

    def test_invalid_processing_bounds_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "interval"):
            process_video("missing.mp4", Path("unused.mp4"), object(), [], frame_interval=0)
        with self.assertRaisesRegex(ValueError, "Maximum frames"):
            process_video("missing.mp4", Path("unused.mp4"), object(), [], max_frames=0)

    def test_video_cancel_releases_writer_and_keeps_partial_output_playable(self):
        class Detector:
            def predict(self, frame, rectangles):
                return []

            def annotate_predictions(self, frame, rectangles, predictions):
                return frame, {"total": 0, "available": 0, "occupied": 0, "unknown": 0}, predictions

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            output = Path(directory) / "partial.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
            if not writer.isOpened():
                self.skipTest("MP4 encoder is unavailable")
            for value in range(12):
                writer.write(np.full((48, 64, 3), value * 10, dtype=np.uint8))
            writer.release()
            latest_frame = [0]
            result = process_video(
                source, output, Detector(), [], frame_interval=1,
                progress=lambda frames, _total: latest_frame.__setitem__(0, frames),
                should_stop=lambda: latest_frame[0] >= 5,
            )
            self.assertTrue(result["cancelled"])
            self.assertEqual(result["frames"], 5)
            capture = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(capture.isOpened())
                self.assertTrue(capture.read()[0])
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
