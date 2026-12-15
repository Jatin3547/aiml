from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from parksight.core.database import DetectionDatabase
from parksight.core.detector import ParkingDetector
from parksight.core.model_registry import PRODUCTION_MODEL_DISPLAY_NAME, PRODUCTION_MODEL_RELATIVE_PATH
from parksight.core.spaces import load_spaces, make_space, map_spaces_to_image, rectangle_space, spaces_to_zones
from parksight.core.video_job import VideoJob
from parksight.core.video_processor import process_video

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / PRODUCTION_MODEL_RELATIVE_PATH


class PerformanceAndMultiSpaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = ParkingDetector(MODEL_PATH, PRODUCTION_MODEL_DISPLAY_NAME)
        cls.detector.warmup()

    def test_prepared_geometry_matches_direct_prediction_across_shapes(self):
        sample_img = ROOT / "assets" / "parkingarea.png"
        if sample_img.is_file():
            img = cv2.imread(str(sample_img))
            spaces = [
                rectangle_space(((20, 8), (61, 93)), 1),
                rectangle_space(((104, 195), (145, 277)), 24),
                make_space(3, "quadrilateral", [[186, 282], [229, 284], [227, 367], [184, 365]]),
                {"id": 4, "type": "rotated_rectangle", "points": [[270, 197], [311, 197], [311, 280], [270, 280]], "zone": ""},
            ]
        else:
            img = np.full((300, 420, 3), (88, 90, 92), dtype=np.uint8)
            spaces = [
                rectangle_space(((20, 20), (80, 120)), 1),
                make_space(2, "quadrilateral", [[120, 25], [200, 30], [195, 130], [115, 125]]),
                {"id": 3, "type": "rotated_rectangle", "points": [[230, 20], [290, 20], [290, 120], [230, 120]], "zone": ""},
            ]
        h, w = img.shape[:2]
        direct = self.detector.predict(img, spaces)
        prepared, pairs = self.detector.prepare_spaces(spaces, w, h)
        fast = self.detector.predict(img, spaces, prepared=prepared, neighbor_pairs=pairs)
        self.assertEqual([p["status"] for p in direct], [p["status"] for p in fast])
        self.assertEqual([p["is_empty"] for p in direct], [p["is_empty"] for p in fast])

    @unittest.skipUnless((ROOT / "assets" / "parkingarea.png").is_file(), "Local sample image excluded from public repo")
    def test_diagonal_yellow_car_and_neighbor_specificity_on_sample_image(self):
        img = cv2.imread(str(ROOT / "assets" / "parkingarea.png"))
        h, w = img.shape[:2]
        spaces, cw, ch = load_spaces(ROOT / "assets" / "parking_spot_coordinates.json")
        spaces, _ = map_spaces_to_image(spaces, cw, ch, w, h)
        preds = self.detector.predict(img, spaces)
        by_id = {int(p["space_id"]): p for p in preds}

        # Occupied straight vehicles + primary diagonal vehicle bay 24
        for sid in (16, 20, 24, 31, 36, 38):
            self.assertFalse(by_id[sid]["is_empty"], f"Space {sid} should be unavailable")
            self.assertEqual(by_id[sid]["status"], "ok")

        # Partially obstructed bays 23 and 29 must NOT be marked vacant
        for sid in (23, 29):
            self.assertFalse(by_id[sid]["is_empty"], f"Obstructed space {sid} must not be vacant")

        # Adjacent clear spaces must stay vacant (no blind neighbor marking)
        for sid in (15, 17, 19, 21, 22, 25, 28, 30, 32, 33, 35, 37, 39):
            self.assertTrue(by_id[sid]["is_empty"], f"Clear space {sid} should remain vacant")
            self.assertEqual(by_id[sid]["status"], "ok")

    @unittest.skipUnless((ROOT / "assets" / "parking_crop_loop.mp4").is_file(), "Local sample video excluded from public repo")
    def test_entering_vehicle_and_shadow_stability_on_sample_video(self):
        cap = cv2.VideoCapture(str(ROOT / "assets" / "parking_crop_loop.mp4"))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        spaces, cw, ch = load_spaces(ROOT / "assets" / "parking_video_spot_coordinates.json")
        spaces, _ = map_spaces_to_image(spaces, cw, ch, w, h)

        # Frame 536: spaces 4, 6, 12 are genuinely empty beside dark adjacent cars & shadows
        cap.set(cv2.CAP_PROP_POS_FRAMES, 536)
        ok, f536 = cap.read()
        self.assertTrue(ok)
        p536 = {p["space_id"]: p for p in self.detector.predict(f536, spaces)}
        for sid in ("4", "6", "12"):
            self.assertTrue(p536[sid]["is_empty"], f"Empty space {sid} at frame 536 flagged occupied")

        # Frame 3753: space 6 has an entering white car halfway in; space 11 has a dark minivan
        cap.set(cv2.CAP_PROP_POS_FRAMES, 3753)
        ok, f3753 = cap.read()
        self.assertTrue(ok)
        p3753 = {p["space_id"]: p for p in self.detector.predict(f3753, spaces)}
        self.assertFalse(p3753["6"]["is_empty"])
        self.assertFalse(p3753["11"]["is_empty"])
        self.assertTrue(p3753["4"]["is_empty"])
        self.assertTrue(p3753["12"]["is_empty"])
        cap.release()

    @unittest.skipUnless((ROOT / "assets" / "parkingarea.png").is_file(), "Local sample image excluded from public repo")
    def test_color_agnostic_multi_space_diagonal_obstruction(self):
        # Place real non-yellow (black/white) vehicle patches diagonally across 2 spaces on neutral pavement
        img = cv2.imread(str(ROOT / "assets" / "parkingarea.png"))
        # Clean clear pavement strip at top-left row (spaces 1..6) as test canvas background
        pavement = img[10:92, 22:60]
        canvas = np.zeros((160, 260, 3), dtype=np.uint8)
        for x in range(0, 260, pavement.shape[1]):
            tile_w = min(pavement.shape[1], 260 - x)
            canvas[20:20 + pavement.shape[0], x:x + tile_w] = pavement[:, :tile_w]
        canvas[:20] = canvas[20:40]
        canvas[102:] = canvas[44:102]

        # Extract the real black car (space 20) and place it rotated diagonally across spaces 2 and 3
        black_car = img[197:278, 272:310]
        # Paste center/body straddling boundary x=110 between Bay 2 (65..110) and Bay 3 (110..155)
        rot_car = cv2.resize(cv2.rotate(black_car, cv2.ROTATE_90_CLOCKWISE), (64, 42))
        canvas[48:90, 74:138] = rot_car
        # Add a mild shadow strip in Bay 5 (200..245) — should remain vacant
        canvas[30:95, 200:214] = (canvas[30:95, 200:214].astype(np.float32) * 0.72).astype(np.uint8)

        bays = [
            rectangle_space(((20, 20), (65, 102)), 1),
            rectangle_space(((65, 20), (110, 102)), 2),
            rectangle_space(((110, 20), (155, 102)), 3),
            rectangle_space(((155, 20), (200, 102)), 4),
            rectangle_space(((200, 20), (245, 102)), 5),
        ]
        preds = self.detector.predict(canvas, bays)
        by_id = {int(p["space_id"]): p for p in preds}
        self.assertTrue(by_id[1]["is_empty"])
        self.assertFalse(by_id[2]["is_empty"] and by_id[3]["is_empty"], "Diagonal black car must block at least one straddled bay")
        self.assertTrue(by_id[4]["is_empty"])
        self.assertTrue(by_id[5]["is_empty"])

    def test_non_overlapping_labels_and_amber_uncertain_color(self):
        img = np.full((140, 200, 3), 120, dtype=np.uint8)
        narrow_spaces = [
            rectangle_space(((10, 42), (42, 125)), 10),
            rectangle_space(((48, 42), (80, 125)), 11),
            rectangle_space(((86, 42), (118, 125)), 12),
        ]
        preds = [
            {"status": "ok", "is_empty": True, "empty_probability": 0.99, "occupied_probability": 0.01, "space_id": 10},
            {"status": "uncertain", "is_empty": False, "empty_probability": 0.56, "occupied_probability": 0.44, "space_id": 11},
            {"status": "ok", "is_empty": False, "empty_probability": 0.02, "occupied_probability": 0.98, "space_id": 12},
        ]
        for show_conf in (False, True):
            ann, counts, _ = self.detector.annotate_predictions(img, narrow_spaces, preds, show_confidence=show_conf)
            self.assertEqual(counts, {"total": 3, "available": 1, "occupied": 1, "unknown": 1})
            # Gap columns x=45 and x=83 between narrow bays must remain pure background (no text spillover!)
            self.assertTrue(np.all(ann[42:125, 45] == 120), f"Label spilled across bay border when show_confidence={show_conf}")
            self.assertTrue(np.all(ann[42:125, 83] == 120), f"Label spilled across bay border when show_confidence={show_conf}")
            # Amber color (0, 165, 255) present on uncertain bay 11
            amber_mask = (ann[42:126, 48:81, 0] < 30) & (ann[42:126, 48:81, 1] > 140) & (ann[42:126, 48:81, 1] < 190) & (ann[42:126, 48:81, 2] > 230)
            self.assertTrue(np.any(amber_mask))

    def test_video_job_reports_stages_fps_and_preserves_playback_fps(self):
        video_src = ROOT / "assets" / "parking_crop_loop.mp4"
        cfg_src = ROOT / "assets" / "parking_video_spot_coordinates.json"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            if video_src.is_file() and cfg_src.is_file():
                spaces, cw, ch = load_spaces(cfg_src)
                cap = cv2.VideoCapture(str(video_src))
                vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                src_fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                spaces, _ = map_spaces_to_image(spaces, cw, ch, vw, vh)
                run_video = video_src
            else:
                src_fps = 24.0
                run_video = tmp_dir / "synthetic.mp4"
                writer = cv2.VideoWriter(str(run_video), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (320, 240))
                try:
                    for _ in range(18):
                        writer.write(np.full((240, 320, 3), (88, 90, 92), dtype=np.uint8))
                finally:
                    writer.release()
                spaces = [rectangle_space(((20, 20), (140, 140)), 1, zone="A")]

            db = DetectionDatabase(tmp_dir / "bench.sqlite3")
            out_mp4 = tmp_dir / "out.mp4"
            job = VideoJob(
                run_video,
                out_mp4,
                MODEL_PATH,
                spaces,
                interval=3,
                max_frames=18,
                database=db,
                zones=spaces_to_zones(spaces),
                detector=self.detector,
                show_confidence=False,
            )
            job.start()
            job.thread.join(timeout=30)
            snap = job.snapshot()
            self.assertEqual(snap["status"], "complete")
            self.assertEqual(snap["stage"], "Complete")
            self.assertEqual(snap["frames"], 18)
            self.assertGreater(snap["processing_fps"], 5.0)
            out_cap = cv2.VideoCapture(str(out_mp4))
            try:
                self.assertEqual(int(out_cap.get(cv2.CAP_PROP_FRAME_COUNT)), 18)
                self.assertAlmostEqual(out_cap.get(cv2.CAP_PROP_FPS), src_fps, delta=0.5)
            finally:
                out_cap.release()

    def test_confidence_toggle_present_on_all_three_detection_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            iso_db = DetectionDatabase(tmp_dir / "iso.sqlite3")
            iso_cfg = tmp_dir / "configurations"
            iso_cfg.mkdir()
            with patch.dict(os.environ, {"PARKSIGHT_DATA_DIR": str(tmp_dir)}), \
                 patch("parksight.ui.common.DATA_DIR", tmp_dir), \
                 patch("parksight.ui.common.CONFIG_DIR", iso_cfg), \
                 patch("parksight.ui.common.DB", iso_db):
                for page, key, req_asset in [
                    ("pages/image_detection.py", "image_show_confidence", ROOT / "assets" / "parkingarea.png"),
                    ("pages/video_detection.py", "video_show_confidence", ROOT / "assets" / "parking_crop_loop.mp4"),
                    ("pages/live_camera.py", "live_show_confidence", None),
                ]:
                    at = AppTest.from_file(str(ROOT / page), default_timeout=20).run()
                    self.assertEqual(len(at.exception), 0, msg=f"{page} raised exception")
                    checkbox_keys = [cb.key for cb in at.checkbox]
                    if req_asset is None or req_asset.is_file():
                        self.assertIn(key, checkbox_keys)
                    else:
                        self.assertTrue(len(at.warning) > 0)

    def test_model_performance_distinguishes_raw_cnn_and_application_pipeline(self):
        at = AppTest.from_file(str(ROOT / "pages" / "model_performance.py"), default_timeout=25).run()
        self.assertEqual(len(at.exception), 0, msg=f"model_performance raised {at.exception}")
        info_text = " ".join(m.value for m in at.info)
        self.assertIn("98.51%", info_text)
        self.assertIn("application-level pipeline", info_text)
        subheaders = [s.value for s in at.subheader]
        self.assertTrue(any("Base CNN held-out testing metrics" in s for s in subheaders))
        self.assertTrue(any("Application-level pipeline audit" in s for s in subheaders))


if __name__ == "__main__":
    unittest.main()
