from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from parksight.core.database import DetectionDatabase
from parksight.core.detector import ParkingDetector
from parksight.core.live_camera import LiveCameraSession, capture_initial_frame
from parksight.core.model_registry import PRODUCTION_MODEL_DISPLAY_NAME, PRODUCTION_MODEL_RELATIVE_PATH
from parksight.core.spaces import (
    load_spaces,
    make_space,
    map_spaces_to_image,
    parse_spaces,
    rectangle_space,
    serialize_spaces,
    spaces_to_zones,
    validate_spaces,
)
from parksight.core.video_job import VideoJob
from parksight.core.video_processor import process_video

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / PRODUCTION_MODEL_RELATIVE_PATH


def _pick_confident_patch(folder: Path, detector: ParkingDetector, expect_empty: bool) -> np.ndarray:
    for path in sorted(folder.glob("*.jpg"))[:25]:
        image = cv2.imread(str(path))
        if image is None:
            continue
        h, w = image.shape[:2]
        pred = detector.predict(image, [rectangle_space(((0, 0), (w, h)), 1)])[0]
        if pred["status"] != "ok":
            continue
        prob = pred["empty_probability"] if expect_empty else pred["occupied_probability"]
        if pred["is_empty"] == expect_empty and prob >= 0.85:
            return image
    raise AssertionError(f"Could not find confident sample (expect_empty={expect_empty}) in {folder}")


def _write_synthetic_video(
    output_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    total_frames: int = 20,
    flip_frame: int = 10,
    empty_patch: np.ndarray,
    occupied_patch: np.ndarray,
    rect_space: list[list[float]],
    quad_space: list[list[float]],
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 10.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {output_path}")
    try:
        rx1, ry1 = int(rect_space[0][0]), int(rect_space[0][1])
        rx2, ry2 = int(rect_space[2][0]), int(rect_space[2][1])
        rect_empty = cv2.resize(empty_patch, (rx2 - rx1, ry2 - ry1))
        rect_occupied = cv2.resize(occupied_patch, (rx2 - rx1, ry2 - ry1))

        src_pts = np.float32([[0, 0], [128, 0], [128, 128], [0, 128]])
        dst_pts = np.float32(quad_space)
        homography = cv2.getPerspectiveTransform(src_pts, dst_pts)
        quad_occupied_layer = cv2.warpPerspective(cv2.resize(occupied_patch, (128, 128)), homography, (width, height))
        quad_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(quad_mask, [dst_pts.astype(np.int32)], 255)

        for index in range(total_frames):
            frame = np.full((height, width, 3), (75, 78, 82), dtype=np.uint8)
            frame[ry1:ry2, rx1:rx2] = rect_empty if index < flip_frame else rect_occupied
            frame[quad_mask == 255] = quad_occupied_layer[quad_mask == 255]
            writer.write(frame)
    finally:
        writer.release()


class CustomVideoAndLiveCameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = ParkingDetector(MODEL_PATH, PRODUCTION_MODEL_DISPLAY_NAME)
        empty_dir = ROOT / "data" / "mobilenet" / "test" / "empty"
        occ_dir = ROOT / "data" / "mobilenet" / "test" / "occupied"
        if empty_dir.is_dir() and occ_dir.is_dir():
            cls.empty_patch = _pick_confident_patch(empty_dir, cls.detector, True)
            cls.occupied_patch = _pick_confident_patch(occ_dir, cls.detector, False)
        else:
            cls.empty_patch = np.full((128, 128, 3), (88, 90, 92), dtype=np.uint8)
            occ = cls.empty_patch.copy()
            cv2.rectangle(occ, (18, 20), (110, 108), (30, 30, 35), -1)
            cv2.rectangle(occ, (26, 28), (102, 100), (220, 220, 225), -1)
            cv2.rectangle(occ, (34, 42), (94, 62), (45, 55, 65), -1)
            cv2.rectangle(occ, (34, 76), (94, 90), (45, 55, 65), -1)
            cls.occupied_patch = occ

    def test_custom_video_perspective_changing_counts_and_config_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video1 = tmp_dir / "lot_morning.mp4"
            video2 = tmp_dir / "lot_afternoon.mp4"

            space1 = rectangle_space(((60, 80), (200, 220)), 1, zone="North")
            space2 = make_space(2, "quadrilateral", [[280, 95], [410, 75], [450, 235], [305, 240]], zone="South")
            space3 = rectangle_space(((490, 90), (600, 220)), 3, zone="North")
            spaces = [space1, space2, space3]

            self.assertEqual(validate_spaces(spaces, 640, 360), [])

            _write_synthetic_video(
                video1,
                total_frames=20,
                flip_frame=10,
                empty_patch=self.empty_patch,
                occupied_patch=self.occupied_patch,
                rect_space=space1["points"],
                quad_space=space2["points"],
            )
            _write_synthetic_video(
                video2,
                total_frames=10,
                flip_frame=0,
                empty_patch=self.empty_patch,
                occupied_patch=self.occupied_patch,
                rect_space=space1["points"],
                quad_space=space2["points"],
            )

            first_png, cap_w, cap_h = capture_initial_frame(str(video1), loop_file=True)
            self.assertEqual((cap_w, cap_h), (640, 360))
            self.assertGreater(len(first_png), 100)

            cfg_path = tmp_dir / "fixed_cam.json"
            cfg_path.write_text(
                __import__("json").dumps(serialize_spaces(spaces, cap_w, cap_h), indent=2),
                encoding="utf-8",
            )
            reloaded, cfg_w, cfg_h = load_spaces(cfg_path)
            mapped, scaled = map_spaces_to_image(reloaded, cfg_w, cfg_h, 640, 360)
            self.assertFalse(scaled)
            self.assertEqual(len(mapped), 3)

            updates: list[tuple[int, dict, bool]] = []
            out1 = tmp_dir / "out1.mp4"
            summary1 = process_video(
                video1,
                out1,
                self.detector,
                mapped,
                frame_interval=2,
                on_update=lambda done, _total, counts, frame: updates.append((done, dict(counts), frame is not None)),
            )

            self.assertTrue(all(has_frame for _, _, has_frame in updates))
            early_counts = next(counts for done, counts, _ in updates if done <= 6)
            late_counts = updates[-1][1]
            self.assertEqual(early_counts["total"], 3)
            self.assertGreater(early_counts["available"], late_counts["available"])
            self.assertLess(early_counts["occupied"], late_counts["occupied"])
            self.assertEqual(
                summary1["total"],
                summary1["available"] + summary1["occupied"] + summary1["unknown"],
            )

            cap = cv2.VideoCapture(str(out1))
            try:
                self.assertTrue(cap.isOpened())
                ok, frame0 = cap.read()
                self.assertTrue(ok)
                self.assertEqual(frame0.shape[:2], (360, 640))
                self.assertGreater(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
                # Space 1 starts vacant (green outline) and angled Space 2 is occupied (red outline).
                green_mask = (frame0[:, :, 0] < 40) & (frame0[:, :, 1] > 200) & (frame0[:, :, 2] < 40)
                red_mask = (frame0[:, :, 0] < 40) & (frame0[:, :, 1] < 40) & (frame0[:, :, 2] > 200)
                self.assertTrue(np.any(green_mask))
                self.assertTrue(np.any(red_mask))
            finally:
                cap.release()

            # Reuse saved fixed-camera configuration on a second video clip from the same view.
            out2 = tmp_dir / "out2.mp4"
            summary2 = process_video(
                video2,
                out2,
                self.detector,
                mapped,
                frame_interval=5,
            )
            self.assertEqual(summary2["total"], 3)
            self.assertGreaterEqual(summary2["occupied"], 2)

    def test_video_job_completion_database_logging_and_cancellation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = DetectionDatabase(tmp_dir / "test.sqlite3")
            video = tmp_dir / "long_lot.mp4"
            spaces = [
                rectangle_space(((60, 80), (200, 220)), 1, zone="Zone A"),
                make_space(2, "quadrilateral", [[280, 95], [410, 75], [450, 235], [305, 240]], zone="Zone B"),
            ]
            _write_synthetic_video(
                video,
                total_frames=50,
                flip_frame=25,
                empty_patch=self.empty_patch,
                occupied_patch=self.occupied_patch,
                rect_space=spaces[0]["points"],
                quad_space=spaces[1]["points"],
            )

            out_complete = tmp_dir / "complete.mp4"
            job = VideoJob(
                video,
                out_complete,
                MODEL_PATH,
                spaces,
                interval=5,
                max_frames=12,
                database=db,
                source_label="video",
                zones=spaces_to_zones(spaces),
            )
            job.start()
            job.thread.join(timeout=60)
            snap = job.snapshot()
            self.assertEqual(snap["status"], "complete")
            self.assertIsNotNone(snap["summary"])
            self.assertIsNotNone(snap["latest_frame"])
            self.assertEqual(snap["counts"]["total"], 2)
            rows = db.rows()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["model"], PRODUCTION_MODEL_DISPLAY_NAME)

            out_cancel = tmp_dir / "cancelled.mp4"
            cancel_job = VideoJob(
                video,
                out_cancel,
                MODEL_PATH,
                spaces,
                interval=3,
                max_frames=None,
                database=db,
                source_label="video",
                zones=spaces_to_zones(spaces),
            )
            cancel_job.start()
            deadline = time.time() + 30
            while time.time() < deadline:
                if cancel_job.snapshot()["frames"] >= 3:
                    break
                time.sleep(0.05)
            cancel_job.stop()
            cancelled_snap = cancel_job.snapshot()
            self.assertEqual(cancelled_snap["status"], "cancelled")
            self.assertIsNotNone(cancelled_snap["summary"])
            self.assertTrue(out_cancel.is_file())
            cap = cv2.VideoCapture(str(out_cancel))
            try:
                self.assertTrue(cap.isOpened())
                self.assertGreater(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
            finally:
                cap.release()

    def test_live_camera_capture_initial_frame_and_continuous_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "live_src.mp4"
            spaces = [
                rectangle_space(((60, 80), (200, 220)), 1, zone="Row 1"),
                make_space(2, "quadrilateral", [[280, 95], [410, 75], [450, 235], [305, 240]], zone="Row 2"),
            ]
            _write_synthetic_video(
                video,
                total_frames=12,
                flip_frame=6,
                empty_patch=self.empty_patch,
                occupied_patch=self.occupied_patch,
                rect_space=spaces[0]["points"],
                quad_space=spaces[1]["points"],
            )

            with self.assertRaises(ValueError):
                capture_initial_frame("not-a-valid-camera")
            with self.assertRaises(RuntimeError):
                capture_initial_frame("9999")

            png_bytes, width, height = capture_initial_frame(str(video), loop_file=True)
            self.assertEqual((width, height), (640, 360))
            decoded = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)

            session = LiveCameraSession(
                str(video),
                MODEL_PATH,
                spaces,
                inference_interval=2,
                loop_file=True,
                model_name=PRODUCTION_MODEL_DISPLAY_NAME,
                zones=spaces_to_zones(spaces),
            )
            session.start()
            deadline = time.time() + 30
            while time.time() < deadline:
                if session.snapshot()["inferences"] >= 2:
                    break
                time.sleep(0.05)
            session.stop()
            state = session.snapshot()
            self.assertEqual(state["status"], "stopped")
            self.assertGreaterEqual(state["inferences"], 2)
            self.assertEqual(state["counts"]["total"], 2)
            self.assertIsNotNone(state["recommendation"])

    def test_video_and_live_pages_render_without_model_dropdowns(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            iso_db = DetectionDatabase(tmp_dir / "iso.sqlite3")
            iso_cfg_dir = tmp_dir / "configurations"
            iso_cfg_dir.mkdir()
            (iso_cfg_dir / "demo-camera.json").write_text(
                __import__("json").dumps(
                    serialize_spaces([rectangle_space(((10, 10), (110, 110)), 1, zone="Main")], 640, 360),
                    indent=2,
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"PARKSIGHT_DATA_DIR": str(tmp_dir)}), \
                 patch("parksight.ui.common.DATA_DIR", tmp_dir), \
                 patch("parksight.ui.common.CONFIG_DIR", iso_cfg_dir), \
                 patch("parksight.ui.common.DB", iso_db):
                at_video = AppTest.from_file(str(ROOT / "pages" / "video_detection.py"), default_timeout=20).run()
                self.assertEqual(len(at_video.exception), 0)
                all_options = [opt for s in at_video.selectbox for opt in s.options] + [opt for r in at_video.radio for opt in r.options]
                self.assertFalse(any("MobileNet" in str(opt) or "Legacy" in str(opt) for opt in all_options))
                if (ROOT / "assets" / "parking_crop_loop.mp4").is_file():
                    self.assertTrue(any(PRODUCTION_MODEL_DISPLAY_NAME in c.value for c in at_video.caption))
                    self.assertIn("Load saved configuration", at_video.radio(key="video_coordinate_mode").options)
                else:
                    self.assertTrue(any("sample video is missing" in w.value.lower() for w in at_video.warning))

                at_live = AppTest.from_file(str(ROOT / "pages" / "live_camera.py"), default_timeout=20).run()
                self.assertEqual(len(at_live.exception), 0)
                button_labels = [b.label for b in at_live.button]
                self.assertIn("Capture initial frame from camera", button_labels)
                self.assertIn("Load saved configuration", at_live.radio(key="live_coordinate_mode").options)
                at_live.radio(key="live_mode").set_value("Sample video simulation").run()
                self.assertEqual(len(at_live.exception), 0)


if __name__ == "__main__":
    unittest.main()
