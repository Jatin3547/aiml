from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from parksight.core.database import DetectionDatabase
from parksight.core.detector import ParkingDetector
from parksight.core.recommendation import recommend_zone
from parksight.core.video_processor import process_video

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATABASE = DetectionDatabase(ROOT / "data" / "parksight.sqlite3")


@st.cache_resource
def detector_for(model_path: str) -> ParkingDetector:
    return ParkingDetector(Path(model_path))


def model_files() -> list[Path]:
    if not MODEL_DIR.is_dir():
        return []
    return sorted((*MODEL_DIR.glob("*.keras"), *MODEL_DIR.glob("*.h5")))


def parse_rectangles(raw: str, width: int, height: int):
    from parksight.core.coordinates import validate_coordinates

    data = json.loads(raw or "[]")
    if isinstance(data, dict):
        data = data.get("coordinates", [])
    if not isinstance(data, list):
        raise ValueError("Coordinates must be a JSON list of rectangles.")
    rectangles = []
    for index, item in enumerate(data, 1):
        try:
            (x1, y1), (x2, y2) = item
            values = (x1, y1, x2, y2)
            if any(isinstance(value, bool) for value in values):
                raise ValueError
            if any(not isinstance(value, (int, float)) or int(value) != value for value in values):
                raise ValueError
            x1, y1, x2, y2 = (int(value) for value in values)
        except (TypeError, ValueError):
            raise ValueError(f"Rectangle {index} must be [[x1, y1], [x2, y2]].") from None
        rectangles.append(((x1, y1), (x2, y2)))
    invalid = validate_coordinates(rectangles, width, height)
    if invalid:
        raise ValueError(f"Rectangle(s) {', '.join(map(str, invalid))} are outside the uploaded media dimensions ({width} × {height}).")
    return rectangles


def parse_zones(raw: str, count: int) -> dict[str, list[int]]:
    if not raw.strip():
        return {"All spaces": list(range(count))}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Zones must be a JSON object whose values are lists of 1-based space numbers.")
    zones = {}
    for name, indexes in data.items():
        if not isinstance(indexes, list) or any(not isinstance(i, int) or isinstance(i, bool) for i in indexes):
            raise ValueError(f"Zone {name!r} must contain a list of whole-number space IDs.")
        if any(i < 1 or i > count for i in indexes):
            raise ValueError(f"Zone {name!r} includes a space ID outside 1 through {count}.")
        if len(set(indexes)) != len(indexes):
            raise ValueError(f"Zone {name!r} contains duplicate space IDs.")
        zones[str(name)] = [i - 1 for i in indexes]
    return zones


def selected_model(files: list[Path]) -> Path | None:
    if not files:
        st.info("No trained model is included. Train one from your licensed dataset; see Models & setup for steps.")
        return None
    labels = [str(path.relative_to(ROOT)) for path in files]
    choice = st.selectbox("Trained model", labels, key="model_choice")
    return ROOT / choice


def show_counts(counts: dict[str, int]) -> None:
    with st.container(horizontal=True):
        st.metric("Configured spaces", counts["total"], border=True)
        st.metric("Available", counts["available"], border=True)
        st.metric("Occupied", counts["occupied"], border=True)
        st.metric("Unknown", counts["unknown"], border=True)


def render_image(models: list[Path]) -> None:
    st.header("Image detection")
    upload = st.file_uploader("Upload a parking image", type=["jpg", "jpeg", "png"], key="parking_image")
    if upload is None:
        st.info("Upload an image to begin. Sample images are not bundled in this release.")
        return
    image = cv2.imdecode(np.frombuffer(upload.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("This image could not be decoded. Choose a valid JPG or PNG file.")
        return
    height, width = image.shape[:2]
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), alt="Uploaded parking lot awaiting space configuration")
    coordinate_json = st.text_area(
        "Parking-space rectangles (JSON)",
        value="[]",
        help="Use pixel coordinates in the uploaded image: [[[x1, y1], [x2, y2]], ...].",
        key="image_coordinates",
    )
    st.download_button("Download these coordinates", coordinate_json, "parking_coordinates.json", "application/json")
    zone_json = st.text_area(
        "Zones (optional JSON)",
        value="",
        help='Example: {"North row": [1, 2], "South row": [3, 4]}. IDs start at 1.',
        key="image_zones",
    )
    model_path = selected_model(models)
    if not st.button("Run image detection", type="primary", disabled=model_path is None, key="run_image"):
        return
    try:
        rectangles = parse_rectangles(coordinate_json, width, height)
        if not rectangles:
            st.warning("Add at least one parking-space rectangle before running detection.")
            return
        zones = parse_zones(zone_json, len(rectangles))
        detector = detector_for(str(model_path))
        annotated, counts, predictions = detector.annotate(image, rectangles)
        recommendation = recommend_zone(predictions, zones)
    except (ValueError, json.JSONDecodeError, OSError, ImportError, RuntimeError) as error:
        st.error(f"Detection could not run: {error}")
        return
    DATABASE.add("image", detector.model_name, counts, recommendation["zone"])
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), alt="Parking spaces labeled vacant, occupied, or invalid")
    show_counts(counts)
    st.info(recommendation["message"])
    encoded = cv2.imencode(".png", annotated)[1].tobytes()
    st.download_button("Download annotated image", encoded, "parksight_detection.png", "image/png")


def render_video(models: list[Path]) -> None:
    st.header("Video detection")
    upload = st.file_uploader("Upload an MP4 parking video", type=["mp4"], key="parking_video")
    if upload is None:
        st.info("Upload a video to begin. Sample video files are not bundled in this release.")
        return
    coordinate_json = st.text_area(
        "Parking-space rectangles (JSON)",
        value="[]",
        help="Coordinates use pixels from the video frame size.",
        key="video_coordinates",
    )
    frame_interval = st.slider("Run inference every N frames", min_value=1, max_value=10, value=3)
    max_frames = st.number_input("Maximum frames to process (0 = all)", min_value=0, max_value=100000, value=300, step=30)
    model_path = selected_model(models)
    if not st.button("Process video", type="primary", disabled=model_path is None, key="run_video"):
        return
    try:
        with tempfile.TemporaryDirectory(prefix="parksight-") as temp_dir:
            source = Path(temp_dir) / "upload.mp4"
            output = Path(temp_dir) / "processed.mp4"
            source.write_bytes(upload.getvalue())
            capture = cv2.VideoCapture(str(source))
            if not capture.isOpened():
                raise ValueError("The uploaded MP4 could not be opened.")
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            capture.release()
            rectangles = parse_rectangles(coordinate_json, width, height)
            if not rectangles:
                raise ValueError("Add at least one parking-space rectangle before processing video.")
            detector = detector_for(str(model_path))
            progress = st.progress(0.0, text="Processing video")
            summary = process_video(
                source,
                output,
                detector,
                rectangles,
                frame_interval=frame_interval,
                max_frames=None if max_frames == 0 else int(max_frames),
                progress=lambda done, total: progress.progress(min(1.0, done / max(1, total)), text=f"Processed {done} of {total} frames"),
            )
            result = output.read_bytes()
    except (ValueError, json.JSONDecodeError, OSError, ImportError, RuntimeError) as error:
        st.error(f"Video processing could not run: {error}")
        return
    DATABASE.add("video", detector.model_name, summary, None)
    st.video(result, alt="Processed parking video with occupancy labels on configured spaces")
    st.json(summary)
    st.download_button("Download processed video", result, "parksight_processed.mp4", "video/mp4")


def render_live(models: list[Path]) -> None:
    st.header("Live camera")
    st.caption("For a fixed camera, configure rectangles in pixel coordinates for its frame size.")
    model_path = selected_model(models)
    source = st.text_input("Camera index or stream URL", value="0")
    coordinate_json = st.text_area("Parking-space rectangles (JSON)", value="[]", key="live_coordinates")
    if not st.button("Capture one frame", disabled=model_path is None, key="capture_frame"):
        return
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        st.error("The camera or stream could not provide a frame.")
        return
    try:
        rectangles = parse_rectangles(coordinate_json, frame.shape[1], frame.shape[0])
        detector = detector_for(str(model_path))
        annotated, counts, predictions = detector.annotate(frame, rectangles)
    except (ValueError, json.JSONDecodeError, OSError, ImportError, RuntimeError) as error:
        st.error(f"Frame detection could not run: {error}")
        return
    recommendation = recommend_zone(predictions)
    DATABASE.add("camera", detector.model_name, counts, recommendation["zone"])
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), alt="Camera frame with parking space occupancy labels")
    show_counts(counts)
    st.info(recommendation["message"])


def render_history() -> None:
    st.header("Detection history")
    rows = DATABASE.rows()
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Recent local parking detection records")
    st.download_button("Export history as CSV", DATABASE.csv(), "parksight_history.csv", "text/csv")
    st.caption("History is stored locally in data/parksight.sqlite3 and is excluded from Git.")


def render_setup() -> None:
    st.header("Models & setup")
    st.write("This publication contains no pretrained model, sample media, or dataset. It does not download weights automatically.")
    st.subheader("Train MobileNetV2 from your own data")
    st.code(
        "data/mobilenet/train/empty/\n"
        "data/mobilenet/train/occupied/\n"
        "data/mobilenet/val/empty/\n"
        "data/mobilenet/val/occupied/",
        language="text",
    )
    st.code("uv run python training/train_mobilenet.py --data-dir data/mobilenet --output models/mobilenetv2.keras")
    st.write("Only use image data whose terms permit your intended training and use. Keep camera sessions separated between train and validation.")
    st.subheader("Evaluate a held-out test set")
    st.code(
        "data/test/empty/\n"
        "data/test/occupied/\n"
        "uv run python training/evaluate_models.py --test-dir data/test --model models/mobilenetv2.keras",
        language="text",
    )
    st.write("Evaluation reports metrics computed from the supplied test images. No accuracy is claimed until you run it.")


def main() -> None:
    st.set_page_config(page_title="ParkSight parking detection", page_icon="🅿️", layout="wide")
    st.title("ParkSight")
    st.caption("CNN-based parking-space classification for user-provided images, video, and camera frames.")
    models = model_files()
    view = st.sidebar.radio(
        "Workspace",
        ["Image detection", "Video detection", "Live camera", "History", "Models & setup"],
        key="workspace",
    )
    if view == "Image detection":
        render_image(models)
    elif view == "Video detection":
        render_video(models)
    elif view == "Live camera":
        render_live(models)
    elif view == "History":
        render_history()
    else:
        render_setup()


if __name__ == "__main__":
    main()
