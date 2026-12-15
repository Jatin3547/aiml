from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import streamlit as st

from parksight.core.live_camera import LiveCameraSession, capture_initial_frame, open_capture
from parksight.core.spaces import load_spaces, map_spaces_to_image, normalize_spaces, parse_spaces, rectangle_space, spaces_to_zones, validate_spaces
from parksight.ui.common import (
    ASSETS,
    DB,
    PRODUCTION_MODEL_NAME,
    detector_for,
    list_saved_configurations,
    render_counts,
    render_save_configuration_controls,
    render_space_metadata_editor,
    require_production_model,
)
from parksight.ui.coordinate_canvas import draw_spaces

st.title("Live camera")
st.write("Capture an initial camera frame, mark parking spaces once, and run continuous occupancy detection in a worker thread. Designed for stationary cameras; moving or panning cameras are not tracked across frames.")
mode = st.radio("Frame source", ["Camera or IP stream", "Sample video simulation"], horizontal=True, key="live_mode")
loop_file = mode == "Sample video simulation"
frame_bytes = None
spaces, config_width, config_height, zones = [], None, None, None
invalid: list[dict] = []

if loop_file:
    source = str(ASSETS / "parking_crop_loop.mp4")
    try:
        frame_bytes, config_width, config_height = capture_initial_frame(source, loop_file=True)
        spaces, source_width, source_height = load_spaces(ASSETS / "parking_video_spot_coordinates.json")
        if source_width and source_height:
            spaces, _scaled = map_spaces_to_image(spaces, source_width, source_height, config_width, config_height)
    except (OSError, ValueError, RuntimeError) as error:
        spaces = []
        st.error(f"Sample simulation setup failed: {error}")
    zones = spaces_to_zones(spaces) or None
    st.info("Sample video is sent through the continuous pipeline; this is not a physical camera test.")
else:
    source = st.text_input("Camera index or IP stream URL", "0", key="live_source")
    cap_col, clear_col = st.columns([2, 1])
    if cap_col.button("Capture initial frame from camera", key="live_capture_frame"):
        try:
            captured_bytes, cap_w, cap_h = capture_initial_frame(source)
            st.session_state["live_captured_frame"] = {
                "source": source,
                "image_bytes": captured_bytes,
                "width": cap_w,
                "height": cap_h,
            }
            st.success(f"Captured {cap_w} × {cap_h} initial frame from camera source '{source}'. Mark parking spaces below.")
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not capture frame from '{source}': {error}")
    captured = st.session_state.get("live_captured_frame")
    if captured and clear_col.button("Clear captured frame", key="live_clear_captured"):
        st.session_state.pop("live_captured_frame", None)
        captured = None
    calibration_upload = st.file_uploader("Or upload calibration image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"], key="live_calibration_image")
    if calibration_upload:
        raw = calibration_upload.getvalue()
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            st.error("The uploaded calibration image could not be decoded.")
        else:
            config_height, config_width = decoded.shape[:2]
            frame_bytes = raw
            st.caption(f"Calibration image: {config_width} × {config_height} pixels")
    elif captured:
        if captured["source"] != source:
            st.warning(f"Showing frame captured from '{captured['source']}'. Capture again if switching to '{source}'.")
        else:
            st.caption(f"Captured camera frame: {captured['width']} × {captured['height']} pixels")
        frame_bytes = captured["image_bytes"]
        config_width, config_height = captured["width"], captured["height"]
    else:
        st.info("Click 'Capture initial frame from camera' above (or upload a calibration image / saved JSON) to mark parking spaces.")

    saved_configs = list_saved_configurations()
    config_modes = ["Draw or edit on frame", *(["Load saved configuration"] if saved_configs else []), "Upload coordinate JSON", "Numeric fallback"]
    config_mode = st.radio("Parking-space configuration", config_modes, horizontal=True, key="live_coordinate_mode")
    if config_mode == "Load saved configuration":
        selected_cfg = st.selectbox("Saved configuration", saved_configs, format_func=lambda p: p.stem, key="live_saved_config")
        try:
            spaces, cfg_w, cfg_h = load_spaces(selected_cfg)
            if config_width and config_height:
                spaces, scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, config_width, config_height)
                if scaled:
                    st.info("Saved configuration was scaled to match the camera frame.")
                if not cfg_w:
                    st.warning("Legacy configuration has no source dimensions; verify outlines on the frame.")
            else:
                config_width, config_height = cfg_w, cfg_h
        except (OSError, ValueError) as error:
            spaces = []
            st.error(f"Saved configuration could not be used: {error}")
    elif config_mode == "Upload coordinate JSON":
        camera_config = st.file_uploader("Camera coordinate JSON", type=["json"], key="live_coordinates")
        if camera_config:
            try:
                spaces, cfg_w, cfg_h = parse_spaces(camera_config.getvalue())
                if config_width and config_height:
                    spaces, scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, config_width, config_height)
                    if scaled:
                        st.info("Uploaded configuration was scaled to match the camera frame.")
                    if not cfg_w:
                        st.warning("Legacy configuration has no source dimensions; verify outlines on the frame.")
                else:
                    config_width, config_height = cfg_w, cfg_h
            except (ValueError, TypeError, AttributeError) as error:
                spaces = []
                st.error(f"Invalid camera configuration: {error}")
    elif config_mode == "Numeric fallback":
        max_w = int(config_width or 10000)
        max_h = int(config_height or 10000)
        count = int(st.number_input("Configured spaces", 0, 300, 0, key="live_space_count"))
        for i in range(count):
            cols = st.columns(4)
            vals = [
                cols[0].number_input(f"Space {i+1} x1", 0, max_w, 0, key=f"lx1_{i}"),
                cols[1].number_input(f"Space {i+1} y1", 0, max_h, 0, key=f"ly1_{i}"),
                cols[2].number_input(f"Space {i+1} x2", 0, max_w, min(100, max_w), key=f"lx2_{i}"),
                cols[3].number_input(f"Space {i+1} y2", 0, max_h, min(100, max_h), key=f"ly2_{i}"),
            ]
            spaces.append(rectangle_space(((int(vals[0]), int(vals[1])), (int(vals[2]), int(vals[3]))), i + 1))

if frame_bytes is not None:
    seed_json = json.dumps(spaces, sort_keys=True)
    canvas_prefix = "live_sample_canvas_" if loop_file else "live_shape_canvas_"
    canvas_key = canvas_prefix + hashlib.sha256((hashlib.sha256(frame_bytes).hexdigest() + seed_json).encode()).hexdigest()[:12]
    spaces = draw_spaces(frame_bytes, spaces, key=canvas_key)
    if spaces:
        spaces = render_space_metadata_editor(spaces, key=f"live_space_meta_{canvas_key}", alt="Camera parking-space IDs and editable zones")
        zones = spaces_to_zones(spaces) or None
    if config_width and config_height:
        invalid = validate_spaces(spaces, config_width, config_height)
        if invalid:
            st.error("Invalid camera parking spaces: " + "; ".join(f"{item['id']}: {item['error']}" for item in invalid))
        if not loop_file:
            with st.expander("Save or export camera configuration", expanded=bool(spaces and not invalid)):
                render_save_configuration_controls(spaces, config_width, config_height, key_prefix="live", default_name="camera-parking-lot", disabled=bool(invalid))
elif spaces:
    zones = spaces_to_zones(spaces) or None

interval = st.slider("Inference every N frames", 1, 30, 3, key="live_interval")
show_confidence = st.checkbox("Show detailed confidence labels", value=False, key="live_show_confidence")
model_path, model_meta = require_production_model()
if model_meta:
    st.caption(f"Active model: {PRODUCTION_MODEL_NAME} ({model_meta['input_height']} × {model_meta['input_width']} {model_meta['color_format'].upper()})")
session = st.session_state.get("live_camera_session")
start_col, stop_col = st.columns(2)
if start_col.button("Start camera", type="primary", disabled=not spaces or bool(invalid) or model_path is None):
    try:
        LiveCameraSession.validate_source(source, loop_file=loop_file)
        capture = open_capture(source if loop_file else (int(source) if source.isdigit() else source))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok or frame is None:
            st.error("Camera or stream could not be opened.")
        else:
            try:
                active_spaces, _scaled = map_spaces_to_image(normalize_spaces(spaces), config_width, config_height, frame.shape[1], frame.shape[0])
            except ValueError as error:
                st.error(str(error))
                active_spaces = []
            invalid = validate_spaces(active_spaces, frame.shape[1], frame.shape[0])
            if invalid:
                st.error("Invalid camera spaces: " + "; ".join(f"{item['id']}: {item['error']}" for item in invalid))
            elif active_spaces:
                cached_detector = detector_for(str(model_path))
                session = LiveCameraSession(
                    source,
                    model_path,
                    active_spaces,
                    interval,
                    loop_file=loop_file,
                    model_name=PRODUCTION_MODEL_NAME,
                    zones=zones or spaces_to_zones(active_spaces) or None,
                    detector=cached_detector,
                    show_confidence=show_confidence,
                )
                st.session_state["live_history_recorded"] = False
                session.start()
                st.session_state["live_camera_session"] = session
                st.rerun()
    except ValueError as error:
        st.error(str(error))
if stop_col.button("Stop camera", disabled=session is None or session.snapshot()["status"] in {"stopped", "error"}):
    session.stop()
    state = session.snapshot()
    if state["counts"] and not st.session_state.get("live_history_recorded"):
        DB.add("live", session.model_name, state["counts"], (state["recommendation"] or {}).get("zone"))
        st.session_state["live_history_recorded"] = True
    st.rerun()


@st.fragment(run_every="500ms")
def monitor_live_camera():
    current = st.session_state.get("live_camera_session")
    if current is None:
        st.info("Camera is stopped.")
        return
    state = current.snapshot()
    st.caption(f"Connection: {state['status']} · frames: {state['frames_read']} · inferences: {state['inferences']} · elapsed: {state['elapsed_seconds']:.1f}s")
    if state["error"]:
        st.error(state["error"])
    if state["frame"] is not None:
        st.image(cv2.cvtColor(state["frame"], cv2.COLOR_BGR2RGB), alt="Latest continuous camera frame with parking-space occupancy overlays", width="stretch")
        if state["counts"]:
            render_counts(state["counts"])
        if state["recommendation"]:
            st.success(state["recommendation"]["message"])


monitor_live_camera()
