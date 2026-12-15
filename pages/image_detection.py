from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from parksight.core.recommendation import recommend_zone
from parksight.core.spaces import load_spaces, map_spaces_to_image, parse_spaces, rectangle_space, spaces_to_zones, validate_spaces
from parksight.ui.common import (
    ASSETS,
    CONFIG_DIR,
    DB,
    PRODUCTION_MODEL_NAME,
    detector_for,
    render_counts,
    require_production_model,
)
from parksight.ui.coordinate_canvas import draw_spaces

st.title("Image detection")
source = st.radio("Image source", ["Sample image", "Upload image"], horizontal=True, key="image_source")
uploaded = st.file_uploader("Parking image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"], key="image_upload") if source == "Upload image" else None
image_path = ASSETS / "parkingarea.png"
raw = uploaded.getvalue() if uploaded else (image_path.read_bytes() if source == "Sample image" and image_path.is_file() else None)
image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
if image is None:
    st.warning("Upload a valid image or restore the bundled sample image.")
else:
    height, width = image.shape[:2]
    st.caption(f"Image dimensions: {width} × {height} pixels")
    spaces = []
    if source == "Sample image":
        try:
            spaces, cfg_w, cfg_h = load_spaces(ASSETS / "parking_spot_coordinates.json")
            if cfg_w and cfg_h:
                spaces, scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, width, height)
                if scaled:
                    st.info("Sample coordinates were scaled to the displayed image dimensions.")
        except (OSError, ValueError) as error:
            st.warning(f"Sample coordinates are unavailable: {error}")
    saved = sorted(CONFIG_DIR.glob("*.json")) if CONFIG_DIR.is_dir() else []
    modes = ["Draw or edit on image", *(["Load saved configuration"] if saved else []), "Upload coordinate JSON", "Numeric fallback"]
    mode = st.radio("Parking-space configuration", modes, horizontal=True, key="image_coordinate_mode")
    if mode == "Load saved configuration":
        selected = st.selectbox("Saved configuration", saved, format_func=lambda p: p.stem, key="image_saved_config")
        try:
            spaces, cfg_w, cfg_h = load_spaces(selected)
            spaces, scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, width, height)
            if scaled:
                st.info("Configuration points were scaled once to this matching-aspect image.")
        except (OSError, ValueError) as error:
            spaces = []
            st.error(f"Saved configuration could not be used: {error}")
    if mode == "Upload coordinate JSON":
        config_file = st.file_uploader("Coordinate JSON", type=["json"], key="image_coordinates")
        if config_file:
            try:
                spaces, cfg_w, cfg_h = parse_spaces(config_file.getvalue())
                spaces, scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, width, height)
                if scaled:
                    st.info("Configuration points were scaled once to this matching-aspect image.")
                if not cfg_w:
                    st.warning("Legacy coordinates have no image dimensions; verify the outlines before detection.")
            except ValueError as error:
                spaces = []
                st.error(f"Invalid coordinate JSON: {error}")
    if mode == "Numeric fallback":
        count = int(st.number_input("Parking spaces", 0, 300, len(spaces), key="image_space_count"))
        numeric = []
        for i in range(count):
            cols = st.columns(4)
            vals = [
                cols[0].number_input(f"Space {i+1} x1", 0, width, 0, key=f"ix1_{i}"),
                cols[1].number_input(f"Space {i+1} y1", 0, height, 0, key=f"iy1_{i}"),
                cols[2].number_input(f"Space {i+1} x2", 0, width, min(100, width), key=f"ix2_{i}"),
                cols[3].number_input(f"Space {i+1} y2", 0, height, min(100, height), key=f"iy2_{i}"),
            ]
            numeric.append(rectangle_space(((int(vals[0]), int(vals[1])), (int(vals[2]), int(vals[3]))), i + 1))
        spaces = numeric

    seed = json.dumps(spaces, sort_keys=True)
    canvas_key = "image_shape_canvas_" + hashlib.sha256((hashlib.sha256(raw).hexdigest() + mode + seed).encode()).hexdigest()[:12]
    if mode == "Draw or edit on image":
        spaces = draw_spaces(raw, spaces, key=canvas_key)
    # Keep IDs and zones editable regardless of how geometry was supplied.
    meta = pd.DataFrame([{"space_id": str(s["id"]), "zone": s.get("zone", "")} for s in spaces], columns=["space_id", "zone"])
    edited = st.data_editor(
        meta,
        key=f"image_space_meta_{canvas_key}",
        hide_index=True,
        num_rows="fixed",
        disabled=["space_id"],
        column_config={"space_id": st.column_config.TextColumn("Space ID", disabled=True), "zone": st.column_config.TextColumn("Zone")},
        alt="Automatically assigned parking-space IDs and editable zone assignments",
    )
    for i, row in edited.iterrows():
        spaces[i]["zone"] = str(row["zone"] or "").strip()
    errors = validate_spaces(spaces, width, height)
    if errors:
        st.error("Invalid parking spaces: " + "; ".join(f"{e['id']}: {e['error']}" for e in errors))
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), alt="Selected parking area image", width="stretch")

    model_path, model_meta = require_production_model()
    if model_meta:
        st.caption(
            f"Active model: {PRODUCTION_MODEL_NAME} "
            f"({model_meta['input_height']} × {model_meta['input_width']} {model_meta['color_format'].upper()}, "
            f"{model_meta['normalization']})"
        )
    show_confidence = st.checkbox("Show detailed confidence labels", value=False, key="image_show_confidence")
    detection_key = hashlib.sha256(
        json.dumps(
            {
                "source": source,
                "image": hashlib.sha256(raw).hexdigest() if raw else None,
                "model": PRODUCTION_MODEL_NAME,
                "show_confidence": show_confidence,
                "spaces": spaces,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if st.button("Run image detection", type="primary", disabled=not spaces or bool(errors) or model_path is None):
        try:
            detector = detector_for(str(model_path))
            result, counts, predictions = detector.annotate(image, spaces, show_confidence=show_confidence)
            recommendation = recommend_zone(predictions, spaces_to_zones(spaces))
            DB.add("image", PRODUCTION_MODEL_NAME, counts, recommendation["zone"])
            result_bytes = cv2.imencode(".png", result)[1].tobytes()
            st.session_state["image_result"] = result_bytes
            st.session_state["image_counts"] = counts
            st.session_state["image_recommendation"] = recommendation
            st.session_state["image_current_key"] = detection_key
        except Exception as error:
            st.error(f"Detection failed: {error}")
    if "image_result" in st.session_state and st.session_state.get("image_current_key") == detection_key:
        result_bytes = st.session_state["image_result"]
        st.image(result_bytes, alt="CNN output with parking-space polygon overlays", caption="Custom CNN prediction output")
        render_counts(st.session_state["image_counts"])
        st.success(st.session_state["image_recommendation"]["message"])
        st.download_button("Download processed image", result_bytes, "parksight_detection.png", "image/png")

    with st.expander("Optional per-space prediction debugging", expanded=False):
        inspect_predictions = st.checkbox("Enable crop and probability diagnostics", value=False, key="image_debug_enabled")
        if inspect_predictions and spaces and model_path is not None:
            chosen_index = st.selectbox(
                "Parking space to inspect",
                range(len(spaces)),
                format_func=lambda index: str(spaces[index]["id"]),
                key="image_debug_space",
            )
            selected_space = spaces[chosen_index]
            diagnostic = detector_for(str(model_path)).debug_space(image, selected_space)
            region = diagnostic["original_region"].copy()
            polygon = np.rint(np.asarray(diagnostic["points_in_crop"], dtype=np.float32)).astype(np.int32)
            cv2.polylines(region, [polygon], True, (255, 0, 255), 2, cv2.LINE_AA)
            st.image(
                cv2.cvtColor(region, cv2.COLOR_BGR2RGB),
                caption="Original selected region (magenta outline)",
                alt="Source image crop for the selected parking space",
                width="stretch",
            )
            st.image(
                cv2.cvtColor(diagnostic["transformed_crop"], cv2.COLOR_BGR2RGB),
                caption="Perspective-transformed crop",
                alt="Perspective-corrected parking-space crop",
                width="stretch",
            )
            probs = diagnostic["probabilities"]
            summary_df = pd.DataFrame([
                {
                    "Model": PRODUCTION_MODEL_NAME,
                    "Input": " × ".join(map(str, diagnostic["input_shape"])),
                    "Type": diagnostic["input_dtype"],
                    "Normalization": diagnostic.get("normalization", "float32 [0,1]"),
                    "Range": f"{diagnostic['input_min']:.3f} to {diagnostic['input_max']:.3f}",
                    "Vacant probability": probs["empty"],
                    "Occupied probability": probs["occupied"],
                    "Prediction": diagnostic["predicted_class"],
                    "Confidence": diagnostic["confidence"],
                }
            ])
            st.dataframe(summary_df, hide_index=True, alt="Custom CNN probabilities and tensor diagnostics for the selected parking space")
            tensor = diagnostic["model_input"]
            preview = np.clip(tensor * 255.0, 0, 255).astype(np.uint8)
            st.image(
                preview,
                caption=f"Exact {PRODUCTION_MODEL_NAME} input: 128 × 128 RGB, {diagnostic.get('normalization', 'float32 [0,1]')}",
                alt="Final normalized RGB tensor presented to the Custom CNN",
                width=240,
            )
