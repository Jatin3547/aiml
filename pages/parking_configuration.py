from __future__ import annotations

import hashlib
import json
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from parksight.core.spaces import load_spaces, map_spaces_to_image, serialize_spaces, validate_spaces
from parksight.ui.common import ASSETS, CONFIG_DIR
from parksight.ui.coordinate_canvas import draw_spaces

st.title("Parking configuration")
st.write("Draw and edit parking-space outlines directly on an image. Coordinates are stored in original-image pixels.")
sample_path = ASSETS / "parkingarea.png"
saved_files = sorted(CONFIG_DIR.glob("*.json")) if CONFIG_DIR.is_dir() else []
config_choice = st.selectbox("Start from", ["New configuration", "Sample image configuration", *[p.stem for p in saved_files]])
source = st.radio("Image source", ["Sample image", "Upload image"], horizontal=True)
uploaded = st.file_uploader("Parking image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"], key="config_image") if source == "Upload image" else None
raw = uploaded.getvalue() if uploaded else (sample_path.read_bytes() if source == "Sample image" and sample_path.is_file() else None)
image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
spaces, source_width, source_height = [], None, None
if config_choice == "Sample image configuration":
    try:
        spaces, source_width, source_height = load_spaces(ASSETS / "parking_spot_coordinates.json")
    except (OSError, ValueError) as error:
        st.warning(f"Sample configuration unavailable: {error}")
elif config_choice not in ("New configuration", "Sample image configuration"):
    try:
        spaces, source_width, source_height = load_spaces(CONFIG_DIR / f"{config_choice}.json")
    except (OSError, ValueError) as error:
        st.error(f"Could not open saved configuration: {error}")
uploaded_json = st.file_uploader("Load a coordinate JSON (v2 shapes or legacy rectangles)", type=["json"], key="config_import")
if uploaded_json:
    try:
        from parksight.core.spaces import parse_spaces
        spaces, source_width, source_height = parse_spaces(uploaded_json.getvalue())
    except ValueError as error:
        spaces = []
        st.error(f"Invalid coordinate file: {error}")

if image is None:
    st.info("Choose a valid image to open the coordinate editor.")
else:
    height, width = image.shape[:2]
    st.caption(f"Source dimensions: {width} × {height} pixels")
    if spaces and source_width and source_height:
        try:
            spaces, scaled = map_spaces_to_image(spaces, source_width, source_height, width, height)
            if scaled:
                st.info("Configuration vertices were scaled once to match this image's aspect ratio.")
        except ValueError as error:
            st.error(str(error))
            spaces = []
    elif spaces:
        st.warning("This legacy coordinate file has no source dimensions. Its points are used as-is; verify them against this image.")
    initial = json.dumps(spaces, sort_keys=True)
    canvas_key = "parking_shape_canvas_" + hashlib.sha256((hashlib.sha256(raw).hexdigest() + initial).encode()).hexdigest()[:12]
    edited_spaces = draw_spaces(raw, spaces, key=canvas_key)
    # IDs and zones are ordinary editable metadata, kept separate from geometry editing.
    rows = [{"space_id": s["id"], "zone": s.get("zone", "")} for s in edited_spaces]
    metadata = pd.DataFrame(rows, columns=["space_id", "zone"])
    edited_meta = st.data_editor(metadata, key=f"space_metadata_{canvas_key}", hide_index=True, num_rows="fixed", disabled=["space_id"], column_config={"space_id": st.column_config.TextColumn("Space ID", disabled=True), "zone": st.column_config.TextColumn("Zone")}, alt="Automatically assigned parking-space IDs and editable zone assignments")
    for i, row in edited_meta.iterrows():
        edited_spaces[i]["zone"] = str(row["zone"] or "").strip()
    errors = validate_spaces(edited_spaces, width, height)
    if errors:
        st.error("Fix these spaces before saving: " + "; ".join(f"{e['id']}: {e['error']}" for e in errors))
    config_name = st.text_input("Configuration name", value="parking-lot", key="config_name")
    payload = serialize_spaces(edited_spaces, width, height)
    can_save = bool(edited_spaces) and not errors
    st.download_button("Download configuration JSON", json.dumps(payload, indent=2), f"{config_name or 'parking-config'}.json", "application/json", disabled=not can_save)
    if st.button("Save configuration locally", type="primary", disabled=not can_save):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", config_name):
            st.error("Use 1–64 letters, numbers, hyphens, or underscores for the configuration name.")
        else:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            destination = CONFIG_DIR / f"{config_name}.json"
            destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            st.success(f"Saved {len(edited_spaces)} spaces to {destination.name}.")
