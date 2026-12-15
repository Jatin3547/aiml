from __future__ import annotations

import streamlit as st

from parksight.ui.common import DB, PRODUCTION_MODEL_NAME, clear_stale_model_session_state, production_model_status, render_counts

clear_stale_model_session_state()

st.title("Dashboard")
st.markdown("Overview")
rows = DB.rows(limit=10000)
model_path, metadata, model_error = production_model_status()
model_ready = model_path is not None and metadata is not None
input_summary = (
    f"{metadata['input_height']} × {metadata['input_width']} {metadata['color_format'].upper()}"
    if metadata
    else "Unavailable"
)

with st.container(horizontal=True):
    st.metric("Active model", PRODUCTION_MODEL_NAME, border=True, height="stretch")
    st.metric("Model status", "Ready" if model_ready else "Unavailable", border=True, height="stretch")
    st.metric("Model input", input_summary, border=True, height="stretch")
    st.metric("Detection records", len(rows), border=True, height="stretch")

if model_error:
    st.error(model_error)

st.subheader("Latest detection")
if rows:
    latest = rows[0]
    counts = {
        "total": latest["total_spaces"],
        "available": latest["available_spaces"],
        "occupied": latest["occupied_spaces"],
        "unknown": latest["unknown_spaces"],
    }
    render_counts(counts)
    zone_text = f" · Recommended zone: {latest['recommended_zone']}" if latest.get("recommended_zone") else ""
    st.caption(f"{latest['created_at']} · {latest['source']} · {latest['model']}{zone_text}")
else:
    st.info("Run an image, video, or live detection to start local history.")

st.subheader("Workflow")
st.write("Configure parking spaces → detect an image, video, or live stream with Custom CNN → review history → inspect model performance.")
st.caption("The Custom CNN classifies configured parking-space regions as vacant or occupied. It does not automatically locate parking-space boundaries.")
