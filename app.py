from __future__ import annotations

from parksight.mime_compat import ensure_mime_types

ensure_mime_types()

import streamlit as st

st.set_page_config(page_title="ParkSight | Smart Parking", page_icon=":material/local_parking:", layout="wide")
st.title("ParkSight")
st.caption("CNN based parking occupancy")

dashboard = st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True)
image = st.Page("pages/image_detection.py", title="Image detection", icon=":material/image:")
video = st.Page("pages/video_detection.py", title="Video detection", icon=":material/movie:")
live = st.Page("pages/live_camera.py", title="Live camera", icon=":material/videocam:")
configuration = st.Page("pages/parking_configuration.py", title="Parking configuration", icon=":material/crop_free:")
history = st.Page("pages/detection_history.py", title="Detection history", icon=":material/history:")
performance = st.Page("pages/model_performance.py", title="Model performance", icon=":material/analytics:")
navigation = st.navigation([dashboard, image, video, live, configuration, history, performance], position="sidebar")
navigation.run()
