from __future__ import annotations

import csv
import io
from datetime import date

import pandas as pd
import streamlit as st

from parksight.ui.common import DB

st.title("Detection history")
rows = DB.rows(limit=10000)
if not rows:
    st.info("No detections have been recorded yet.")
    st.download_button("Download empty CSV", DB.csv(), "parksight_history.csv", "text/csv")
    st.stop()
frame = pd.DataFrame(rows)
frame["created_at"] = pd.to_datetime(frame["created_at"], errors="coerce", utc=True)
with st.container(border=True):
    date_range = st.date_input("Date range", value=(date.today().replace(day=1), date.today()), key="history_dates")
    models = st.multiselect("Detection model", sorted(frame["model"].dropna().unique()), key="history_models")
    sources = st.multiselect("Input source", sorted(frame["source"].dropna().unique()), key="history_sources")
    zones = st.multiselect("Recommended zone", sorted(frame["recommended_zone"].dropna().astype(str).unique()), key="history_zones")
filtered = frame.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    if date_range[0]:
        filtered = filtered[filtered["created_at"].dt.date >= date_range[0]]
    if date_range[1]:
        filtered = filtered[filtered["created_at"].dt.date <= date_range[1]]
if models:
    filtered = filtered[filtered["model"].isin(models)]
if sources:
    filtered = filtered[filtered["source"].isin(sources)]
if zones:
    filtered = filtered[filtered["recommended_zone"].astype(str).isin(zones)]
st.caption(f"Showing {len(filtered)} of {len(frame)} detections")
if filtered.empty:
    st.info("No detections match these filters.")
else:
    with st.container(horizontal=True):
        st.metric("Records", len(filtered), border=True)
        st.metric("Mean available spaces", f"{filtered['available_spaces'].mean():.1f}", border=True)
        st.metric("Mean occupancy", f"{filtered['occupancy_pct'].mean():.1f}%", border=True)
    trend = filtered.sort_values("created_at").set_index("created_at")[["available_spaces", "occupied_spaces"]]
    st.line_chart(trend, x_label="Detection time", y_label="Spaces", alt="Available and occupied parking counts across filtered detections")
    visible = filtered.sort_values("created_at", ascending=False).copy()
    visible["created_at"] = visible["created_at"].astype(str)
    st.dataframe(visible, hide_index=True, alt="Filtered detection records with timestamp, model, source, occupancy and recommendation")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(filtered.sort_values("created_at", ascending=False).drop(columns=[]).to_dict(orient="records"))
    st.download_button("Download filtered CSV", buffer.getvalue(), "parksight_history_filtered.csv", "text/csv")
