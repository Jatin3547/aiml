from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from parksight.mime_compat import ensure_mime_types

ensure_mime_types()

import streamlit as st

from parksight.core.database import DetectionDatabase
from parksight.core.detector import ParkingDetector
from parksight.core.model_registry import (
    PRODUCTION_MODEL_DISPLAY_NAME,
    PRODUCTION_MODEL_RELATIVE_PATH,
    model_display_name,
    resolve_production_model,
)
from parksight.core.spaces import serialize_spaces

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
DATA_DIR = Path(os.environ.get("PARKSIGHT_DATA_DIR", ROOT / "data"))
CONFIG_DIR = DATA_DIR / "configurations"
PRODUCTION_MODEL_NAME = PRODUCTION_MODEL_DISPLAY_NAME
PRODUCTION_MODEL_PATH = ROOT / PRODUCTION_MODEL_RELATIVE_PATH
DB = DetectionDatabase(DATA_DIR / "parksight.sqlite3")

_STALE_MODEL_KEYS = (
    "image_model",
    "video_model",
    "live_model",
    "selected_model",
    "comparison_confusion_model",
    "historical_confusion_model",
    "independent_confusion_model",
)


def clear_stale_model_session_state() -> None:
    """Remove obsolete multi-model selection keys from Streamlit session state."""
    for key in _STALE_MODEL_KEYS:
        if key in st.session_state:
            del st.session_state[key]


@st.cache_resource
def detector_for(path: str) -> ParkingDetector:
    detector = ParkingDetector(Path(path), PRODUCTION_MODEL_DISPLAY_NAME)
    detector.warmup()
    return detector


def production_model_status() -> tuple[Path | None, dict[str, Any] | None, str | None]:
    """Return (model_path, metadata, error_message) for the active Custom CNN."""
    return resolve_production_model(ROOT)


def require_production_model() -> tuple[Path, dict[str, Any]] | tuple[None, None]:
    """Clear stale model state and return the validated Custom CNN, or render an error."""
    clear_stale_model_session_state()
    model_path, metadata, error = production_model_status()
    if error or model_path is None or metadata is None:
        st.error(error or "Production Custom CNN model is unavailable.")
        return None, None
    return model_path, metadata


def render_counts(counts: dict) -> None:
    occupied, available = counts.get("occupied", 0), counts.get("available", 0)
    occupancy = occupied / max(1, occupied + available)
    with st.container(horizontal=True):
        st.metric("Total spaces", counts.get("total", 0), border=True)
        st.metric("Available", available, border=True)
        st.metric("Occupied", occupied, border=True)
        st.metric("Unknown", counts.get("unknown", 0), border=True)
        st.metric("Occupancy", f"{occupancy:.0%}", border=True)


def display_name(path: Path) -> str:
    return model_display_name(path)


def list_saved_configurations() -> list[Path]:
    """Return locally saved parking configuration JSON files sorted by name."""
    return sorted(CONFIG_DIR.glob("*.json")) if CONFIG_DIR.is_dir() else []


def render_space_metadata_editor(spaces: list[dict[str, Any]], *, key: str, alt: str = "Parking-space IDs and editable zones") -> list[dict[str, Any]]:
    """Render an inline table for editing optional parking zones without altering IDs."""
    meta = pd.DataFrame([{"space_id": str(s["id"]), "zone": s.get("zone", "")} for s in spaces], columns=["space_id", "zone"])
    edited = st.data_editor(
        meta,
        key=key,
        hide_index=True,
        num_rows="fixed",
        disabled=["space_id"],
        column_config={"space_id": st.column_config.TextColumn("Space ID", disabled=True), "zone": st.column_config.TextColumn("Zone")},
        alt=alt,
    )
    for i, row in edited.iterrows():
        spaces[i]["zone"] = str(row["zone"] or "").strip()
    return spaces


def render_save_configuration_controls(
    spaces: list[dict[str, Any]],
    width: int,
    height: int,
    *,
    key_prefix: str,
    default_name: str,
    disabled: bool = False,
) -> None:
    """Allow downloading or saving marked parking-space coordinates for reuse."""
    config_name = st.text_input("Configuration name (for fixed-camera reuse)", default_name, key=f"{key_prefix}_config_name")
    clean_name = config_name.strip()
    valid_name = bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", clean_name))
    payload = json.dumps(serialize_spaces(spaces, width, height), indent=2) if spaces and width > 0 and height > 0 else "{}"
    with st.container(horizontal=True):
        st.download_button(
            "Download configuration JSON",
            payload,
            f"{clean_name or default_name}.json",
            "application/json",
            key=f"{key_prefix}_download_config",
            disabled=disabled or not spaces,
        )
        if st.button("Save configuration locally", key=f"{key_prefix}_save_config", disabled=disabled or not spaces):
            if not valid_name:
                st.error("Use 1-64 letters, digits, underscores, or hyphens for the configuration name.")
            else:
                CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                target = CONFIG_DIR / f"{clean_name}.json"
                target.write_text(payload, encoding="utf-8")
                st.success(f"Saved configuration to {target.name}. You can reload it for future videos or streams from the same camera.")
