from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from pathlib import Path

import cv2
import streamlit as st

from parksight.core.spaces import load_spaces, map_spaces_to_image, parse_spaces, spaces_to_zones, validate_spaces
from parksight.core.video_job import VideoJob
from parksight.ui.common import (
    ASSETS,
    DB,
    PRODUCTION_MODEL_NAME,
    ROOT,
    detector_for,
    list_saved_configurations,
    render_counts,
    render_save_configuration_controls,
    render_space_metadata_editor,
    require_production_model,
)
from parksight.ui.coordinate_canvas import draw_spaces


def _probe_first_frame(cache_key: str, video_path: Path | None, input_bytes: bytes | None, suffix: str) -> dict:
    """Extract and cache the first frame and dimensions for an uploaded or sample video."""
    cache = st.session_state.setdefault("video_probe_cache", {})
    if cache_key in cache:
        return cache[cache_key]
    probe_path = video_path
    temp_probe = None
    if probe_path is None and input_bytes is not None:
        with tempfile.NamedTemporaryFile(suffix=suffix, prefix="parksight_probe_", delete=False) as temp:
            temp.write(input_bytes)
            temp_probe = Path(temp.name)
            probe_path = temp_probe
    try:
        probe = cv2.VideoCapture(str(probe_path))
        width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(probe.get(cv2.CAP_PROP_FPS) or 0.0)
        ok, first_frame = probe.read()
        probe.release()
    finally:
        if temp_probe is not None:
            temp_probe.unlink(missing_ok=True)
    frame_bytes = cv2.imencode(".png", first_frame)[1].tobytes() if ok and first_frame is not None else b""
    result = {
        "ok": bool(ok and frame_bytes),
        "frame_bytes": frame_bytes,
        "width": width,
        "height": height,
        "total_frames": max(0, total_frames),
        "fps": fps,
    }
    if len(cache) >= 4:
        cache.pop(next(iter(cache)))
    cache[cache_key] = result
    return result


st.title("Video detection")
st.caption("Mark parking spaces on the first frame of a fixed-camera video. Perspective transformation supports angled lots; moving or panning cameras are not tracked across frames.")
source_mode = st.radio("Video source", ["Sample video", "Upload custom video"], horizontal=True, key="video_source_mode")
upload = st.file_uploader("Parking video (MP4, MOV or AVI)", type=["mp4", "mov", "avi", "mkv"], key="video_upload") if source_mode == "Upload custom video" else None
sample = ASSETS / "parking_crop_loop.mp4"
video_path = sample if source_mode == "Sample video" and sample.is_file() else None
if source_mode == "Sample video" and video_path is None:
    st.warning("The bundled sample video is missing. Upload a custom video instead.")
if source_mode == "Upload custom video" and not upload:
    st.info("Upload a parking video to automatically extract its first frame and mark parking spaces.")
input_bytes = upload.getvalue() if upload else None
upload_suffix = Path(upload.name).suffix.lower() if upload and Path(upload.name).suffix else ".mp4"

if video_path is not None or input_bytes:
    media_digest = hashlib.sha256(input_bytes).hexdigest() if input_bytes is not None else f"{video_path}:{video_path.stat().st_mtime_ns}"
    probe_info = _probe_first_frame(media_digest, video_path, input_bytes, upload_suffix)
    width, height = probe_info["width"], probe_info["height"]
    if width <= 0 or height <= 0 or not probe_info["ok"]:
        st.error("Video cannot be decoded or has invalid dimensions.")
    else:
        fps_text = f" · {probe_info['fps']:.1f} FPS" if probe_info["fps"] > 0 else ""
        frames_text = f" · {probe_info['total_frames']:,} frames" if probe_info["total_frames"] > 0 else ""
        st.caption(f"First frame extracted: {width} × {height} pixels{frames_text}{fps_text}")
        spaces = []
        saved_configs = list_saved_configurations()
        config_modes = ["Draw or edit on video frame", *(["Load saved configuration"] if saved_configs else []), "Upload coordinate JSON"]
        config_mode = st.radio("Parking-space configuration", config_modes, horizontal=True, key="video_coordinate_mode")
        if config_mode == "Draw or edit on video frame" and source_mode == "Sample video":
            try:
                spaces, cfg_w, cfg_h = load_spaces(ASSETS / "parking_video_spot_coordinates.json")
                spaces, _scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, width, height)
            except (OSError, ValueError) as error:
                st.error(f"Video coordinates are unavailable: {error}")
        elif config_mode == "Load saved configuration":
            selected_cfg = st.selectbox("Saved configuration", saved_configs, format_func=lambda p: p.stem, key="video_saved_config")
            try:
                spaces, cfg_w, cfg_h = load_spaces(selected_cfg)
                spaces, scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, width, height)
                if scaled:
                    st.info("Saved configuration was scaled to match this video resolution.")
                if not cfg_w:
                    st.warning("Legacy configuration has no source dimensions; verify outlines on the video frame.")
            except (OSError, ValueError) as error:
                spaces = []
                st.error(f"Saved configuration could not be used: {error}")
        elif config_mode == "Upload coordinate JSON":
            coordinate_upload = st.file_uploader("Matching video coordinates (JSON)", type=["json"], key="video_coordinates")
            if coordinate_upload:
                try:
                    spaces, cfg_w, cfg_h = parse_spaces(coordinate_upload.getvalue())
                    spaces, scaled = map_spaces_to_image(spaces, cfg_w, cfg_h, width, height)
                    if scaled:
                        st.info("Uploaded coordinates were scaled to match this video resolution.")
                    if not cfg_w:
                        st.warning("Legacy coordinates have no source dimensions; verify them against the video frame.")
                except ValueError as error:
                    spaces = []
                    st.error(f"Invalid coordinates: {error}")

        frame_bytes = probe_info["frame_bytes"]
        seed_json = json.dumps(spaces, sort_keys=True)
        canvas_key = "video_shape_canvas_" + hashlib.sha256((media_digest + config_mode + seed_json).encode()).hexdigest()[:12]
        spaces = draw_spaces(frame_bytes, spaces, key=canvas_key)
        if spaces:
            spaces = render_space_metadata_editor(
                spaces,
                key=f"video_space_meta_{canvas_key}",
                alt="Automatically assigned video parking-space IDs and editable zones",
            )
        invalid = validate_spaces(spaces, width, height)
        if invalid:
            st.error("Invalid video parking spaces: " + "; ".join(f"{e['id']}: {e['error']}" for e in invalid))
        if not spaces:
            st.info("Use 'Draw Rectangle' above to mark one or more parking spaces on the first frame, then adjust corners if the spaces are angled.")
        with st.expander("Save or export coordinates for camera reuse", expanded=bool(spaces and not invalid and source_mode == "Upload custom video")):
            default_cfg_name = Path(upload.name).stem if upload else "video-parking-lot"
            render_save_configuration_controls(
                spaces,
                width,
                height,
                key_prefix="video",
                default_name=default_cfg_name,
                disabled=bool(invalid),
            )

        model_path, model_meta = require_production_model()
        if model_meta:
            st.caption(f"Active model: {PRODUCTION_MODEL_NAME} ({model_meta['input_height']} × {model_meta['input_width']} {model_meta['color_format'].upper()})")
        interval = st.slider("Run inference every N frames", 1, 10, 3, key="video_interval")
        max_frames = int(st.number_input("Maximum output frames (0 = entire clip)", 0, 100000, 300, 30, key="video_max_frames"))
        show_confidence = st.checkbox("Show detailed confidence labels", value=False, key="video_show_confidence")
        existing_job = st.session_state.get("video_job")
        active_job_running = existing_job is not None and existing_job.snapshot()["status"] == "running"
        if st.button("Start video processing", type="primary", disabled=active_job_running or not spaces or bool(invalid) or model_path is None):
            temp_source = False
            run_source = video_path
            if run_source is None:
                with tempfile.NamedTemporaryFile(suffix=upload_suffix, prefix="parksight_upload_", delete=False) as temp:
                    temp.write(input_bytes)
                    run_source = Path(temp.name)
                    temp_source = True
            output = ROOT / "outputs" / f"parksight_{uuid.uuid4().hex}.mp4"
            with st.spinner("Initializing Custom CNN engine..."):
                cached_detector = detector_for(str(model_path))
            job = VideoJob(
                run_source,
                output,
                model_path,
                spaces,
                interval,
                None if max_frames == 0 else max_frames,
                DB,
                "video",
                cleanup_source=temp_source,
                zones=spaces_to_zones(spaces),
                detector=cached_detector,
                show_confidence=show_confidence,
            )
            job.start()
            st.session_state["video_job"] = job
            st.rerun()


@st.fragment(run_every="500ms")
def monitor_video_job():
    job = st.session_state.get("video_job")
    if job is None:
        return
    snapshot = job.snapshot()
    target_total = min(snapshot["total_frames"], job.max_frames) if (job.max_frames and snapshot["total_frames"]) else snapshot["total_frames"]
    fps_text = f" · {snapshot['processing_fps']:.1f} FPS" if snapshot["processing_fps"] > 0 else ""
    if target_total:
        st.progress(
            min(1.0, snapshot["frames"] / target_total),
            text=f"{snapshot['stage']}: {snapshot['frames']:,} / {target_total:,} frames · {snapshot['elapsed_seconds']:.1f}s{fps_text}",
        )
    else:
        st.progress(0.0, text=f"{snapshot['stage']} · {snapshot['elapsed_seconds']:.1f}s")
    st.caption(f"Stage: {snapshot['stage']} ({snapshot['status']}) · frames processed: {snapshot['frames']:,} · elapsed: {snapshot['elapsed_seconds']:.1f}s{fps_text}")
    if snapshot["status"] == "running":
        if snapshot["counts"] and snapshot["counts"].get("total", 0) > 0:
            render_counts(snapshot["counts"])
        if snapshot["latest_frame"] is not None:
            st.image(
                cv2.cvtColor(snapshot["latest_frame"], cv2.COLOR_BGR2RGB),
                width="stretch",
                alt="Live preview of video frames with green vacant, red occupied, and amber uncertain parking outlines",
            )
        if st.button("Cancel video processing", key="cancel_video"):
            job.stop()
            st.rerun()
    if snapshot["status"] == "error":
        st.error(f"Video processing failed: {snapshot['error']}")
    if snapshot["summary"]:
        summary = snapshot["summary"]
        if snapshot["status"] == "cancelled":
            st.warning("Processing was cancelled. The playable partial output is available below.")
        else:
            st.success("Video processing complete.")
        render_counts(summary)
        recommendation = summary.get("recommendation") or {}
        if recommendation.get("message"):
            st.info(recommendation["message"])
        output_path = snapshot["output"]
        if output_path and output_path.is_file():
            video_bytes = output_path.read_bytes()
            st.video(video_bytes, alt="Processed video with parking-space predictions")
            st.download_button("Download processed video", video_bytes, "parksight_processed.mp4", "video/mp4")


monitor_video_job()
