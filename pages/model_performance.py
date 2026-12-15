from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from parksight.ui.common import (
    DATA_DIR,
    PRODUCTION_MODEL_NAME,
    ROOT,
    detector_for,
    require_production_model,
)

st.title("Model performance")
st.write("Architecture, training history, and measured held-out evaluation metrics for the active **Custom CNN** model.")

model_path, metadata = require_production_model()
if model_path is None or metadata is None:
    st.stop()

EVAL_DIR = (DATA_DIR / "evaluation") if (DATA_DIR / "evaluation").is_dir() else (ROOT / "data" / "evaluation")
HISTORY_PATH = ROOT / "models" / "custom_cnn_colab_v3.history.json"
CONFIG_PATH = ROOT / "models" / "custom_cnn_colab_v3.config.json"
DATASET_SUMMARY_PATH = EVAL_DIR / "dataset_summary.json"
INDEP_EVAL_PATH = EVAL_DIR / "evaluation_results_independent.json"
HIST_EVAL_PATH = EVAL_DIR / "evaluation_results_historical.json"
LOCAL_BENCHMARK_PATH = EVAL_DIR / "local_cpu_benchmark.json"
PIPELINE_AUDIT_PATH = EVAL_DIR / "application_pipeline_audit.json"


def _load_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _select_custom_cnn_record(records: list[dict] | None) -> dict | None:
    if not isinstance(records, list):
        return None
    for item in records:
        if Path(str(item.get("model", ""))).name.lower() == "custom_cnn_colab_v3.keras":
            return item
    return None


@st.cache_data
def _read_model_param_count(path_str: str) -> int:
    return int(detector_for(path_str).model.count_params())


history_data = _load_json(HISTORY_PATH) or {}
config_data = _load_json(CONFIG_PATH) or metadata.get("training_configuration", {})
dataset_summary = _load_json(DATASET_SUMMARY_PATH)
indep_record = _select_custom_cnn_record(_load_json(INDEP_EVAL_PATH))
if indep_record is None:
    indep_record = _select_custom_cnn_record(_load_json(DATA_DIR / "model_comparison_independent.json"))
hist_record = _select_custom_cnn_record(_load_json(HIST_EVAL_PATH))
local_benchmark = _load_json(LOCAL_BENCHMARK_PATH)
pipeline_audit = _load_json(PIPELINE_AUDIT_PATH)

train_acc_list = history_data.get("accuracy", [])
val_acc_list = history_data.get("val_accuracy", [])
best_train_acc = max(train_acc_list) if train_acc_list else None
best_val_acc = max(val_acc_list) if val_acc_list else metadata.get("evaluation_metrics", {}).get("best_val_accuracy")
param_count = _read_model_param_count(str(model_path))
model_bytes = model_path.stat().st_size

# Top-level accuracy distinction (Training vs Validation vs Historical Test vs Independent Test)
with st.container(horizontal=True):
    st.metric(
        "Highest training accuracy",
        f"{best_train_acc:.2%}" if best_train_acc is not None else "N/A",
        border=True,
        height="stretch",
    )
    st.metric(
        "Highest validation accuracy",
        f"{best_val_acc:.2%}" if best_val_acc is not None else "N/A",
        border=True,
        height="stretch",
    )
    st.metric(
        "Independent test accuracy",
        f"{indep_record['accuracy']:.2%}" if indep_record else "N/A",
        border=True,
        height="stretch",
    )
    st.metric(
        "Historical test accuracy",
        f"{hist_record['accuracy']:.2%}" if hist_record else "N/A",
        border=True,
        height="stretch",
    )

st.info(
    "Training, validation, historical testing (6,413 CNRPark Camera B patches), and independent testing "
    "(11,998 unseen-camera / unseen-lot patches) measure the **base binary Custom CNN checkpoint** on single pre-cropped patches. "
    "The 98.51% independent testing accuracy was measured in Colab on that raw CNN classifier (not stored locally for re-run) "
    "and differs from the updated application-level pipeline (which adds orientation verification, a 0.35–0.50 Uncertain/Blocked tier, "
    "and neighbor-boundary obstruction checks). Identical accuracy is not guaranteed in every real-world parking lot, lighting condition, or camera angle.",
    icon=":material/info:",
)

# Model architecture & specification
st.subheader("Architecture and input specification")
st.table(
    {
        "Display name": PRODUCTION_MODEL_NAME,
        "Model artifact": f"`{model_path.name}` ({model_bytes:,} bytes / {model_bytes / 1024:.1f} KB)",
        "Architecture": str(metadata.get("architecture", "Custom CNN")),
        "Total parameters": f"{param_count:,}",
        "Input shape": f"{metadata['input_height']} × {metadata['input_width']} × {metadata['input_channels']} ({metadata['color_format'].upper()})",
        "Input dtype & normalization": f"{metadata['input_dtype']}, {metadata['normalization']} (embedded preprocessing: {metadata['embedded_preprocessing']})",
        "Output classes": ", ".join(metadata.get("class_order", ["empty", "occupied"])),
        "Training setup": (
            f"{config_data.get('epochs_completed', '?')} epochs · batch size {config_data.get('batch_size', '?')} · "
            f"{str(config_data.get('optimizer', 'adamw')).upper()} (lr={config_data.get('learning_rate', '?')})"
        ),
    },
    border="horizontal",
    width="content",
)

# Training & validation history graphs
if train_acc_list and val_acc_list:
    st.subheader("Training and validation curves")
    epochs = list(range(1, len(train_acc_list) + 1))
    history_df = pd.DataFrame(
        {
            "Epoch": [str(e) for e in epochs],
            "Training accuracy": history_data.get("accuracy", []),
            "Validation accuracy": history_data.get("val_accuracy", []),
            "Training loss": history_data.get("loss", []),
            "Validation loss": history_data.get("val_loss", []),
        }
    )
    acc_col, loss_col = st.columns(2)
    with acc_col:
        st.echarts_chart(
            {
                "title": {"text": "Accuracy by epoch"},
                "legend": {"bottom": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": history_df[["Epoch", "Training accuracy", "Validation accuracy"]]},
                "xAxis": {"type": "category", "name": "Epoch"},
                "yAxis": {"type": "value", "min": 0.8, "max": 1.0, "axisLabel": {"formatter": "percent"}},
                "series": [
                    {"type": "line", "name": "Training accuracy", "encode": {"x": "Epoch", "y": "Training accuracy"}},
                    {"type": "line", "name": "Validation accuracy", "encode": {"x": "Epoch", "y": "Validation accuracy"}},
                ],
            },
            alt="Training and validation accuracy across 15 epochs, reaching 98.36% train and 96.91% validation",
        )
    with loss_col:
        st.echarts_chart(
            {
                "title": {"text": "Loss by epoch"},
                "legend": {"bottom": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                "dataset": {"source": history_df[["Epoch", "Training loss", "Validation loss"]]},
                "xAxis": {"type": "category", "name": "Epoch"},
                "yAxis": {"type": "value"},
                "series": [
                    {"type": "line", "name": "Training loss", "encode": {"x": "Epoch", "y": "Training loss"}},
                    {"type": "line", "name": "Validation loss", "encode": {"x": "Epoch", "y": "Validation loss"}},
                ],
            },
            alt="Training and validation cross-entropy loss across 15 epochs",
        )


def _render_eval_split(record: dict, split_description: str) -> None:
    st.caption(split_description)
    with st.container(horizontal=True):
        st.metric("Accuracy", f"{record['accuracy']:.4%}", border=True, height="stretch")
        st.metric("Balanced accuracy", f"{record['balanced_accuracy']:.4%}", border=True, height="stretch")
        st.metric("Macro F1", f"{record['macro_f1']:.6f}", border=True, height="stretch")
        st.metric(
            "False vacant",
            f"{record['false_vacant_count']} ({record['false_vacant_rate']:.2%})",
            border=True,
            height="stretch",
        )
        st.metric(
            "False occupied",
            f"{record['false_occupied_count']} ({record['false_occupied_rate']:.2%})",
            border=True,
            height="stretch",
        )

    class_df = pd.DataFrame(
        [
            {
                "Class": "Vacant (empty)",
                "Precision": record["empty_precision"],
                "Recall": record["empty_recall"],
                "F1-score": record["empty_f1"],
                "Support": record["empty_support"],
            },
            {
                "Class": "Occupied",
                "Precision": record["occupied_precision"],
                "Recall": record["occupied_recall"],
                "F1-score": record["occupied_f1"],
                "Support": record["occupied_support"],
            },
            {
                "Class": "Macro average",
                "Precision": record["macro_precision"],
                "Recall": record["macro_recall"],
                "F1-score": record["macro_f1"],
                "Support": record["image_count"],
            },
        ]
    )
    tbl_col, cm_col = st.columns([3, 2])
    with tbl_col:
        st.subheader("Class-specific metrics")
        st.dataframe(
            class_df,
            hide_index=True,
            column_config={
                "Precision": st.column_config.NumberColumn(format="%.4f"),
                "Recall": st.column_config.NumberColumn(format="%.4f"),
                "F1-score": st.column_config.NumberColumn(format="%.4f"),
                "Support": st.column_config.NumberColumn(format="%d"),
            },
            alt="Class-specific precision, recall, F1-score, and support for Custom CNN",
        )
    with cm_col:
        st.subheader("Confusion matrix")
        cm_df = pd.DataFrame(
            record["confusion_matrix"],
            index=["Actual empty", "Actual occupied"],
            columns=["Predicted empty", "Predicted occupied"],
        )
        st.dataframe(cm_df, alt="Confusion matrix for Custom CNN in [empty, occupied] order")


st.subheader("Base CNN held-out testing metrics (raw single-patch classifier)")
eval_tabs = []
if indep_record is not None:
    eval_tabs.append(("Independent test set (11,998 images)", indep_record, "Unseen CNR-EXT cameras 8–9 and unseen PKLot lot parking2/PUCPR — base Custom CNN checkpoint before runtime application post-processing."))
if hist_record is not None:
    eval_tabs.append(("Historical CNRPark set (6,413 images)", hist_record, "CNRPark Camera B on 2015-07-08 (1,632 empty, 4,781 occupied) — base Custom CNN checkpoint."))

if eval_tabs:
    tabs = st.tabs([item[0] for item in eval_tabs])
    for tab, (_label, rec, desc) in zip(tabs, eval_tabs):
        with tab:
            _render_eval_split(rec, desc)
else:
    st.warning("No held-out evaluation JSON files were found under data/evaluation/.")

if pipeline_audit:
    st.subheader("Application-level pipeline audit (original binary CNN vs. updated ParkSight pipeline)")
    st.caption(
        "Evaluated locally at commit `bcdaa19` using the unchanged `custom_cnn_colab_v3.keras` weights with "
        "orientation verification (`90°`), an Amber `Uncertain / Blocked` band (`0.35–0.50`), and neighbor-boundary intrusion checks. "
        "Uncertain predictions are **not** counted as correct in overall accuracy. The 11,998 Colab independent test images are not stored locally."
    )
    audit_rows = []
    for item in pipeline_audit.get("splits", []):
        for label, key in [("Original binary CNN", "original_binary_cnn"), ("Updated pipeline", "updated_pipeline_bcdaa19")]:
            m = item.get(key, {})
            audit_rows.append(
                {
                    "Dataset / Scene": f"CNRPark {item.get('split', '')} ({m.get('total', 0)} patches)",
                    "Pipeline": label,
                    "Overall acc": m.get("overall_accuracy", 0.0),
                    "Confident acc": m.get("accuracy_among_confident", 0.0),
                    "Coverage": m.get("classification_coverage", 1.0),
                    "False vacant": m.get("false_vacant", 0),
                    "False occupied": m.get("false_occupied", 0),
                    "Uncertain": m.get("uncertain_total", 0),
                }
            )
    full_scenes = pipeline_audit.get("full_scenes", {})
    for scene_key, scene_title in [
        ("parkingarea_image", "Full image: parkingarea.png (39 spaces)"),
        ("parking_crop_loop_video_10frames", "Sample video: 10 frames (140 space-frames)"),
    ]:
        scene = full_scenes.get(scene_key)
        if not scene:
            continue
        for label, key in [("Original binary CNN", "original_binary_cnn"), ("Updated pipeline", "updated_pipeline_bcdaa19")]:
            m = scene.get(key, {})
            audit_rows.append(
                {
                    "Dataset / Scene": scene_title,
                    "Pipeline": label,
                    "Overall acc": m.get("overall_accuracy", 0.0),
                    "Confident acc": m.get("accuracy_among_confident", 0.0),
                    "Coverage": m.get("classification_coverage", 1.0),
                    "False vacant": m.get("false_vacant", 0),
                    "False occupied": m.get("false_occupied", 0),
                    "Uncertain": m.get("uncertain_total", 0),
                }
            )
    if audit_rows:
        st.dataframe(
            pd.DataFrame(audit_rows),
            hide_index=True,
            column_config={
                "Overall acc": st.column_config.NumberColumn(format="%.2%"),
                "Confident acc": st.column_config.NumberColumn(format="%.2%"),
                "Coverage": st.column_config.NumberColumn(format="%.2%"),
            },
            alt="Comparison between raw binary Custom CNN predictions and the updated application-level ParkSight pipeline across local patch splits and full parking scenes",
        )

# Dataset & split information
if dataset_summary:
    st.subheader("Training and evaluation dataset")
    counts = dataset_summary.get("split_class_counts", {})
    breakdown = dataset_summary.get("dataset_breakdown", {})
    with st.container(horizontal=True):
        st.metric("Total prepared patches", f"{dataset_summary.get('total_images', 0):,}", border=True, height="stretch")
        st.metric("Training patches", f"{counts.get('train/empty', 0) + counts.get('train/occupied', 0):,}", border=True, height="stretch")
        st.metric("Validation patches", f"{counts.get('val/empty', 0) + counts.get('val/occupied', 0):,}", border=True, height="stretch")
        st.metric("Zero leakage verified", "Yes" if dataset_summary.get("leakage_verified_zero_overlap") else "No", border=True, height="stretch")

    split_rows = []
    for key, val in sorted(breakdown.items()):
        parts = key.split("/")
        if len(parts) == 3:
            split_rows.append({"Split": parts[0], "Source dataset": parts[1], "Class": parts[2], "Images": val})
    if split_rows:
        st.dataframe(pd.DataFrame(split_rows), hide_index=True, alt="Capture-group-separated dataset breakdown by split, source, and class")

# Local CPU inference benchmark
st.subheader("Local CPU inference performance")
if local_benchmark:
    with st.container(horizontal=True):
        st.metric(
            "Batch-16 latency (saved policy)",
            f"{local_benchmark['saved_policy_batch16_ms_per_patch']:.3f} ms / patch",
            border=True,
            height="stretch",
        )
        st.metric(
            "Batch-16 latency (CPU float32)",
            f"{local_benchmark['cpu_float32_batch16_ms_per_patch']:.3f} ms / patch",
            border=True,
            height="stretch",
        )
        st.metric(
            "6,413-image CPU throughput",
            f"{local_benchmark['cpu_float32_6413_ms_per_patch']:.2f} ms / patch",
            border=True,
            height="stretch",
        )
    st.caption(
        f"Measured on local Windows CPU ({local_benchmark.get('cpu_note', 'float32 CPU inference clone matches mixed_float16 predictions on 6,413/6,413 test patches with 0 disagreements')})."
    )
else:
    st.caption("Click below to measure local Windows CPU batch-16 inference latency for Custom CNN.")

if st.button("Benchmark local CPU inference (batch=16)", key="benchmark_local_cpu"):
    det = detector_for(str(model_path))
    sample_batch = np.full((16, det.height, det.width, det.channels), 0.5, dtype="float32")
    _ = det._infer(sample_batch[:2])
    runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = det._infer(sample_batch)
        runs.append((time.perf_counter() - t0) / 16.0 * 1000.0)
    st.success(f"Measured local CPU inference: {sum(runs) / len(runs):.3f} ms / patch (mean of 5 batch-16 runs).")
