"""Single-model registry and metadata validation for ParkSight's production Custom CNN."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXPECTED_CLASS_ORDER = ["empty", "occupied"]
VALID_NORMALIZATIONS = {
    "float32_0_1",
    "float32 [0,1]",
    "[0,1]",
    "float32_minus1_1",
    "float32 [-1,1]",
    "[-1,1]",
    "mobilenet_v2",
    "embedded_rescaling_0_255_to_minus1_1",
    "embedded_rescaling_0_255_to_0_1",
    "raw_0_255",
}

PRODUCTION_MODEL_RELATIVE_PATH = Path("models/custom_cnn_colab_v3.keras")
PRODUCTION_MODEL_DISPLAY_NAME = "Custom CNN"
PRODUCTION_MODEL_INTERNAL_NAME = "Custom CNN V3 (Colab)"


def metadata_path_for(model_path: Path) -> Path:
    """Return the expected metadata JSON path alongside a model file."""
    return model_path.with_suffix(".metadata.json")


def model_display_name(model_path: Path) -> str:
    """Return the user-facing display name for the active production model."""
    name = Path(model_path).name.lower()
    if name.startswith("custom_cnn_colab_v3"):
        return PRODUCTION_MODEL_DISPLAY_NAME
    meta_path = metadata_path_for(Path(model_path))
    if meta_path.is_file():
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("model_name"):
                raw_name = str(payload["model_name"])
                if "custom cnn v3" in raw_name.lower():
                    return PRODUCTION_MODEL_DISPLAY_NAME
                return raw_name
        except (OSError, ValueError):
            pass
    return PRODUCTION_MODEL_DISPLAY_NAME


def validate_model_metadata(metadata: Any) -> list[str]:
    """Validate required fields and constraints in a ParkSight model metadata dictionary."""
    errors: list[str] = []
    if not isinstance(metadata, dict):
        return ["Metadata JSON must be an object."]

    required_fields = (
        "model_name",
        "architecture",
        "input_height",
        "input_width",
        "input_channels",
        "color_format",
        "input_dtype",
        "normalization",
        "class_order",
        "output_format",
        "embedded_preprocessing",
    )
    for field in required_fields:
        if field not in metadata:
            errors.append(f"Missing required metadata field '{field}'.")

    if errors:
        return errors

    for dim_field in ("input_height", "input_width"):
        value = metadata.get(dim_field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 16:
            errors.append(f"'{dim_field}' must be an integer >= 16.")

    channels = metadata.get("input_channels")
    color_format = str(metadata.get("color_format", "")).strip().lower()
    if channels not in (1, 3):
        errors.append("'input_channels' must be 1 or 3.")
    elif channels == 1 and color_format != "grayscale":
        errors.append("'color_format' must be 'grayscale' when 'input_channels' is 1.")
    elif channels == 3 and color_format != "rgb":
        errors.append("'color_format' must be 'rgb' when 'input_channels' is 3.")

    if str(metadata.get("input_dtype", "")).strip().lower() != "float32":
        errors.append("'input_dtype' must be 'float32'.")

    if metadata.get("class_order") != EXPECTED_CLASS_ORDER:
        errors.append("'class_order' must be ['empty', 'occupied'].")

    if not isinstance(metadata.get("embedded_preprocessing"), bool):
        errors.append("'embedded_preprocessing' must be a boolean.")

    norm = str(metadata.get("normalization", "")).strip().lower()
    if norm not in {item.lower() for item in VALID_NORMALIZATIONS}:
        errors.append(f"Unsupported 'normalization' value: {metadata.get('normalization')!r}.")

    return errors


def load_validated_metadata(model_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Load and validate sidecar metadata JSON if present."""
    meta_path = metadata_path_for(model_path)
    if not meta_path.is_file():
        return None, [f"Metadata file is missing: {meta_path.name}"]
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, [f"Invalid metadata JSON in {meta_path.name}: {error}"]
    errors = validate_model_metadata(payload)
    if errors:
        return None, errors
    return payload, []


def resolve_production_model(root: Path) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    """Locate and validate the single production Custom CNN model under root."""
    model_path = root / PRODUCTION_MODEL_RELATIVE_PATH
    if not model_path.is_file():
        return None, None, f"Production Custom CNN model file is missing: {PRODUCTION_MODEL_RELATIVE_PATH}"
    metadata, errors = load_validated_metadata(model_path)
    if errors or metadata is None:
        return None, None, "Invalid Custom CNN metadata: " + "; ".join(errors)
    return model_path, metadata, None


def get_production_model(root: Path) -> tuple[str, Path, dict[str, Any]]:
    """Return (display_name, model_path, metadata) or raise if missing/invalid."""
    model_path, metadata, error = resolve_production_model(root)
    if error or model_path is None or metadata is None:
        raise ValueError(error or "Production Custom CNN model is unavailable.")
    return PRODUCTION_MODEL_DISPLAY_NAME, model_path, metadata


def discover_models(root: Path) -> tuple[dict[str, Path], dict[str, str]]:
    """Discover only the validated production Custom CNN model."""
    model_path, _metadata, error = resolve_production_model(root)
    if error or model_path is None:
        return {}, {PRODUCTION_MODEL_DISPLAY_NAME: error or "Unavailable"}
    return {PRODUCTION_MODEL_DISPLAY_NAME: model_path}, {}
