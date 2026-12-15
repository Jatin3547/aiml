from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

from .geometry import (
    PreparedSpace,
    connected_border_intrusion,
    extract_prepared_patch,
    extract_space_patch,
    find_adjacent_pairs,
    prepare_space_extractors,
)
from .model_registry import (
    PRODUCTION_MODEL_DISPLAY_NAME,
    load_validated_metadata,
    metadata_path_for,
    validate_model_metadata,
)
from .spaces import normalize_spaces, space_error

CLASS_NAMES = ("empty", "occupied")


def _model_uses_mixed_float16(model: Any) -> bool:
    for layer in getattr(model, "layers", []):
        policy = getattr(layer, "dtype_policy", None)
        if policy is not None and getattr(policy, "name", "") == "mixed_float16":
            return True
    return False


def _promote_to_float32_cpu_inference(model: Any) -> tuple[Any, bool]:
    """Clone a mixed_float16 Keras model to float32 in memory for faster Windows CPU inference."""
    import keras

    def _force_float32(obj: Any) -> None:
        if isinstance(obj, dict):
            dtype_cfg = obj.get("dtype")
            if isinstance(dtype_cfg, dict) and dtype_cfg.get("class_name") == "DTypePolicy":
                cfg = dtype_cfg.get("config")
                if isinstance(cfg, dict):
                    cfg["name"] = "float32"
            for value in obj.values():
                _force_float32(value)
        elif isinstance(obj, list):
            for item in obj:
                _force_float32(item)

    config = model.get_config()
    _force_float32(config)
    cloned = keras.Model.from_config(config)
    cloned.set_weights(model.get_weights())
    return cloned, True


class ParkingDetector:
    """CNN ROI classifier for ParkSight using validated model metadata."""

    def __init__(
        self,
        model_path: Path,
        model_name: str = PRODUCTION_MODEL_DISPLAY_NAME,
        metadata: dict[str, Any] | None = None,
        *,
        optimize_cpu_mixed_precision: bool = True,
    ) -> None:
        import tensorflow as tf
        from keras.models import load_model

        self.model_path = Path(model_path)
        self.model_name = model_name
        self.metadata: dict[str, Any] | None = None
        if metadata is not None:
            errors = validate_model_metadata(metadata)
            if errors:
                raise ValueError("Invalid model metadata: " + "; ".join(errors))
            self.metadata = metadata
        elif metadata_path_for(self.model_path).is_file():
            loaded_meta, errors = load_validated_metadata(self.model_path)
            if errors:
                raise ValueError("Invalid model metadata: " + "; ".join(errors))
            self.metadata = loaded_meta

        loaded = load_model(self.model_path, compile=False)
        self.cpu_float32_promoted = False
        if optimize_cpu_mixed_precision and not tf.config.list_physical_devices("GPU") and _model_uses_mixed_float16(loaded):
            try:
                loaded, self.cpu_float32_promoted = _promote_to_float32_cpu_inference(loaded)
            except Exception:
                self.cpu_float32_promoted = False
        self.model = loaded
        self._infer_lock = threading.Lock()
        self.enable_multi_view = True
        self._tflite_interpreter = None
        self._tflite_input_idx = None
        self._tflite_output_idx = None
        self._tflite_last_shape: tuple[int, ...] | None = None

        shape = self.model.input_shape
        if isinstance(shape, list) or len(shape) != 4:
            raise ValueError("Model must have one image input with shape (batch, height, width, channels).")
        self.height = int(shape[1] or 128)
        self.width = int(shape[2] or 128)
        self.channels = int(shape[3] or 3)
        if self.channels not in (1, 3):
            raise ValueError("Model image input must have one grayscale channel or three RGB channels.")
        output_shape = self.model.output_shape
        if isinstance(output_shape, list) or len(output_shape) != 2 or output_shape[-1] != 2:
            raise ValueError("Model must return two classes in [empty, occupied] order.")

        if self.metadata is not None:
            if (self.height, self.width, self.channels) != (
                int(self.metadata["input_height"]),
                int(self.metadata["input_width"]),
                int(self.metadata["input_channels"]),
            ):
                raise ValueError(
                    f"Model shape {(self.height, self.width, self.channels)} does not match metadata "
                    f"{(self.metadata['input_height'], self.metadata['input_width'], self.metadata['input_channels'])}."
                )
            self.embedded_preprocessing = bool(self.metadata["embedded_preprocessing"])
            self.normalization = str(self.metadata["normalization"])
        else:
            self.embedded_preprocessing = False
            self.normalization = "float32 [-1,1]" if self.channels == 3 else "float32 [0,1]"

        if optimize_cpu_mixed_precision and not tf.config.list_physical_devices("GPU"):
            self._init_tflite_cpu(tf)

    def _init_tflite_cpu(self, tf: Any) -> None:
        """Build an in-memory multi-threaded TFLite XNNPACK CPU interpreter for ~3-4x faster inference."""
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            tflite_bytes = converter.convert()
            num_threads = min(8, os.cpu_count() or 4)
            interp = tf.lite.Interpreter(model_content=tflite_bytes, num_threads=num_threads)
            inp_idx = interp.get_input_details()[0]["index"]
            out_idx = interp.get_output_details()[0]["index"]
            init_shape = (1, self.height, self.width, self.channels)
            interp.resize_tensor_input(inp_idx, init_shape)
            interp.allocate_tensors()
            self._tflite_interpreter = interp
            self._tflite_input_idx = inp_idx
            self._tflite_output_idx = out_idx
            self._tflite_last_shape = init_shape
        except Exception:
            self._tflite_interpreter = None

    def warmup(self) -> None:
        """Run a single lightweight forward pass so first-frame detection has zero trace latency."""
        dummy = np.zeros((1, self.height, self.width, self.channels), dtype=np.float32)
        self._infer(dummy)

    def prepare_spaces(
        self, rectangles: list, width: int, height: int
    ) -> tuple[list[PreparedSpace | None], dict[int, list[tuple[int, str]]]]:
        """Precompute static space geometry and neighbor adjacency for a video or camera stream."""
        spaces = normalize_spaces(rectangles)
        return prepare_space_extractors(spaces, width, height), find_adjacent_pairs(spaces)

    def _infer(self, batch: np.ndarray) -> np.ndarray:
        lock = getattr(self, "_infer_lock", None)
        with (lock if lock is not None else nullcontext()):
            interp = getattr(self, "_tflite_interpreter", None)
            if interp is not None:
                batch_f32 = np.ascontiguousarray(batch, dtype=np.float32)
                shape = tuple(batch_f32.shape)
                if shape != getattr(self, "_tflite_last_shape", None):
                    interp.resize_tensor_input(self._tflite_input_idx, shape)
                    interp.allocate_tensors()
                    self._tflite_last_shape = shape
                interp.set_tensor(self._tflite_input_idx, batch_f32)
                interp.invoke()
                return np.array(interp.get_tensor(self._tflite_output_idx), copy=True)
            if callable(self.model) and not hasattr(self.model, "_is_fake_model"):
                import keras

                if isinstance(self.model, keras.Model):
                    outputs = self.model(batch, training=False)
                    return np.asarray(outputs.numpy() if hasattr(outputs, "numpy") else outputs)
            return np.asarray(self.model.predict(batch, verbose=0))

    def _model_input(self, roi: np.ndarray) -> np.ndarray:
        if self.channels == 1:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        roi = cv2.resize(roi, (self.width, self.height)).astype("float32")
        embedded = getattr(self, "embedded_preprocessing", False)
        norm = str(getattr(self, "normalization", "")).strip().lower()
        if not embedded:
            if norm in {"float32_0_1", "float32 [0,1]", "[0,1]"} or (not norm and self.channels == 1):
                roi = roi / 255.0
            else:
                roi = roi / 127.5 - 1.0
        return roi[..., None] if self.channels == 1 else roi

    def _batch(
        self,
        image: np.ndarray,
        spaces: list,
        prepared: list[PreparedSpace | None] | None = None,
    ) -> tuple[np.ndarray, list[int], list[np.ndarray], list[float]]:
        batch: list[np.ndarray] = []
        valid: list[int] = []
        patches: list[np.ndarray] = []
        aspects: list[float] = []
        if prepared is not None:
            for index, item in enumerate(prepared):
                if item is None:
                    continue
                try:
                    roi = extract_prepared_patch(image, item)
                except (ValueError, cv2.error):
                    continue
                batch.append(self._model_input(roi))
                valid.append(index)
                patches.append(roi)
                aspects.append(item.aspect_ratio)
        else:
            spaces = normalize_spaces(spaces)
            height, width = image.shape[:2]
            for index, space in enumerate(spaces):
                if space_error(space, width, height):
                    continue
                try:
                    roi = extract_space_patch(image, space)
                except (ValueError, cv2.error):
                    continue
                ph, pw = roi.shape[:2]
                batch.append(self._model_input(roi))
                valid.append(index)
                patches.append(roi)
                aspects.append(max(pw / max(1, ph), ph / max(1, pw)))
        if not batch:
            return np.empty((0, self.height, self.width, self.channels), dtype="float32"), valid, patches, aspects
        return np.stack(batch), valid, patches, aspects

    def debug_space(self, image: np.ndarray, space: dict[str, Any]) -> dict[str, Any]:
        """Return the real crop, model tensor, and probabilities for one ROI."""
        spaces = normalize_spaces([space])
        selected = spaces[0]
        height, width = image.shape[:2]
        error = space_error(selected, width, height)
        if error:
            raise ValueError(f"Space {selected['id']} {error}.")
        points = np.asarray(selected["points"], dtype=np.float32)
        x0 = max(0, int(np.floor(points[:, 0].min())))
        y0 = max(0, int(np.floor(points[:, 1].min())))
        x1 = min(width, int(np.ceil(points[:, 0].max())))
        y1 = min(height, int(np.ceil(points[:, 1].max())))
        original_region = image[y0:y1, x0:x1].copy()
        transformed = extract_space_patch(image, selected)
        model_input = self._model_input(transformed)
        probabilities = self._infer(model_input[None, ...])[0]
        class_index = int(np.argmax(probabilities))
        labels = CLASS_NAMES
        return {
            "space_id": selected["id"],
            "model_name": getattr(self, "model_name", PRODUCTION_MODEL_DISPLAY_NAME),
            "original_region": original_region,
            "crop_origin": [x0, y0],
            "points_in_crop": [[float(x - x0), float(y - y0)] for x, y in selected["points"]],
            "transformed_crop": transformed,
            "model_input": model_input,
            "input_shape": tuple(model_input.shape),
            "input_dtype": str(model_input.dtype),
            "input_min": float(np.min(model_input)),
            "input_max": float(np.max(model_input)),
            "embedded_preprocessing": bool(getattr(self, "embedded_preprocessing", False)),
            "normalization": str(getattr(self, "normalization", "float32 [-1,1]" if self.channels == 3 else "float32 [0,1]")),
            "probabilities": {labels[i]: float(probabilities[i]) for i in range(len(labels))},
            "predicted_class": labels[class_index],
            "confidence": float(probabilities[class_index]),
        }

    def predict(
        self,
        image: np.ndarray,
        rectangles: list,
        *,
        prepared: list[PreparedSpace | None] | None = None,
        neighbor_pairs: dict[int, list[tuple[int, str]]] | None = None,
    ) -> list[dict[str, Any]]:
        spaces = normalize_spaces(rectangles)
        batch, valid, patches, aspects = self._batch(image, spaces, prepared=prepared)
        results: list[dict[str, Any]] = [
            {"status": "invalid", "is_empty": False, "empty_probability": 0.0, "occupied_probability": 0.0, "space_id": space["id"]}
            for space in spaces
        ]
        if not valid:
            return results
        probabilities = self._infer(batch)
        patch_by_index: dict[int, np.ndarray] = {}
        aspect_by_index: dict[int, float] = {}
        for row, index in enumerate(valid):
            empty_probability = float(probabilities[row, 0])
            occupied_probability = float(probabilities[row, 1])
            patch_by_index[index] = patches[row]
            aspect_by_index[index] = aspects[row]
            results[index] = {
                "status": "ok",
                "is_empty": empty_probability >= occupied_probability,
                "empty_probability": empty_probability,
                "occupied_probability": occupied_probability,
                "space_id": spaces[index]["id"],
            }

        if not getattr(self, "enable_multi_view", False):
            return results

        # Stage 2: Orientation-symmetric CNN pass for elongated bays and borderline predictions.
        verify_indices = [
            index
            for index in valid
            if (aspect_by_index[index] >= 1.25 and results[index]["occupied_probability"] < 0.70)
            or (0.25 <= results[index]["occupied_probability"] < 0.70)
        ]
        occ90_by_index: dict[int, float] = {}
        if verify_indices:
            rot_batch = np.stack([
                self._model_input(cv2.rotate(patch_by_index[idx], cv2.ROTATE_90_CLOCKWISE))
                for idx in verify_indices
            ])
            rot_probs = self._infer(rot_batch)
            for pos, idx in enumerate(verify_indices):
                occ90_by_index[idx] = float(rot_probs[pos, 1])

        occupied_set: set[int] = set()
        for idx in valid:
            occ0 = results[idx]["occupied_probability"]
            occ90 = occ90_by_index.get(idx, occ0)
            mean_occ = 0.5 * (occ0 + occ90)
            if mean_occ >= 0.50 or occ0 >= 0.65 or (occ90 >= 0.80 and occ0 >= 0.30):
                score = max(mean_occ, occ0, occ90)
                results[idx]["status"] = "ok"
                results[idx]["is_empty"] = False
                results[idx]["occupied_probability"] = score
                results[idx]["empty_probability"] = 1.0 - score
                occupied_set.add(idx)
            elif mean_occ >= 0.35:
                score = max(mean_occ, occ0, occ90)
                results[idx]["status"] = "uncertain"
                results[idx]["is_empty"] = False
                results[idx]["occupied_probability"] = score
                results[idx]["empty_probability"] = 1.0 - score
            else:
                results[idx]["status"] = "ok"
                results[idx]["is_empty"] = True
                results[idx]["occupied_probability"] = mean_occ
                results[idx]["empty_probability"] = 1.0 - mean_occ

        # Stage 3: Context-aware verification of partial vehicle overhang from adjacent occupied bays.
        if occupied_set and len(valid) > 1:
            pairs = neighbor_pairs if neighbor_pairs is not None else find_adjacent_pairs(spaces)
            candidates: list[tuple[int, float, float, np.ndarray]] = []
            for b_idx in valid:
                if b_idx in occupied_set:
                    continue
                for a_idx, side in pairs.get(b_idx, ()):
                    if a_idx not in occupied_set:
                        continue
                    patch_b = patch_by_index[b_idx]
                    frac, depth = connected_border_intrusion(patch_b, side)
                    if frac >= 0.07 and depth >= 0.14:
                        ph, pw = patch_b.shape[:2]
                        if side == "top":
                            sub = patch_b[: max(16, ph // 2), :]
                        elif side == "bottom":
                            sub = patch_b[max(0, ph - max(16, ph // 2)) :, :]
                        elif side == "left":
                            sub = patch_b[:, : max(16, pw // 2)]
                        else:
                            sub = patch_b[:, max(0, pw - max(16, pw // 2)) :]
                        candidates.append((b_idx, frac, depth, sub))
                        break
            if candidates:
                sub_inputs = []
                for _, _, _, sub in candidates:
                    sub_inputs.append(self._model_input(sub))
                    sub_inputs.append(self._model_input(cv2.rotate(sub, cv2.ROTATE_90_CLOCKWISE)))
                sub_probs = self._infer(np.stack(sub_inputs))[:, 1]
                for i, (b_idx, frac, _depth, _) in enumerate(candidates):
                    sub_occ = float(max(sub_probs[2 * i], sub_probs[2 * i + 1]))
                    if frac >= 0.12 or sub_occ >= 0.12:
                        new_occ = max(results[b_idx]["occupied_probability"], sub_occ, min(0.75, 0.35 + frac))
                        if sub_occ >= 0.50 or frac >= 0.22:
                            results[b_idx]["status"] = "ok"
                            results[b_idx]["is_empty"] = False
                        else:
                            results[b_idx]["status"] = "uncertain"
                            results[b_idx]["is_empty"] = False
                        results[b_idx]["occupied_probability"] = new_occ
                        results[b_idx]["empty_probability"] = 1.0 - new_occ
        return results

    @staticmethod
    def _draw_space_badge(
        output: np.ndarray,
        polygon: np.ndarray,
        lines: list[str],
        color: tuple[int, int, int],
    ) -> None:
        """Render an auto-sized, boundary-clipped badge centered in a parking space without overlapping neighbors."""
        img_h, img_w = output.shape[:2]
        x0 = max(0, int(polygon[:, 0].min()))
        y0 = max(0, int(polygon[:, 1].min()))
        x1 = min(img_w - 1, int(polygon[:, 0].max()))
        y1 = min(img_h - 1, int(polygon[:, 1].max()))
        box_w = max(8, x1 - x0)
        box_h = max(8, y1 - y0)
        inner_w = max(6, box_w - 6)
        inner_h = max(6, box_h - 6)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = min(0.46, max(0.24, box_w / 105.0))
        measured: list[tuple[str, int, int]] = []
        while scale >= 0.24:
            measured = []
            max_tw = 0
            total_th = 0
            for text in lines:
                (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
                measured.append((text, tw, th))
                max_tw = max(max_tw, tw)
                total_th += th + 4
            if max_tw <= inner_w and total_th <= inner_h:
                break
            scale -= 0.04
        else:
            # Extremely narrow bay: fall back to just the first line clipped safely
            lines = lines[:1]
            (tw, th), _ = cv2.getTextSize(lines[0], font, 0.24, 1)
            measured = [(lines[0], min(tw, inner_w), th)]
            scale = 0.24

        pill_w = min(inner_w + 4, max(m[1] for m in measured) + 6)
        pill_h = min(inner_h + 2, sum(m[2] + 4 for m in measured) + 2)
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        px0 = max(x0 + 2, min(x1 - 2 - pill_w, cx - pill_w // 2))
        py0 = max(y0 + 2, min(y1 - 2 - pill_h, cy - pill_h // 2))
        px1 = min(x1 - 2, px0 + pill_w)
        py1 = min(y1 - 2, py0 + pill_h)
        if px1 > px0 and py1 > py0:
            cv2.rectangle(output, (px0, py0), (px1, py1), (20, 20, 20), -1)
        cursor_y = py0 + 2
        for text, tw, th in measured:
            tx = max(px0 + 2, cx - tw // 2)
            cursor_y += th + 1
            if cursor_y <= py1:
                cv2.putText(output, text, (tx, cursor_y), font, scale, color, 1, cv2.LINE_AA)
            cursor_y += 2

    def annotate_predictions(
        self,
        image: np.ndarray,
        rectangles: list,
        predictions: list[dict[str, Any]],
        *,
        show_confidence: bool = False,
        prepared: list[PreparedSpace | None] | None = None,
    ) -> tuple[np.ndarray, dict[str, int], list[dict[str, Any]]]:
        spaces = normalize_spaces(rectangles)
        if len(predictions) != len(spaces):
            raise ValueError("Each configured parking space must have exactly one prediction.")
        output = image.copy()
        counts = {"total": len(spaces), "available": 0, "occupied": 0, "unknown": 0}
        uncertain_count = 0
        for index, (space, prediction) in enumerate(zip(spaces, predictions)):
            item = prepared[index] if prepared is not None and index < len(prepared) else None
            if item is not None:
                polygon = item.polygon_int
            else:
                polygon = np.rint(np.asarray(space["points"], dtype=np.float32)).astype(np.int32)
                polygon[:, 0] = np.clip(polygon[:, 0], 0, max(0, output.shape[1] - 1))
                polygon[:, 1] = np.clip(polygon[:, 1], 0, max(0, output.shape[0] - 1))

            status = prediction.get("status", "invalid")
            if status == "uncertain":
                color = (0, 165, 255)
                counts["unknown"] += 1
                uncertain_count += 1
                lines = [f"{space['id']} ?", f"{prediction['occupied_probability']:.0%}"] if show_confidence else [f"{space['id']}?"]
            elif status != "ok":
                color = (0, 255, 255)
                counts["unknown"] += 1
                lines = [f"{space['id']} ?", "inv"] if show_confidence else [f"{space['id']}?"]
            elif prediction["is_empty"]:
                color = (0, 220, 0)
                counts["available"] += 1
                lines = [f"{space['id']} V", f"{prediction['empty_probability']:.0%}"] if show_confidence else [f"{space['id']}"]
            else:
                color = (0, 0, 255)
                counts["occupied"] += 1
                lines = [f"{space['id']} O", f"{prediction['occupied_probability']:.0%}"] if show_confidence else [f"{space['id']}"]

            cv2.polylines(output, [polygon], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            self._draw_space_badge(output, polygon, lines, color)

        cv2.rectangle(output, (0, 0), (output.shape[1], 36), (20, 20, 20), -1)
        if uncertain_count:
            banner = f"Vacant: {counts['available']}  Occupied: {counts['occupied']}  Uncertain/Blocked: {counts['unknown']}"
        else:
            banner = f"Vacant: {counts['available']}  Occupied: {counts['occupied']}  Unknown: {counts['unknown']}"
        cv2.putText(output, banner, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        return output, counts, predictions

    def annotate(
        self,
        image: np.ndarray,
        rectangles: list,
        *,
        show_confidence: bool = False,
    ) -> tuple[np.ndarray, dict[str, int], list[dict[str, Any]]]:
        return self.annotate_predictions(image, rectangles, self.predict(image, rectangles), show_confidence=show_confidence)
