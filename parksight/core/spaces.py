"""Versioned parking-space geometry with legacy rectangle compatibility."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from .coordinates import parse_coordinates

SHAPE_TYPES = {"rectangle", "rotated_rectangle", "quadrilateral", "polygon"}
Space = dict[str, Any]


def _point(value: Any, index: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Space {index} has a vertex that is not an [x, y] pair.")
    x, y = value
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y)):
        raise ValueError(f"Space {index} has a non-finite or non-numeric vertex.")
    return [float(x), float(y)]


def make_space(space_id: Any, shape_type: str, points: list, zone: str = "") -> Space:
    """Return a detached, JSON-safe space definition in source-image pixels."""
    sid = str(space_id).strip()
    shape = str(shape_type).strip().lower().replace(" ", "_")
    if not sid:
        raise ValueError("Parking-space IDs cannot be blank.")
    if shape not in SHAPE_TYPES:
        raise ValueError(f"Unsupported parking-space shape type: {shape_type}")
    if not isinstance(points, (list, tuple)):
        raise ValueError(f"Space {sid} vertices must be a list.")
    return {
        "id": sid,
        "type": shape,
        "points": [_point(point, sid) for point in points],
        "zone": str(zone or "").strip(),
    }


def rectangle_space(rectangle, space_id: Any, zone: str = "") -> Space:
    """Convert the legacy two-corner rectangle into four source-pixel vertices."""
    try:
        (x1, y1), (x2, y2) = rectangle
    except (TypeError, ValueError):
        raise ValueError(f"Legacy space {space_id} is not a two-corner rectangle.") from None
    return make_space(space_id, "rectangle", [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], zone)


def spaces_from_rectangles(rectangles: list, zones: dict | None = None) -> list[Space]:
    zones = zones or {}
    zone_for_index = {}
    if isinstance(zones, dict):
        for name, ids in zones.items():
            if isinstance(ids, list):
                for space_id in ids:
                    if isinstance(space_id, int) and not isinstance(space_id, bool):
                        zone_for_index[space_id - 1] = str(name)
    return [rectangle_space(rect, index + 1, zone_for_index.get(index, "")) for index, rect in enumerate(rectangles)]


def normalize_spaces(spaces: list) -> list[Space]:
    """Normalize modern spaces and legacy two-corner rectangles for inference."""
    normalized = []
    for index, space in enumerate(spaces, 1):
        if isinstance(space, dict):
            normalized.append(make_space(space.get("id", index), space.get("type", space.get("shape_type", "polygon")), space.get("points", space.get("vertices")), space.get("zone", "")))
        else:
            normalized.append(rectangle_space(space, index))
    return normalized


def parse_spaces(payload: str | bytes | bytearray | object) -> tuple[list[Space], int | None, int | None]:
    """Read v2 shapes or legacy rectangle files; return spaces and recorded source size."""
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Parking configuration is not valid JSON.") from error
    else:
        data = payload

    if isinstance(data, dict) and "spaces" in data:
        records = data["spaces"]
        if not isinstance(records, list):
            raise ValueError("The 'spaces' field must be a list.")
        spaces = []
        for index, record in enumerate(records, 1):
            if not isinstance(record, dict):
                raise ValueError(f"Space {index} must be an object.")
            points = record.get("points", record.get("vertices"))
            shape = record.get("type", record.get("shape_type", "polygon"))
            spaces.append(make_space(record.get("id", index), shape, points, record.get("zone", "")))
        width, height = data.get("image_width"), data.get("image_height")
        return spaces, _dimension(width, "image_width"), _dimension(height, "image_height")

    if isinstance(data, dict):
        if "coordinates" not in data:
            raise ValueError("Coordinate JSON must contain 'spaces' or legacy 'coordinates'.")
        rectangles = parse_coordinates(data)
        spaces = spaces_from_rectangles(rectangles, data.get("zones"))
        return spaces, _dimension(data.get("image_width"), "image_width"), _dimension(data.get("image_height"), "image_height")

    rectangles = parse_coordinates(data)
    return spaces_from_rectangles(rectangles), None, None


def _dimension(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer when provided.")
    return value


def load_spaces(path: Path) -> tuple[list[Space], int | None, int | None]:
    return parse_spaces(path.read_bytes())


def serialize_spaces(spaces: list[Space], image_width: int, image_height: int) -> dict:
    if image_width < 1 or image_height < 1:
        raise ValueError("Source image dimensions must be positive.")
    return {
        "coordinate_version": 2,
        "coordinate_space": "source-image-pixels",
        "image_width": int(image_width),
        "image_height": int(image_height),
        "spaces": [make_space(s.get("id"), s.get("type"), s.get("points"), s.get("zone", "")) for s in spaces],
    }


def map_spaces_to_image(spaces: list[Space], configured_width: int | None, configured_height: int | None, image_width: int, image_height: int) -> tuple[list[Space], bool]:
    """Map source pixels once across a resolution change with matching aspect ratio."""
    mapped = copy.deepcopy(spaces)
    if configured_width is None and configured_height is None:
        return mapped, False
    if not configured_width or not configured_height:
        raise ValueError("A coordinate configuration must include both original image dimensions.")
    if (configured_width, configured_height) == (image_width, image_height):
        return mapped, False
    source_ratio, target_ratio = configured_width / configured_height, image_width / image_height
    if abs(source_ratio - target_ratio) / source_ratio > 0.005:
        raise ValueError(
            f"Configuration is for {configured_width}×{configured_height}, but this image is "
            f"{image_width}×{image_height}; aspect ratios differ. Draw or import matching spaces."
        )
    scale_x, scale_y = image_width / configured_width, image_height / configured_height
    for space in mapped:
        space["points"] = [[x * scale_x, y * scale_y] for x, y in space["points"]]
    return mapped, True


def space_error(space: Space, width: int, height: int) -> str | None:
    points, shape_type = space.get("points", []), space.get("type")
    if shape_type not in SHAPE_TYPES:
        return "has an unsupported shape type"
    if not isinstance(points, list) or len(points) < 3:
        return "needs at least three vertices"
    if shape_type in {"rectangle", "rotated_rectangle", "quadrilateral"} and len(points) != 4:
        return "must have exactly four vertices"
    try:
        points = [_point(point, space.get("id", "?")) for point in points]
    except ValueError as error:
        return str(error)
    if any(x < 0 or y < 0 or x > width or y > height for x, y in points):
        return f"has vertices outside the {width}×{height} source image"
    if any(math.dist(points[i], points[(i + 1) % len(points)]) < 1 for i in range(len(points))):
        return "has repeated or zero-length edges"
    if abs(_signed_area(points)) < 1:
        return "has zero area"
    if _self_intersects(points):
        return "self-intersects"
    if shape_type == "rectangle":
        # Axis-aligned rectangle vertices must follow TL, TR, BR, BL order.
        if not (points[0][0] < points[1][0] and points[0][1] < points[3][1] and
                points[0][1] == points[1][1] and points[1][0] == points[2][0] and
                points[2][1] == points[3][1] and points[3][0] == points[0][0]):
            return "is not an axis-aligned rectangle; use rotated rectangle or quadrilateral"
    if shape_type in {"rotated_rectangle", "quadrilateral"} and not _is_convex(points):
        return "must be a convex four-point shape"
    if shape_type == "rotated_rectangle":
        edges = [[points[(i + 1) % 4][axis] - points[i][axis] for axis in range(2)] for i in range(4)]
        lengths = [math.hypot(*edge) for edge in edges]
        perpendicular = [abs(edges[i][0] * edges[(i + 1) % 4][0] + edges[i][1] * edges[(i + 1) % 4][1]) / (lengths[i] * lengths[(i + 1) % 4]) for i in range(4)]
        opposite_match = all(abs(lengths[i] - lengths[i + 2]) / max(lengths[i], lengths[i + 2]) <= 0.02 for i in (0, 1))
        if max(perpendicular) > 0.02 or not opposite_match:
            return "is not a rotated rectangle; use quadrilateral for a general four-point space"
    return None


def validate_spaces(spaces: list[Space], width: int, height: int) -> list[dict[str, Any]]:
    if width < 1 or height < 1:
        raise ValueError("Image width and height must be positive.")
    errors = []
    seen: set[str] = set()
    for index, space in enumerate(spaces, 1):
        sid = str(space.get("id", "")).strip()
        if not sid:
            error = "has a blank ID"
        elif sid in seen:
            error = "has a duplicate ID"
        else:
            error = space_error(space, width, height)
        if error:
            errors.append({"index": index, "id": sid or str(index), "error": error})
        seen.add(sid)
    return errors


def spaces_to_zones(spaces: list[Space]) -> dict[str, list[int]]:
    zones: dict[str, list[int]] = {}
    for index, space in enumerate(spaces):
        zone = str(space.get("zone", "")).strip()
        if zone:
            zones.setdefault(zone, []).append(index)
    return zones


def _signed_area(points: list[list[float]]) -> float:
    return sum(points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1] for i in range(len(points))) / 2


def _cross(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a, b, c, d) -> bool:
    eps = 1e-8
    ab_c, ab_d, cd_a, cd_b = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    if ((ab_c > eps and ab_d < -eps) or (ab_c < -eps and ab_d > eps)) and ((cd_a > eps and cd_b < -eps) or (cd_a < -eps and cd_b > eps)):
        return True
    def on_segment(p, q, r):
        return abs(_cross(p, q, r)) <= eps and min(p[0], q[0]) - eps <= r[0] <= max(p[0], q[0]) + eps and min(p[1], q[1]) - eps <= r[1] <= max(p[1], q[1]) + eps
    return on_segment(a, b, c) or on_segment(a, b, d) or on_segment(c, d, a) or on_segment(c, d, b)


def _self_intersects(points: list[list[float]]) -> bool:
    size = len(points)
    for i in range(size):
        a, b = points[i], points[(i + 1) % size]
        for j in range(i + 1, size):
            if j == i or j == (i + 1) % size or (j + 1) % size == i:
                continue
            if _segments_intersect(a, b, points[j], points[(j + 1) % size]):
                return True
    return False


def _is_convex(points: list[list[float]]) -> bool:
    signs = []
    for i in range(len(points)):
        value = _cross(points[i], points[(i + 1) % len(points)], points[(i + 2) % len(points)])
        if abs(value) < 1e-8:
            return False
        signs.append(value > 0)
    return all(sign == signs[0] for sign in signs)
