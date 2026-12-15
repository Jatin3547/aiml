from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

Rectangle = tuple[tuple[int, int], tuple[int, int]]


def load_coordinates(path: Path) -> list[Rectangle]:
    """Load the repository's [[x1,y1],[x2,y2]] coordinate format safely."""
    return parse_coordinates(path.read_text(encoding="utf-8"))


def parse_coordinates(payload: str | bytes | object) -> list[Rectangle]:
    """Parse coordinate JSON or an already-decoded JSON value."""
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("Coordinates are not valid JSON.") from error
    else:
        data = payload
    if isinstance(data, dict):
        if "coordinates" not in data:
            raise ValueError("Coordinate JSON object must contain a 'coordinates' list.")
        data = data["coordinates"]
    if not isinstance(data, list):
        raise ValueError("Coordinates must be a JSON list of rectangles.")
    rectangles: list[Rectangle] = []
    for index, item in enumerate(data, 1):
        try:
            (x1, y1), (x2, y2) = item
            values = (x1, y1, x2, y2)
            if any(isinstance(value, bool) for value in values):
                raise ValueError
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value for value in values):
                raise ValueError
            rectangle = ((int(x1), int(y1)), (int(x2), int(y2)))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid rectangle at position {index}.") from None
        rectangles.append(rectangle)
    return rectangles


def save_coordinates(path: Path, rectangles: Iterable[Rectangle]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [[[x1, y1], [x2, y2]] for (x1, y1), (x2, y2) in rectangles]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def validate_rectangle(rectangle: Rectangle, width: int, height: int) -> bool:
    (x1, y1), (x2, y2) = rectangle
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def validate_coordinates(rectangles: list[Rectangle], width: int, height: int) -> list[int]:
    return [i for i, rectangle in enumerate(rectangles, 1) if not validate_rectangle(rectangle, width, height)]


def find_overlaps(rectangles: list[Rectangle]) -> list[tuple[int, int]]:
    """Return 1-based pairs whose rectangle interiors overlap."""
    overlaps = []
    for left_index, ((lx1, ly1), (lx2, ly2)) in enumerate(rectangles):
        for right_index in range(left_index + 1, len(rectangles)):
            (rx1, ry1), (rx2, ry2) = rectangles[right_index]
            if max(lx1, rx1) < min(lx2, rx2) and max(ly1, ry1) < min(ly2, ry2):
                overlaps.append((left_index + 1, right_index + 1))
    return overlaps


def client_quad_to_source(client_x: float, client_y: float, quad: Iterable[tuple[float, float]], source_width: int, source_height: int) -> tuple[int, int]:
    """Map a CSS-transformed content quad (translation, rotation, scale) to source pixels."""
    corners = list(quad)
    if len(corners) != 4 or source_width < 1 or source_height < 1:
        raise ValueError("A four-corner display quad and positive source dimensions are required.")
    p1, p2, _p3, p4 = corners
    ax, ay = p2[0] - p1[0], p2[1] - p1[1]
    bx, by = p4[0] - p1[0], p4[1] - p1[1]
    dx, dy = client_x - p1[0], client_y - p1[1]
    determinant = ax * by - bx * ay
    if abs(determinant) < 1e-9:
        raise ValueError("The displayed image transform is degenerate.")
    u = (dx * by - bx * dy) / determinant
    v = (ax * dy - dx * ay) / determinant
    return min(source_width, max(0, round(u * source_width))), min(source_height, max(0, round(v * source_height)))


def client_to_source(client_x: float, client_y: float, content_left: float, content_top: float, content_width: float, content_height: float, source_width: int, source_height: int) -> tuple[int, int]:
    """Map a browser pointer against the drawable content box, excluding CSS borders/padding."""
    if min(content_width, content_height, source_width, source_height) <= 0:
        raise ValueError("Content and source dimensions must be positive.")
    x = (client_x - content_left) * source_width / content_width
    y = (client_y - content_top) * source_height / content_height
    return min(source_width, max(0, round(x))), min(source_height, max(0, round(y)))


def display_to_source(x: float, y: float, display_width: float, display_height: float, source_width: int, source_height: int, *, offset_x: float = 0, offset_y: float = 0) -> tuple[int, int]:
    """Map content-relative display coordinates to source pixels (legacy wrapper)."""
    return client_to_source(x + offset_x, y + offset_y, offset_x, offset_y, display_width, display_height, source_width, source_height)
