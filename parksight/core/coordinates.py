from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

Rectangle = tuple[tuple[int, int], tuple[int, int]]


def load_coordinates(path: Path) -> list[Rectangle]:
    """Load the repository's [[x1,y1],[x2,y2]] coordinate format safely."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("coordinates", [])
    if not isinstance(data, list):
        raise ValueError("Coordinates must be a JSON list of rectangles.")
    rectangles: list[Rectangle] = []
    for index, item in enumerate(data, 1):
        try:
            (x1, y1), (x2, y2) = item
            rectangle = ((int(x1), int(y1)), (int(x2), int(y2)))
        except (TypeError, ValueError):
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
