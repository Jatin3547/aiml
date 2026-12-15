"""Convert configured parking outlines into model-ready image patches."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .spaces import Space, normalize_spaces, space_error


@dataclass(frozen=True)
class PreparedSpace:
    """Precomputed crop bounds and perspective/mask transforms for a static parking space."""

    index: int
    space_id: str
    shape_type: str
    x0: int
    y0: int
    x1: int
    y1: int
    aspect_ratio: float
    polygon_int: np.ndarray
    transform: np.ndarray | None = None
    out_size: tuple[int, int] | None = None
    mask: np.ndarray | None = None


def order_quadrilateral(points: list[list[float]]) -> np.ndarray:
    """Order convex corners clockwise from the top-left for perspective warping."""
    if len(points) != 4:
        raise ValueError("Perspective rectification requires exactly four vertices.")
    pts = np.asarray(points, dtype=np.float32)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)
    if cv2.contourArea(ordered.reshape((-1, 1, 2)), oriented=True) < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


def extract_space_patch(image: np.ndarray, space: Space) -> np.ndarray:
    """Extract a crop, perspective-aligned quad, or polygon-masked ROI."""
    height, width = image.shape[:2]
    error = space_error(space, width, height)
    if error:
        raise ValueError(f"Space {space.get('id', '?')} {error}.")
    points = np.asarray(space["points"], dtype=np.float32)
    x0 = max(0, int(math.floor(float(points[:, 0].min()))))
    y0 = max(0, int(math.floor(float(points[:, 1].min()))))
    x1 = min(width, int(math.ceil(float(points[:, 0].max()))))
    y1 = min(height, int(math.ceil(float(points[:, 1].max()))))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Space {space.get('id', '?')} has an empty image crop.")
    crop = image[y0:y1, x0:x1]
    local = points - np.asarray([x0, y0], dtype=np.float32)

    if space["type"] in {"quadrilateral", "rotated_rectangle"}:
        corners = order_quadrilateral(local.tolist())
        top = np.linalg.norm(corners[1] - corners[0])
        bottom = np.linalg.norm(corners[2] - corners[3])
        right = np.linalg.norm(corners[2] - corners[1])
        left = np.linalg.norm(corners[3] - corners[0])
        out_w, out_h = max(2, round((top + bottom) / 2)), max(2, round((left + right) / 2))
        target = np.asarray([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        transform = cv2.getPerspectiveTransform(corners, target)
        return cv2.warpPerspective(crop, transform, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if space["type"] == "polygon":
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        polygon = np.rint(local).astype(np.int32)
        cv2.fillPoly(mask, [polygon], 255)
        return cv2.bitwise_and(crop, crop, mask=mask)

    # Legacy and new axis-aligned rectangles retain the original crop pixels.
    return crop


def prepare_space_extractors(spaces: list, width: int, height: int) -> list[PreparedSpace | None]:
    """Validate and precompute bounding boxes, perspective matrices, and masks once per lot geometry."""
    normalized = normalize_spaces(spaces)
    prepared: list[PreparedSpace | None] = []
    for index, space in enumerate(normalized):
        if space_error(space, width, height):
            prepared.append(None)
            continue
        points = np.asarray(space["points"], dtype=np.float32)
        x0 = max(0, int(math.floor(float(points[:, 0].min()))))
        y0 = max(0, int(math.floor(float(points[:, 1].min()))))
        x1 = min(width, int(math.ceil(float(points[:, 0].max()))))
        y1 = min(height, int(math.ceil(float(points[:, 1].max()))))
        if x1 <= x0 or y1 <= y0:
            prepared.append(None)
            continue
        local = points - np.asarray([x0, y0], dtype=np.float32)
        polygon_int = np.rint(points).astype(np.int32)
        polygon_int[:, 0] = np.clip(polygon_int[:, 0], 0, max(0, width - 1))
        polygon_int[:, 1] = np.clip(polygon_int[:, 1], 0, max(0, height - 1))

        transform = None
        out_size = None
        mask = None
        if space["type"] in {"quadrilateral", "rotated_rectangle"}:
            corners = order_quadrilateral(local.tolist())
            top = np.linalg.norm(corners[1] - corners[0])
            bottom = np.linalg.norm(corners[2] - corners[3])
            right = np.linalg.norm(corners[2] - corners[1])
            left = np.linalg.norm(corners[3] - corners[0])
            out_w, out_h = max(2, round((top + bottom) / 2)), max(2, round((left + right) / 2))
            target = np.asarray([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
            transform = cv2.getPerspectiveTransform(corners, target)
            out_size = (out_w, out_h)
            pw, ph = out_w, out_h
        else:
            pw, ph = x1 - x0, y1 - y0
            if space["type"] == "polygon":
                mask = np.zeros((ph, pw), dtype=np.uint8)
                cv2.fillPoly(mask, [np.rint(local).astype(np.int32)], 255)

        aspect_ratio = max(pw / max(1, ph), ph / max(1, pw))
        prepared.append(
            PreparedSpace(
                index=index,
                space_id=str(space["id"]),
                shape_type=str(space["type"]),
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                aspect_ratio=float(aspect_ratio),
                polygon_int=polygon_int,
                transform=transform,
                out_size=out_size,
                mask=mask,
            )
        )
    return prepared


def extract_prepared_patch(image: np.ndarray, item: PreparedSpace) -> np.ndarray:
    """Fast ROI crop using precomputed perspective or polygon data."""
    crop = image[item.y0 : item.y1, item.x0 : item.x1]
    if item.transform is not None and item.out_size is not None:
        return cv2.warpPerspective(crop, item.transform, item.out_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if item.mask is not None:
        return cv2.bitwise_and(crop, crop, mask=item.mask)
    return crop


def _shared_neighbor_side(space_a: dict, space_b: dict) -> str | None:
    """Return which side of space_b directly faces adjacent space_a, or None."""
    pa = np.asarray(space_a["points"], dtype=np.float32)
    pb = np.asarray(space_b["points"], dtype=np.float32)
    ax0, ay0, ax1, ay1 = float(pa[:, 0].min()), float(pa[:, 1].min()), float(pa[:, 0].max()), float(pa[:, 1].max())
    bx0, by0, bx1, by1 = float(pb[:, 0].min()), float(pb[:, 1].min()), float(pb[:, 0].max()), float(pb[:, 1].max())
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    aw, ah = max(1.0, ax1 - ax0), max(1.0, ay1 - ay0)
    max_gap_x = 0.25 * min(aw, bw)
    max_gap_y = 0.25 * min(ah, bh)

    y_overlap = max(0.0, min(ay1, by1) - max(ay0, by0))
    x_overlap = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    if y_overlap >= 0.4 * min(ah, bh):
        if abs(ax1 - bx0) <= max_gap_x and (ax0 + ax1) < (bx0 + bx1):
            return "left"
        if abs(bx1 - ax0) <= max_gap_x and (ax0 + ax1) > (bx0 + bx1):
            return "right"
    if x_overlap >= 0.4 * min(aw, bw):
        if abs(ay1 - by0) <= max_gap_y and (ay0 + ay1) < (by0 + by1):
            return "top"
        if abs(by1 - ay0) <= max_gap_y and (ay0 + ay1) > (by0 + ay1):
            return "bottom"
    return None


def find_adjacent_pairs(spaces: list) -> dict[int, list[tuple[int, str]]]:
    """Map each space index b to neighboring (a_index, side_on_b) pairs."""
    normalized = normalize_spaces(spaces)
    neighbors: dict[int, list[tuple[int, str]]] = {}
    for b_idx, sp_b in enumerate(normalized):
        pairs: list[tuple[int, str]] = []
        for a_idx, sp_a in enumerate(normalized):
            if a_idx == b_idx:
                continue
            side = _shared_neighbor_side(sp_a, sp_b)
            if side is not None:
                pairs.append((a_idx, side))
        if pairs:
            neighbors[b_idx] = pairs
    return neighbors


def connected_border_intrusion(patch: np.ndarray, side: str) -> tuple[float, float]:
    """
    Detect contiguous non-pavement object structure entering from `side` of `patch`.

    Uses the bay's own far half as an adaptive Lab-space appearance reference so it works
    across asphalt, concrete, brick cobblestone, shadows, and any vehicle color without
    hardcoded color rules. Only keeps 8-connected components anchored at `side`.
    """
    ph, pw = patch.shape[:2]
    pad_y = min(4, ph // 10)
    pad_x = min(4, pw // 10)
    inner = patch[pad_y : ph - pad_y, pad_x : pw - pad_x]
    ih, iw = inner.shape[:2]
    if ih < 8 or iw < 8:
        return 0.0, 0.0

    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB).astype(np.float32)
    if side == "left":
        ref = lab[:, iw // 2 :]
    elif side == "right":
        ref = lab[:, : iw // 2]
    elif side == "top":
        ref = lab[ih // 2 :, :]
    else:
        ref = lab[: ih // 2, :]

    med = np.median(ref.reshape(-1, 3), axis=0)
    mad = np.median(np.abs(ref.reshape(-1, 3) - med), axis=0)
    scale = np.maximum(mad * 3.2, np.array([20.0, 9.0, 9.0], dtype=np.float32))
    dist = np.linalg.norm((lab - med) / scale, axis=2)
    mask = (dist > 1.45).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    edge_band = 2
    min_area = max(12, int(0.02 * ih * iw))
    keep = np.zeros_like(mask, dtype=bool)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < min_area:
            continue
        comp = labels == lbl
        touches = (
            (side == "left" and np.any(comp[:, :edge_band]))
            or (side == "right" and np.any(comp[:, -edge_band:]))
            or (side == "top" and np.any(comp[:edge_band, :]))
            or (side == "bottom" and np.any(comp[-edge_band:, :]))
        )
        if touches:
            keep |= comp

    if not np.any(keep):
        return 0.0, 0.0
    frac = float(keep.mean())
    ys, xs = np.where(keep)
    if side == "left":
        depth = float((xs.max() + 1) / iw)
    elif side == "right":
        depth = float((iw - xs.min()) / iw)
    elif side == "top":
        depth = float((ys.max() + 1) / ih)
    else:
        depth = float((ih - ys.min()) / ih)
    return frac, depth
