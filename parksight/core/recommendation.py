from __future__ import annotations


def recommend_zone(predictions: list[dict], zones: dict[str, list[int]] | None = None) -> dict:
    """Recommend from actual predictions; ties use availability percentage."""
    if not predictions:
        return {"zone": None, "message": "No parking spaces are configured.", "zones": {}}
    if zones is None:
        zones = {"All spaces": list(range(len(predictions)))}
    if not zones:
        return {"zone": None, "message": "No parking zones are configured.", "zones": {}}
    summary: dict[str, dict] = {}
    for name, indexes in zones.items():
        unique_indexes = dict.fromkeys(i for i in indexes if isinstance(i, int) and 0 <= i < len(predictions))
        valid = [predictions[i] for i in unique_indexes]
        available = sum(1 for item in valid if item.get("status") == "ok" and item.get("is_empty"))
        occupied = sum(1 for item in valid if item.get("status") == "ok" and not item.get("is_empty"))
        unknown = len(valid) - available - occupied
        total = len(valid)
        summary[name] = {"total": total, "available": available, "occupied": occupied, "unknown": unknown, "availability_pct": available / total * 100 if total else 0.0}
    candidates = [item for item in summary.items() if item[1]["available"] > 0]
    best = max(candidates, key=lambda item: (item[1]["available"], item[1]["availability_pct"]), default=None)
    if best:
        message = f"Recommended zone: {best[0]}"
    elif not any(item["total"] for item in summary.values()):
        message = "No parking spaces are assigned to the configured zones."
    else:
        message = "All valid parking spaces are occupied."
    return {"zone": best[0] if best else None, "message": message, "zones": summary}
