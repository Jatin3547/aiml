from __future__ import annotations

import csv
import io
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

DETECTION_FIELDS = (
    "id", "created_at", "source", "model", "total_spaces", "available_spaces",
    "occupied_spaces", "unknown_spaces", "occupancy_pct", "recommended_zone",
)


class DetectionDatabase:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connection() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, source TEXT NOT NULL,
                model TEXT NOT NULL, total_spaces INTEGER NOT NULL, available_spaces INTEGER NOT NULL,
                occupied_spaces INTEGER NOT NULL, unknown_spaces INTEGER NOT NULL,
                occupancy_pct REAL NOT NULL, recommended_zone TEXT
            )""")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def add(self, source: str, model: str, counts: dict, recommended_zone: str | None) -> None:
        total = int(counts.get("total", 0)); occupied = int(counts.get("occupied", 0)); available = int(counts.get("available", 0)); unknown = int(counts.get("unknown", 0))
        if min(total, occupied, available, unknown) < 0:
            raise ValueError("Detection counts cannot be negative.")
        if total != occupied + available + unknown:
            raise ValueError("Total spaces must equal available, occupied, and unknown spaces combined.")
        pct = occupied / (occupied + available) * 100 if occupied + available else 0.0
        with self.connection() as connection:
            connection.execute("INSERT INTO detections(created_at,source,model,total_spaces,available_spaces,occupied_spaces,unknown_spaces,occupancy_pct,recommended_zone) VALUES(?,?,?,?,?,?,?,?,?)", (datetime.now(timezone.utc).isoformat(), source, model, total, available, occupied, unknown, pct, recommended_zone))

    def rows(self, limit: int = 100) -> list[dict]:
        if limit < 1:
            raise ValueError("History limit must be at least 1.")
        with self.connection() as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute("SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def csv(self, limit: int = 100) -> str:
        rows = self.rows(limit)
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=DETECTION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        return output.getvalue()
