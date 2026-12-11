from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class DetectionDatabase:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, source TEXT NOT NULL,
                model TEXT NOT NULL, total_spaces INTEGER NOT NULL, available_spaces INTEGER NOT NULL,
                occupied_spaces INTEGER NOT NULL, unknown_spaces INTEGER NOT NULL,
                occupancy_pct REAL NOT NULL, recommended_zone TEXT
            )""")

    def connect(self):
        return sqlite3.connect(self.path)

    def add(self, source: str, model: str, counts: dict, recommended_zone: str | None) -> None:
        total = int(counts.get("total", 0)); occupied = int(counts.get("occupied", 0)); available = int(counts.get("available", 0)); unknown = int(counts.get("unknown", 0))
        pct = occupied / (occupied + available) * 100 if occupied + available else 0.0
        with self.connect() as connection:
            connection.execute("INSERT INTO detections(created_at,source,model,total_spaces,available_spaces,occupied_spaces,unknown_spaces,occupancy_pct,recommended_zone) VALUES(?,?,?,?,?,?,?,?,?)", (datetime.now(timezone.utc).isoformat(), source, model, total, available, occupied, unknown, pct, recommended_zone))

    def rows(self, limit: int = 100) -> list[dict]:
        with self.connect() as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute("SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def csv(self, limit: int = 100) -> str:
        rows = self.rows(limit); output = io.StringIO(); writer = csv.DictWriter(output, fieldnames=list(rows[0]) if rows else ["id"]); writer.writeheader(); writer.writerows(rows); return output.getvalue()
