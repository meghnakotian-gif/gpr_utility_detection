"""SQLite database storage and retrieval for detected underground utilities."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

DB_PATH = Path("data/utility_map.db")


def init_db(db_path: str | Path = DB_PATH) -> None:
    """Create the SQLite database and utilities table if they do not exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS utilities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                class_name TEXT NOT NULL,
                confidence REAL,
                x1 REAL,
                y1 REAL,
                x2 REAL,
                y2 REAL,
                apex_x REAL,
                apex_y REAL,
                estimated_depth_m REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def save_detections(
    detections: list[dict],
    image_name: str,
    db_path: str | Path = DB_PATH,
) -> int:
    """Save a list of detection dicts for an image into the utilities table."""
    init_db(db_path)
    rows = [
        (
            image_name,
            det.get("class_name", ""),
            det.get("confidence"),
            det.get("x1"),
            det.get("y1"),
            det.get("x2"),
            det.get("y2"),
            det.get("apex_x"),
            det.get("apex_y"),
            det.get("estimated_depth_m"),
        )
        for det in detections
    ]

    with closing(sqlite3.connect(db_path)) as conn:
        conn.executemany(
            """
            INSERT INTO utilities (
                image_name, class_name, confidence,
                x1, y1, x2, y2, apex_x, apex_y, estimated_depth_m
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()

    return len(rows)


def get_all_detections(db_path: str | Path = DB_PATH) -> list[dict]:
    """Return all saved utility detections as a list of dicts."""
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("SELECT * FROM utilities ORDER BY id ASC")
        return [dict(row) for row in cursor.fetchall()]


if __name__ == "__main__":
    sample_detections = [
        {
            "class_name": "water_pipe",
            "confidence": 0.91,
            "x1": 100.0,
            "y1": 210.0,
            "x2": 220.0,
            "y2": 290.0,
            "apex_x": 160.0,
            "apex_y": 250.0,
            "estimated_depth_m": 1.172,
        },
        {
            "class_name": "electrical_cable",
            "confidence": 0.87,
            "x1": 380.0,
            "y1": 110.0,
            "x2": 450.0,
            "y2": 160.0,
            "apex_x": 415.0,
            "apex_y": 135.0,
            "estimated_depth_m": 0.633,
        },
    ]

    # Use a temporary database for the self-test so data/utility_map.db stays clean
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db = Path(tmp_dir) / "test_utility_map.db"
        init_db(test_db)
        inserted = save_detections(sample_detections, "sample_bscan.png", db_path=test_db)
        saved_rows = get_all_detections(db_path=test_db)
        print(f"Inserted {inserted} rows; fetched {len(saved_rows)} rows:")
        for row in saved_rows:
            print(row)
