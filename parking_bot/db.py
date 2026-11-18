"""SQLite access for dynamic data: availability, prices, working hours."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from parking_bot.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS availability (
    zone TEXT PRIMARY KEY, total_spaces INTEGER NOT NULL, free_spaces INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS prices (
    vehicle_type TEXT NOT NULL, period TEXT NOT NULL, price_eur REAL NOT NULL,
    PRIMARY KEY (vehicle_type, period)
);
CREATE TABLE IF NOT EXISTS working_hours (
    day TEXT PRIMARY KEY, opens TEXT, closes TEXT
);
"""

SEED = {
    "availability": [("A (covered)", 40, 12), ("B (open-air)", 80, 35), ("C (EV charging)", 10, 2)],
    "prices": [
        ("car", "hour", 3.0), ("car", "day", 20.0), ("car", "week", 100.0),
        ("motorcycle", "hour", 1.5), ("motorcycle", "day", 10.0), ("motorcycle", "week", 50.0),
    ],
    "working_hours": [
        ("Monday", "06:00", "23:00"), ("Tuesday", "06:00", "23:00"),
        ("Wednesday", "06:00", "23:00"), ("Thursday", "06:00", "23:00"),
        ("Friday", "06:00", "23:59"), ("Saturday", "08:00", "23:59"),
        ("Sunday", "08:00", "22:00"),
    ],
}


@contextmanager
def connect(path: Path | None = None):
    path = Path(path or get_settings().sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    """Create tables and (re)seed them with demo data."""
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        for table in SEED:
            conn.execute(f"DELETE FROM {table}")
        conn.executemany("INSERT INTO availability VALUES (?,?,?)", SEED["availability"])
        conn.executemany("INSERT INTO prices VALUES (?,?,?)", SEED["prices"])
        conn.executemany("INSERT INTO working_hours VALUES (?,?,?)", SEED["working_hours"])


def get_availability(path: Path | None = None) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute("SELECT zone, total_spaces, free_spaces FROM availability").fetchall()
    return [dict(r) for r in rows]


def get_prices(vehicle_type: str | None = None, path: Path | None = None) -> list[dict]:
    query, params = "SELECT vehicle_type, period, price_eur FROM prices", ()
    if vehicle_type:
        query += " WHERE vehicle_type = ?"
        params = (vehicle_type.lower(),)
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(query, params).fetchall()]


def get_working_hours(path: Path | None = None) -> list[dict]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute("SELECT day, opens, closes FROM working_hours").fetchall()]
