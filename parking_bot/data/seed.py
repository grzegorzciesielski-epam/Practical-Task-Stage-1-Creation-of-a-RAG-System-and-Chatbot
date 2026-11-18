"""Seed the SQLite database: python -m parking_bot.data.seed"""
from parking_bot.config import get_settings
from parking_bot.db import init_db

if __name__ == "__main__":
    init_db()
    print(f"Seeded SQLite database at {get_settings().sqlite_path}")
