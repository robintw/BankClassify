"""
Database initialization module for Spend Classifier.
Provides functions to initialize the SQLite database from schema.
"""

import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).parent.parent / "spend.db"
SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """
    Get a SQLite database connection.

    Args:
        db_path: Path to the database file. Defaults to app/spend.db.

    Returns:
        sqlite3.Connection: Database connection with row factory set to sqlite3.Row
                           for dict-like access to rows.
    """
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """
    Initialize the database by executing the schema.

    Creates all tables defined in schema.sql if they don't already exist.
    This function is idempotent - calling it multiple times is safe.

    Args:
        db_path: Path to the database file. Defaults to app/spend.db.
    """
    schema = SCHEMA_PATH.read_text()
    conn = get_connection(db_path)
    conn.executescript(schema)
    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_PATH}")
