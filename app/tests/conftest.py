"""Pytest configuration and shared fixtures for tests."""

import pytest
import sqlite3
from pathlib import Path
from app.db.init_db import init_db, get_connection


@pytest.fixture
def db_conn(tmp_path):
    """
    Provide an in-memory database connection for tests.

    Creates a fresh test database in the tmp_path and initializes it.
    The connection has row_factory set to sqlite3.Row for dict-like access.

    Yields:
        sqlite3.Connection: A connection to the test database
    """
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    yield conn
    conn.close()
