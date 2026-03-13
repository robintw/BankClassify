"""
Database connection management for Spend Classifier.
Provides a per-call SQLite connection to avoid sharing a single connection
object across Streamlit's threaded sessions.
"""

from .init_db import get_connection, init_db, DB_PATH


def get_cached_connection():
    """
    Get a SQLite database connection.

    Returns a fresh connection each call so that concurrent Streamlit
    sessions never share the same sqlite3.Connection object. SQLite's
    file-level locking serializes concurrent writes safely.

    This function initializes the database if it doesn't exist yet.

    Returns:
        sqlite3.Connection: Database connection
    """
    init_db()
    return get_connection()
