"""
Database connection management for Spend Classifier.
Provides cached SQLite connection using Streamlit's caching mechanism.
"""

import sqlite3
from pathlib import Path
import streamlit as st


@st.cache_resource
def get_cached_connection():
    """
    Get a cached SQLite database connection.

    The connection is cached using Streamlit's @st.cache_resource decorator
    to ensure a single connection is reused across Streamlit reruns.

    Returns:
        sqlite3.Connection: Cached database connection
    """
    # Database location in project root
    db_path = Path(__file__).parent.parent.parent / "spend_classifier.db"

    # Create connection with check_same_thread=False for Streamlit compatibility
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row  # Allow dict-like access to rows

    return conn
