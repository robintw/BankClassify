"""
Database connection management for Spend Classifier.
Provides cached SQLite connection using Streamlit's caching mechanism.
"""

import streamlit as st
from .init_db import get_connection, init_db, DB_PATH


@st.cache_resource
def get_cached_connection():
    """
    Get a cached SQLite database connection.

    The connection is cached using Streamlit's @st.cache_resource decorator
    to ensure a single connection is reused across Streamlit reruns.

    This function initializes the database if it doesn't exist yet.

    Returns:
        sqlite3.Connection: Cached database connection
    """
    init_db()
    return get_connection()
