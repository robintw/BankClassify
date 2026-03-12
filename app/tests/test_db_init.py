"""Tests for database initialization module."""

import pytest
import sqlite3
from datetime import date

from app.db.init_db import init_db, get_connection
from app.models import Transaction


class TestDBInitialization:
    """Smoke tests for database initialization."""

    def test_db_creates_all_tables(self, tmp_path):
        """Test that init_db creates all 4 required tables."""
        db_path = tmp_path / "test.db"
        init_db(db_path)

        conn = get_connection(db_path)
        cursor = conn.cursor()

        # Query sqlite_master to get all user-defined table names (exclude sqlite_sequence)
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]

        # Verify all 4 required tables exist
        expected_tables = {
            "categorization_rules",
            "categories",
            "import_runs",
            "transactions",
        }
        assert set(tables) == expected_tables
        conn.close()

    def test_db_idempotent(self, tmp_path):
        """Test that calling init_db twice doesn't raise an error.

        The schema uses IF NOT EXISTS, so running it multiple times should be safe.
        """
        db_path = tmp_path / "test.db"

        # Call init_db twice - should not raise any errors
        init_db(db_path)
        init_db(db_path)  # Should be idempotent

        # Verify database is still accessible and has the required tables
        conn = get_connection(db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        count = cursor.fetchone()[0]
        assert count == 4
        conn.close()

    def test_transaction_model_hash_field(self):
        """Test that Transaction dataclass has an id field.

        The Transaction model should have an 'id' field which represents
        the SHA-256 hash for deduplication.
        """
        # Create a Transaction instance
        txn = Transaction(
            id="abc123def456",
            date=date(2024, 1, 15),
            description="Test transaction",
            amount=-25.50,
        )

        # Verify the id field exists and has the expected value
        assert hasattr(txn, "id")
        assert txn.id == "abc123def456"

    def test_connection_returns_row_factory(self, tmp_path):
        """Test that get_connection returns a connection with Row factory.

        The row_factory should be set to sqlite3.Row for dict-like access to rows.
        """
        db_path = tmp_path / "test.db"
        init_db(db_path)

        conn = get_connection(db_path)

        # Verify row_factory is set to sqlite3.Row
        assert conn.row_factory == sqlite3.Row

        # Test that rows can be accessed like dicts
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' LIMIT 1"
        )
        row = cursor.fetchone()
        if row:
            # Row should support dict-like access
            assert row["name"] is not None

        conn.close()
