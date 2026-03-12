"""Tests for database repository operations."""

import pytest
import sqlite3
import tempfile
from pathlib import Path
from datetime import date
from app.db.repository import (
    insert_transactions,
    log_import_run,
    get_recent_imports,
    get_transactions_from_import,
)
from app.models.transaction import Transaction


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = f.name

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Create tables
    schema = """
    CREATE TABLE IF NOT EXISTS transactions (
        id TEXT PRIMARY KEY,
        date TEXT NOT NULL,
        description TEXT NOT NULL,
        amount REAL NOT NULL,
        raw_category TEXT,
        user_category TEXT,
        source_file TEXT,
        bank_format TEXT,
        imported_at TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS import_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        bank_format TEXT,
        rows_imported INTEGER DEFAULT 0,
        rows_skipped INTEGER DEFAULT 0,
        status TEXT DEFAULT 'ok',
        error_message TEXT,
        imported_at TEXT DEFAULT (datetime('now'))
    );
    """
    conn.executescript(schema)
    conn.commit()

    yield conn

    conn.close()
    Path(db_path).unlink()


class TestInsertTransactions:
    """Test transaction insertion and deduplication."""

    def test_insert_new_transactions(self, temp_db):
        """Test inserting new transactions."""
        transactions = [
            Transaction(
                id="hash1",
                date=date(2024, 1, 15),
                description="Coffee Shop",
                amount=-5.50,
                raw_category="Restaurants",
                source_file="test.csv",
                bank_format="visa_td",
            ),
            Transaction(
                id="hash2",
                date=date(2024, 1, 16),
                description="Gas Station",
                amount=-45.00,
                raw_category="Fuel",
                source_file="test.csv",
                bank_format="visa_td",
            ),
        ]

        inserted, skipped = insert_transactions(temp_db, transactions, "test.csv")

        assert inserted == 2
        assert skipped == 0

        # Verify data in database
        cursor = temp_db.cursor()
        cursor.execute("SELECT COUNT(*) FROM transactions")
        assert cursor.fetchone()[0] == 2

    def test_insert_duplicate_transactions(self, temp_db):
        """Test deduplication of existing transactions."""
        txn1 = Transaction(
            id="hash1",
            date=date(2024, 1, 15),
            description="Coffee Shop",
            amount=-5.50,
        )

        # Insert first time
        inserted1, skipped1 = insert_transactions(temp_db, [txn1], "test1.csv")
        assert inserted1 == 1
        assert skipped1 == 0

        # Try to insert duplicate
        inserted2, skipped2 = insert_transactions(temp_db, [txn1], "test2.csv")
        assert inserted2 == 0
        assert skipped2 == 1

    def test_insert_mixed_new_and_duplicates(self, temp_db):
        """Test inserting mix of new and duplicate transactions."""
        txn1 = Transaction(
            id="hash1",
            date=date(2024, 1, 15),
            description="Coffee Shop",
            amount=-5.50,
        )
        txn2 = Transaction(
            id="hash2",
            date=date(2024, 1, 16),
            description="Gas Station",
            amount=-45.00,
        )

        # Insert first transaction
        insert_transactions(temp_db, [txn1], "test.csv")

        # Insert mix of duplicate and new
        inserted, skipped = insert_transactions(
            temp_db, [txn1, txn2], "test2.csv"
        )

        assert inserted == 1
        assert skipped == 1


class TestLogImportRun:
    """Test import run logging."""

    def test_log_successful_import(self, temp_db):
        """Test logging a successful import."""
        log_import_run(
            temp_db,
            filename="test.csv",
            bank_format="visa_td",
            rows_imported=10,
            rows_skipped=2,
            status="ok",
        )

        cursor = temp_db.cursor()
        cursor.execute("SELECT * FROM import_runs WHERE filename = ?", ("test.csv",))
        row = cursor.fetchone()

        assert row is not None
        assert row["filename"] == "test.csv"
        assert row["bank_format"] == "visa_td"
        assert row["rows_imported"] == 10
        assert row["rows_skipped"] == 2
        assert row["status"] == "ok"
        assert row["error_message"] is None

    def test_log_failed_import(self, temp_db):
        """Test logging a failed import."""
        error_msg = "CSV format not recognized"

        log_import_run(
            temp_db,
            filename="invalid.csv",
            bank_format=None,
            rows_imported=0,
            rows_skipped=0,
            status="error",
            error=error_msg,
        )

        cursor = temp_db.cursor()
        cursor.execute(
            "SELECT * FROM import_runs WHERE filename = ?", ("invalid.csv",)
        )
        row = cursor.fetchone()

        assert row is not None
        assert row["status"] == "error"
        assert row["error_message"] == error_msg
        assert row["bank_format"] is None


class TestGetRecentImports:
    """Test retrieving recent import runs."""

    def test_get_recent_imports(self, temp_db):
        """Test getting recent imports with limit."""
        for i in range(5):
            log_import_run(
                temp_db,
                filename=f"test{i}.csv",
                bank_format="visa_td",
                rows_imported=10,
                rows_skipped=2,
            )

        imports = get_recent_imports(temp_db, limit=3)

        # Should return exactly 3 imports
        assert len(imports) == 3
        # All returned imports should have the expected fields
        for imp in imports:
            assert "filename" in imp
            assert "bank_format" in imp
            assert imp["bank_format"] == "visa_td"
            assert imp["rows_imported"] == 10

    def test_get_recent_imports_empty(self, temp_db):
        """Test getting recent imports when table is empty."""
        imports = get_recent_imports(temp_db)

        assert len(imports) == 0


class TestGetTransactionsFromImport:
    """Test retrieving transactions from a specific import."""

    def test_get_transactions_from_import(self, temp_db):
        """Test getting transactions from a specific import."""
        transactions = [
            Transaction(
                id="hash1",
                date=date(2024, 1, 15),
                description="Coffee Shop",
                amount=-5.50,
                source_file="test.csv",
                bank_format="visa_td",
            ),
            Transaction(
                id="hash2",
                date=date(2024, 1, 16),
                description="Gas Station",
                amount=-45.00,
                source_file="test.csv",
                bank_format="visa_td",
            ),
        ]

        insert_transactions(temp_db, transactions, "test.csv")

        result = get_transactions_from_import(temp_db, "test.csv")

        assert len(result) == 2
        assert result[0]["description"] in ["Coffee Shop", "Gas Station"]

    def test_get_transactions_from_import_limit(self, temp_db):
        """Test limit parameter."""
        transactions = [
            Transaction(
                id=f"hash{i}",
                date=date(2024, 1, i + 1),
                description=f"Txn {i}",
                amount=-float(i),
                source_file="test.csv",
            )
            for i in range(15)
        ]

        insert_transactions(temp_db, transactions, "test.csv")

        result = get_transactions_from_import(temp_db, "test.csv", limit=5)

        assert len(result) == 5

    def test_get_transactions_from_nonexistent_import(self, temp_db):
        """Test getting transactions from nonexistent import."""
        result = get_transactions_from_import(temp_db, "nonexistent.csv")

        assert len(result) == 0
