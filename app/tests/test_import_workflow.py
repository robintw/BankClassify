"""Integration tests for the complete import workflow."""

import pytest
import tempfile
import sqlite3
from pathlib import Path
from datetime import date
from app.parsers.detector import detect_and_parse
from app.db.repository import (
    insert_transactions,
    log_import_run,
    get_transactions_from_import,
)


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


class TestImportWorkflow:
    """Test the complete import workflow."""

    def test_end_to_end_import(self, temp_db):
        """Test complete import workflow: detect, parse, insert, log."""
        # Create a sample Visa TD CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Date,Posted Date,Merchant Name,Merchant Category,Amount\n")
            f.write("2024-01-15,2024-01-16,COFFEE SHOP,Restaurants,5.50\n")
            f.write("2024-01-16,2024-01-17,GAS STATION,Fuel,45.00\n")
            f.write("2024-01-17,2024-01-18,GROCERY STORE,Groceries,87.23\n")
            f.flush()
            csv_path = Path(f.name)

        try:
            # Step 1: Detect format and parse
            fmt, transactions = detect_and_parse(csv_path)
            assert fmt == "visa_td"
            assert len(transactions) == 3

            # Step 2: Insert transactions
            inserted, skipped = insert_transactions(temp_db, transactions, csv_path.name)
            assert inserted == 3
            assert skipped == 0

            # Step 3: Log the import run
            log_import_run(
                temp_db,
                csv_path.name,
                fmt,
                inserted,
                skipped,
                status="ok",
            )

            # Step 4: Verify data in database
            imported_txns = get_transactions_from_import(temp_db, csv_path.name)
            assert len(imported_txns) == 3

            # Verify transaction details
            descriptions = [t["description"] for t in imported_txns]
            assert "COFFEE SHOP" in descriptions
            assert "GAS STATION" in descriptions
            assert "GROCERY STORE" in descriptions

        finally:
            csv_path.unlink()

    def test_duplicate_import_detection(self, temp_db):
        """Test that duplicate imports are properly skipped."""
        # Create a sample CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Date,Posted Date,Merchant Name,Merchant Category,Amount\n")
            f.write("2024-01-15,2024-01-16,COFFEE SHOP,Restaurants,5.50\n")
            f.write("2024-01-16,2024-01-17,GAS STATION,Fuel,45.00\n")
            f.flush()
            csv_path = Path(f.name)

        try:
            # First import
            fmt1, txns1 = detect_and_parse(csv_path)
            inserted1, skipped1 = insert_transactions(temp_db, txns1, csv_path.name)
            log_import_run(temp_db, csv_path.name, fmt1, inserted1, skipped1)

            assert inserted1 == 2
            assert skipped1 == 0

            # Second import of same file (should skip all as duplicates)
            fmt2, txns2 = detect_and_parse(csv_path)
            inserted2, skipped2 = insert_transactions(temp_db, txns2, csv_path.name)
            log_import_run(
                temp_db,
                csv_path.name + "_2",
                fmt2,
                inserted2,
                skipped2,
            )

            assert inserted2 == 0
            assert skipped2 == 2

            # Verify only 2 transactions in database
            cursor = temp_db.cursor()
            cursor.execute("SELECT COUNT(*) FROM transactions")
            total = cursor.fetchone()[0]
            assert total == 2

        finally:
            csv_path.unlink()

    def test_import_error_logging(self, temp_db):
        """Test that errors are properly logged."""
        # Create an invalid CSV
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Invalid,Headers,Format\n")
            f.write("data1,data2,data3\n")
            f.flush()
            csv_path = Path(f.name)

        try:
            # Try to detect format
            with pytest.raises(ValueError):
                detect_and_parse(csv_path)

            # Log the error
            log_import_run(
                temp_db,
                csv_path.name,
                None,
                0,
                0,
                status="error",
                error="Unable to detect CSV format",
            )

            # Verify error was logged
            cursor = temp_db.cursor()
            cursor.execute(
                "SELECT * FROM import_runs WHERE filename = ?",
                (csv_path.name,)
            )
            row = cursor.fetchone()
            assert row is not None
            assert row["status"] == "error"
            assert "Unable to detect CSV format" in row["error_message"]

        finally:
            csv_path.unlink()

    def test_multiple_imports_same_database(self, temp_db):
        """Test managing multiple import files in the same database."""
        csv_paths = []

        try:
            # Create and import 3 different CSV files
            for file_num in range(3):
                with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
                    f.write("Date,Posted Date,Merchant Name,Merchant Category,Amount\n")
                    for i in range(2):
                        f.write(
                            f"2024-01-{15 + file_num},2024-01-{16 + file_num},"
                            f"MERCHANT {file_num}-{i},Category,{10 + i}.00\n"
                        )
                    f.flush()
                    csv_path = Path(f.name)
                    csv_paths.append(csv_path)

                    # Detect, parse, insert
                    fmt, transactions = detect_and_parse(csv_path)
                    inserted, skipped = insert_transactions(temp_db, transactions, csv_path.name)
                    log_import_run(temp_db, csv_path.name, fmt, inserted, skipped)

            # Verify all transactions imported
            cursor = temp_db.cursor()
            cursor.execute("SELECT COUNT(*) FROM transactions")
            total_txns = cursor.fetchone()[0]
            assert total_txns == 6  # 3 files * 2 transactions each

            # Verify import runs logged
            cursor.execute("SELECT COUNT(*) FROM import_runs")
            total_imports = cursor.fetchone()[0]
            assert total_imports == 3

        finally:
            for path in csv_paths:
                path.unlink(missing_ok=True)
