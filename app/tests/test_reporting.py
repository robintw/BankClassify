"""Tests for reporting repository queries."""

import pytest
import sqlite3
import tempfile
from pathlib import Path
from datetime import date
from app.db.repository import (
    get_spend_by_category,
    get_transactions_for_category,
    get_date_range,
    insert_transactions,
)
from app.models.transaction import Transaction


@pytest.fixture
def temp_db():
    """Create a temporary database with seed data for reporting tests."""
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

    CREATE TABLE IF NOT EXISTS categories (
        name TEXT PRIMARY KEY,
        parent_name TEXT,
        created_at TEXT DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS categorization_rules (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pattern TEXT NOT NULL,
        category TEXT NOT NULL,
        created_at TEXT DEFAULT (datetime('now')),
        UNIQUE(pattern, category)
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

    # Insert seed data: 5 transactions with known categories and amounts
    seed_transactions = [
        Transaction(
            id="txn001",
            date=date(2024, 1, 10),
            description="Grocery Store",
            amount=-50.00,
            user_category="Food",
            source_file="test.csv",
            bank_format="visa_td",
        ),
        Transaction(
            id="txn002",
            date=date(2024, 1, 15),
            description="Gas Station",
            amount=-40.00,
            user_category="Transport",
            source_file="test.csv",
            bank_format="visa_td",
        ),
        Transaction(
            id="txn003",
            date=date(2024, 1, 20),
            description="Coffee Shop",
            amount=-5.00,
            user_category="Food",
            source_file="test.csv",
            bank_format="visa_td",
        ),
        Transaction(
            id="txn004",
            date=date(2024, 1, 25),
            description="Salary Deposit",
            amount=3000.00,  # positive amount (income)
            user_category="Income",
            source_file="test.csv",
            bank_format="visa_td",
        ),
        Transaction(
            id="txn005",
            date=date(2024, 2, 5),
            description="Restaurant",
            amount=-25.00,
            user_category="Food",
            source_file="test.csv",
            bank_format="visa_td",
        ),
    ]

    insert_transactions(conn, seed_transactions, "test.csv")

    yield conn

    conn.close()
    Path(db_path).unlink()


class TestGetSpendByCategory:
    """Tests for get_spend_by_category."""

    def test_spend_by_category_sums_correctly(self, temp_db):
        """Test that spending is correctly summed by category."""
        df = get_spend_by_category(
            temp_db,
            start_date="2024-01-01",
            end_date="2024-02-28",
        )

        # Should have 2 categories: Food and Transport (Income excluded)
        assert len(df) == 2

        # Find Food row and verify sum
        food_row = df[df['category'] == 'Food']
        assert not food_row.empty
        assert food_row['total_amount'].values[0] == -80.00  # -50 - 5 - 25
        assert food_row['transaction_count'].values[0] == 3

        # Find Transport row and verify sum
        transport_row = df[df['category'] == 'Transport']
        assert not transport_row.empty
        assert transport_row['total_amount'].values[0] == -40.00
        assert transport_row['transaction_count'].values[0] == 1

    def test_only_expenses_included(self, temp_db):
        """Test that only negative amounts (expenses) are included."""
        df = get_spend_by_category(
            temp_db,
            start_date="2024-01-01",
            end_date="2024-02-28",
        )

        # Income category (positive amount) should not be included
        assert 'Income' not in df['category'].values

        # All amounts should be negative
        assert (df['total_amount'] < 0).all()

    def test_date_range_filter_works(self, temp_db):
        """Test that date range filtering works correctly."""
        # Only query January transactions
        df = get_spend_by_category(
            temp_db,
            start_date="2024-01-01",
            end_date="2024-01-31",
        )

        # Should only have Food and Transport (February restaurant excluded)
        assert len(df) == 2
        food_row = df[df['category'] == 'Food']
        assert food_row['total_amount'].values[0] == -55.00  # -50 - 5, excluding Feb restaurant

    def test_pct_adds_to_100(self, temp_db):
        """Test that pct_of_total column sums to 100."""
        df = get_spend_by_category(
            temp_db,
            start_date="2024-01-01",
            end_date="2024-02-28",
        )

        # All rows should have pct_of_total column
        assert 'pct_of_total' in df.columns

        # Percentages should sum to ~100
        pct_sum = df['pct_of_total'].sum()
        assert abs(pct_sum - 100.0) < 0.01


class TestGetTransactionsForCategory:
    """Tests for get_transactions_for_category."""

    def test_returns_all_transactions_for_category(self, temp_db):
        """Test that all transactions for a category are returned."""
        df = get_transactions_for_category(
            temp_db,
            category="Food",
            start_date="2024-01-01",
            end_date="2024-02-28",
        )

        # Should return 3 Food transactions
        assert len(df) == 3
        assert set(df['description'].values) == {
            "Grocery Store", "Coffee Shop", "Restaurant"
        }

    def test_filters_by_category_exactly(self, temp_db):
        """Test that only the specified category is returned."""
        df = get_transactions_for_category(
            temp_db,
            category="Transport",
            start_date="2024-01-01",
            end_date="2024-02-28",
        )

        # Should return 1 Transport transaction
        assert len(df) == 1
        assert df['description'].values[0] == "Gas Station"
        assert df['user_category'].values[0] == "Transport"

    def test_respects_date_range(self, temp_db):
        """Test that date range is respected."""
        df = get_transactions_for_category(
            temp_db,
            category="Food",
            start_date="2024-01-01",
            end_date="2024-01-31",
        )

        # Should only return January Food transactions (2, not 3)
        assert len(df) == 2
        assert set(df['description'].values) == {
            "Grocery Store", "Coffee Shop"
        }

    def test_returns_empty_for_nonexistent_category(self, temp_db):
        """Test that empty DataFrame is returned for nonexistent category."""
        df = get_transactions_for_category(
            temp_db,
            category="NonexistentCategory",
            start_date="2024-01-01",
            end_date="2024-02-28",
        )

        assert df.empty


class TestGetDateRange:
    """Tests for get_date_range."""

    def test_date_range_returns_correct_bounds(self, temp_db):
        """Test that correct min and max dates are returned."""
        min_date, max_date = get_date_range(temp_db)

        assert min_date == "2024-01-10"
        assert max_date == "2024-02-05"

    def test_date_range_is_string_tuple(self, temp_db):
        """Test that date range returns tuple of strings."""
        result = get_date_range(temp_db)

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], str)
        assert isinstance(result[1], str)

    def test_date_range_empty_database(self):
        """Test that empty strings are returned for empty database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name

        conn = sqlite3.connect(db_path)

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
        """
        conn.executescript(schema)
        conn.commit()

        min_date, max_date = get_date_range(conn)

        assert min_date == ""
        assert max_date == ""

        conn.close()
        Path(db_path).unlink()
