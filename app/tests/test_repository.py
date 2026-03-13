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
    get_uncategorized,
    get_all_categories,
    save_category,
    save_bulk_category,
    apply_rules_to_transaction,
    get_merchant_match_count,
    _escape_like_pattern,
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_txn(txn_id: str, description: str, user_category=None) -> Transaction:
    return Transaction(
        id=txn_id,
        date=date(2024, 1, 15),
        description=description,
        amount=-10.00,
        user_category=user_category,
    )


class TestGetUncategorized:
    """Tests for get_uncategorized."""

    def test_returns_only_uncategorized(self, temp_db):
        """Only transactions with user_category IS NULL are returned."""
        txns = [
            _make_txn("u1", "Coffee Shop"),
            _make_txn("u2", "Grocery Store"),
            _make_txn("c1", "Gas Station", user_category="Transport"),
        ]
        insert_transactions(temp_db, txns, "test.csv")

        df = get_uncategorized(temp_db)

        assert set(df["id"].tolist()) == {"u1", "u2"}

    def test_limit_is_respected(self, temp_db):
        """Limit parameter caps returned rows."""
        txns = [_make_txn(f"u{i}", f"Shop {i}") for i in range(10)]
        insert_transactions(temp_db, txns, "test.csv")

        df = get_uncategorized(temp_db, limit=3)

        assert len(df) == 3

    def test_empty_when_all_categorized(self, temp_db):
        """Returns empty DataFrame when all transactions are categorized."""
        txns = [_make_txn("c1", "Coffee", user_category="Food")]
        insert_transactions(temp_db, txns, "test.csv")

        df = get_uncategorized(temp_db)

        assert df.empty

    def test_default_limit_500(self, temp_db):
        """Default limit is 500 rows."""
        txns = [_make_txn(f"u{i}", f"Shop {i}") for i in range(10)]
        insert_transactions(temp_db, txns, "test.csv")

        df = get_uncategorized(temp_db)  # default limit=500

        assert len(df) == 10


class TestGetAllCategories:
    """Tests for get_all_categories."""

    def test_returns_categories_from_table(self, temp_db):
        """Returns names from categories table."""
        temp_db.execute("INSERT INTO categories (name) VALUES ('Food')")
        temp_db.execute("INSERT INTO categories (name) VALUES ('Transport')")
        temp_db.commit()

        cats = get_all_categories(temp_db)

        assert "Food" in cats
        assert "Transport" in cats

    def test_returns_categories_from_transactions(self, temp_db):
        """Returns categories used in transactions even if not in categories table."""
        txns = [_make_txn("t1", "Gym", user_category="Health")]
        insert_transactions(temp_db, txns, "test.csv")

        cats = get_all_categories(temp_db)

        assert "Health" in cats

    def test_deduplication(self, temp_db):
        """Same category in both tables appears only once."""
        temp_db.execute("INSERT INTO categories (name) VALUES ('Food')")
        temp_db.commit()
        txns = [_make_txn("t1", "Pizza", user_category="Food")]
        insert_transactions(temp_db, txns, "test.csv")

        cats = get_all_categories(temp_db)

        assert cats.count("Food") == 1

    def test_empty_when_no_categories(self, temp_db):
        """Returns empty list when no categories exist."""
        assert get_all_categories(temp_db) == []


class TestSaveCategory:
    """Tests for save_category."""

    def test_sets_user_category(self, temp_db):
        """Sets user_category on the specified transaction."""
        txns = [_make_txn("t1", "Starbucks")]
        insert_transactions(temp_db, txns, "test.csv")

        save_category(temp_db, "t1", "Coffee")

        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't1'"
        ).fetchone()
        assert row[0] == "Coffee"

    def test_ensures_category_exists(self, temp_db):
        """Inserts category into categories table."""
        txns = [_make_txn("t1", "Starbucks")]
        insert_transactions(temp_db, txns, "test.csv")

        save_category(temp_db, "t1", "Coffee")

        row = temp_db.execute(
            "SELECT name FROM categories WHERE name = 'Coffee'"
        ).fetchone()
        assert row is not None

    def test_does_not_duplicate_category(self, temp_db):
        """Saving same category twice does not raise or duplicate."""
        temp_db.execute("INSERT INTO categories (name) VALUES ('Food')")
        temp_db.commit()
        txns = [_make_txn("t1", "Pizza")]
        insert_transactions(temp_db, txns, "test.csv")

        # Should not raise
        save_category(temp_db, "t1", "Food")

        count = temp_db.execute(
            "SELECT COUNT(*) FROM categories WHERE name = 'Food'"
        ).fetchone()[0]
        assert count == 1


class TestEscapeLikePattern:
    """Tests for the _escape_like_pattern helper."""

    def test_percent_is_escaped(self):
        """Percent sign is escaped to \\%."""
        assert _escape_like_pattern("100%") == "100\\%"

    def test_underscore_is_escaped(self):
        """Underscore is escaped to \\_."""
        assert _escape_like_pattern("order_id") == "order\\_id"

    def test_backslash_is_escaped(self):
        """Backslash is escaped to \\\\."""
        assert _escape_like_pattern("C:\\path") == "C:\\\\path"

    def test_plain_text_unchanged(self):
        """Text without metacharacters is returned unchanged."""
        assert _escape_like_pattern("Starbucks") == "Starbucks"

    def test_multiple_metacharacters(self):
        """Multiple metacharacters all escaped in one pass."""
        assert _escape_like_pattern("50% off_sale") == "50\\% off\\_sale"


class TestSaveBulkCategory:
    """Tests for save_bulk_category."""

    def test_updates_matching_transactions(self, temp_db):
        """Applies category to all matching uncategorized transactions."""
        txns = [
            _make_txn("t1", "Starbucks Coffee"),
            _make_txn("t2", "Starbucks Reserve"),
            _make_txn("t3", "McDonald's"),
        ]
        insert_transactions(temp_db, txns, "test.csv")

        updated, rule_id = save_bulk_category(temp_db, "Starbucks", "Coffee")

        assert updated == 2
        assert rule_id > 0
        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't3'"
        ).fetchone()
        assert row[0] is None

    def test_saves_categorization_rule(self, temp_db):
        """Creates a rule in categorization_rules table."""
        txns = [_make_txn("t1", "Shell Gas")]
        insert_transactions(temp_db, txns, "test.csv")

        save_bulk_category(temp_db, "Shell", "Transport")

        row = temp_db.execute(
            "SELECT category FROM categorization_rules WHERE pattern = 'Shell'"
        ).fetchone()
        assert row is not None
        assert row[0] == "Transport"

    def test_returns_zero_when_no_matches(self, temp_db):
        """Returns 0 updated when no transactions match the pattern."""
        updated, rule_id = save_bulk_category(temp_db, "NoMatch", "Misc")
        assert updated == 0

    def test_idempotent_rule_creation(self, temp_db):
        """Calling twice with same pattern/category does not raise."""
        txns = [_make_txn("t1", "Amazon")]
        insert_transactions(temp_db, txns, "test.csv")

        save_bulk_category(temp_db, "Amazon", "Shopping")
        # Second call should not raise
        save_bulk_category(temp_db, "Amazon", "Shopping")

        count = temp_db.execute(
            "SELECT COUNT(*) FROM categorization_rules WHERE pattern = 'Amazon'"
        ).fetchone()[0]
        assert count == 1

    def test_percent_metachar_not_wildcard(self, temp_db):
        """Percent sign in pattern is treated as literal, not a LIKE wildcard."""
        txns = [
            _make_txn("t1", "Cash Back 100% Reward"),
            _make_txn("t2", "Other Store"),
        ]
        insert_transactions(temp_db, txns, "test.csv")

        # A bare '%' would match every row; with escaping it matches only t1
        updated, _ = save_bulk_category(temp_db, "100%", "Rewards")

        assert updated == 1
        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't2'"
        ).fetchone()
        assert row[0] is None

    def test_underscore_metachar_not_wildcard(self, temp_db):
        """Underscore in pattern is treated as literal, not single-char wildcard."""
        txns = [
            _make_txn("t1", "order_id 42"),
            _make_txn("t2", "orderXid 99"),
        ]
        insert_transactions(temp_db, txns, "test.csv")

        # '_' as wildcard would match both; with escaping only t1 matches
        updated, _ = save_bulk_category(temp_db, "order_id", "Shopping")

        assert updated == 1
        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't2'"
        ).fetchone()
        assert row[0] is None

    def test_does_not_overwrite_existing_category(self, temp_db):
        """Already-categorized transactions must not be overwritten by bulk update."""
        txns = [
            _make_txn("t1", "Starbucks Coffee"),          # uncategorized
            _make_txn("t2", "Starbucks Reserve", user_category="Treat"),  # already set
        ]
        insert_transactions(temp_db, txns, "test.csv")

        updated, _ = save_bulk_category(temp_db, "Starbucks", "Coffee")

        # Only t1 should be updated
        assert updated == 1

        # t2's existing category must be preserved
        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't2'"
        ).fetchone()
        assert row[0] == "Treat"

        # t1 should now have the new category
        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't1'"
        ).fetchone()
        assert row[0] == "Coffee"


class TestApplyRulesToTransaction:
    """Tests for apply_rules_to_transaction."""

    def test_returns_true_when_rule_matches(self, temp_db):
        """Returns True and applies category when a matching rule exists."""
        temp_db.execute(
            "INSERT INTO categorization_rules (pattern, category) VALUES ('Starbucks', 'Coffee')"
        )
        temp_db.commit()
        txns = [_make_txn("t1", "Starbucks Coffee")]
        insert_transactions(temp_db, txns, "test.csv")
        # Clear category set during insert
        temp_db.execute("UPDATE transactions SET user_category = NULL WHERE id = 't1'")
        temp_db.commit()

        result = apply_rules_to_transaction(temp_db, "t1", "Starbucks Coffee")

        assert result is True
        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't1'"
        ).fetchone()
        assert row[0] == "Coffee"

    def test_returns_false_when_no_rule_matches(self, temp_db):
        """Returns False when no rule pattern matches the description."""
        temp_db.execute(
            "INSERT INTO categorization_rules (pattern, category) VALUES ('McDonald', 'FastFood')"
        )
        temp_db.commit()
        txns = [_make_txn("t1", "Starbucks")]
        insert_transactions(temp_db, txns, "test.csv")

        result = apply_rules_to_transaction(temp_db, "t1", "Starbucks")

        assert result is False

    def test_applies_first_matching_rule(self, temp_db):
        """When multiple rules match, only the first is applied."""
        temp_db.execute(
            "INSERT INTO categorization_rules (pattern, category) VALUES ('Star', 'Entertainment')"
        )
        temp_db.execute(
            "INSERT INTO categorization_rules (pattern, category) VALUES ('Starbucks', 'Coffee')"
        )
        temp_db.commit()
        txns = [_make_txn("t1", "Starbucks")]
        insert_transactions(temp_db, txns, "test.csv")
        temp_db.execute("UPDATE transactions SET user_category = NULL WHERE id = 't1'")
        temp_db.commit()

        apply_rules_to_transaction(temp_db, "t1", "Starbucks")

        row = temp_db.execute(
            "SELECT user_category FROM transactions WHERE id = 't1'"
        ).fetchone()
        # First inserted rule should win
        assert row[0] == "Entertainment"


class TestGetMerchantMatchCount:
    """Tests for get_merchant_match_count."""

    def test_counts_uncategorized_matches(self, temp_db):
        """Returns count of uncategorized transactions matching pattern."""
        txns = [
            _make_txn("t1", "Starbucks Coffee"),
            _make_txn("t2", "Starbucks Reserve"),
            _make_txn("t3", "McDonald's"),
            _make_txn("t4", "Starbucks Drive", user_category="Coffee"),
        ]
        insert_transactions(temp_db, txns, "test.csv")

        count = get_merchant_match_count(temp_db, "Starbucks")

        # t4 is categorized, so only t1 and t2 should count
        assert count == 2

    def test_returns_zero_when_no_match(self, temp_db):
        """Returns 0 when no uncategorized transactions match."""
        assert get_merchant_match_count(temp_db, "NoMatch") == 0

    def test_case_insensitive_pattern(self, temp_db):
        """Pattern matching is case-insensitive via LIKE."""
        txns = [_make_txn("t1", "STARBUCKS")]
        insert_transactions(temp_db, txns, "test.csv")

        # SQLite LIKE is case-insensitive for ASCII by default
        count = get_merchant_match_count(temp_db, "starbucks")

        assert count == 1

    def test_percent_metachar_not_wildcard_in_count(self, temp_db):
        """Percent sign in pattern is treated as literal when counting matches."""
        txns = [
            _make_txn("t1", "Cashback 5% Reward"),
            _make_txn("t2", "Other Store"),
        ]
        insert_transactions(temp_db, txns, "test.csv")

        # Without escaping, '5%' would match both rows
        count = get_merchant_match_count(temp_db, "5%")

        assert count == 1

    def test_underscore_metachar_not_wildcard_in_count(self, temp_db):
        """Underscore in pattern is treated as literal when counting matches."""
        txns = [
            _make_txn("t1", "order_id 42"),
            _make_txn("t2", "orderXid 99"),
        ]
        insert_transactions(temp_db, txns, "test.csv")

        count = get_merchant_match_count(temp_db, "order_id")

        assert count == 1
