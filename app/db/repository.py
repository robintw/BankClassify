"""
Database repository for transaction and import tracking operations.
Provides functions to insert transactions, deduplicate, and log import runs.
"""

import sqlite3
from typing import Optional
from datetime import datetime
import pandas as pd
from app.models.transaction import Transaction


def apply_rules_to_transaction(
    conn: sqlite3.Connection,
    txn_id: str,
    description: str,
) -> bool:
    """
    Apply existing categorization rules to a newly inserted transaction.

    Checks all rules whose pattern is a case-insensitive substring of the
    description and sets user_category to the first matching rule's category.

    Args:
        conn: SQLite database connection
        txn_id: Transaction ID to update
        description: Transaction description to match against rules

    Returns:
        True if a rule was applied, False otherwise
    """
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT pattern, category FROM categorization_rules ORDER BY id"
        )
        rules = cursor.fetchall()
    except sqlite3.OperationalError:
        # categorization_rules table may not exist yet; skip rule application
        return False
    for pattern, category in rules:
        if pattern.lower() in description.lower():
            conn.execute(
                "UPDATE transactions SET user_category = ? WHERE id = ?",
                (category, txn_id),
            )
            return True
    return False


def insert_transactions(
    conn: sqlite3.Connection,
    transactions: list[Transaction],
    source_file: str,
) -> tuple[int, int]:
    """
    Insert transactions into the database with INSERT OR IGNORE deduplication.

    Skips transactions that already exist (based on transaction ID hash).
    Applies any existing categorization rules to newly inserted transactions.
    Returns counts of inserted and skipped transactions.

    Args:
        conn: SQLite database connection
        transactions: List of Transaction objects to insert
        source_file: Source filename for reference

    Returns:
        Tuple of (inserted_count, skipped_count)
    """
    inserted = 0
    skipped = 0

    for txn in transactions:
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO transactions
            (id, date, description, amount, raw_category, user_category, source_file, bank_format)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                txn.id,
                txn.date.isoformat(),
                txn.description,
                txn.amount,
                txn.raw_category,
                txn.user_category,
                txn.source_file or source_file,
                txn.bank_format,
            ),
        )
        if cursor.rowcount == 1:
            inserted += 1
            apply_rules_to_transaction(conn, txn.id, txn.description)
        else:
            skipped += 1

    conn.commit()
    return inserted, skipped


def log_import_run(
    conn: sqlite3.Connection,
    filename: str,
    bank_format: Optional[str],
    rows_imported: int,
    rows_skipped: int,
    status: str = "ok",
    error: Optional[str] = None,
) -> None:
    """
    Log an import run to the import_runs table.

    Args:
        conn: SQLite database connection
        filename: Name of the imported file
        bank_format: Detected bank format (None if error)
        rows_imported: Number of rows successfully imported
        rows_skipped: Number of rows skipped (duplicates)
        status: Import status ('ok' or 'error')
        error: Error message if status is 'error'
    """
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO import_runs
        (filename, bank_format, rows_imported, rows_skipped, status, error_message)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (filename, bank_format, rows_imported, rows_skipped, status, error)
    )
    conn.commit()


def get_recent_imports(
    conn: sqlite3.Connection,
    limit: int = 10,
) -> list[dict]:
    """
    Get recent import runs.

    Args:
        conn: SQLite database connection
        limit: Maximum number of recent imports to return

    Returns:
        List of import run records (as dicts)
    """
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, filename, bank_format, rows_imported, rows_skipped, status,
               error_message, imported_at
        FROM import_runs
        ORDER BY imported_at DESC
        LIMIT ?
        """,
        (limit,)
    )
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def get_transactions_from_import(
    conn: sqlite3.Connection,
    filename: str,
    limit: int = 10,
) -> list[dict]:
    """
    Get transactions from a specific import by filename.

    Args:
        conn: SQLite database connection
        filename: Source filename to query
        limit: Maximum number of transactions to return

    Returns:
        List of transaction records (as dicts)
    """
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, date, description, amount, raw_category, user_category,
               source_file, bank_format, imported_at
        FROM transactions
        WHERE source_file = ?
        ORDER BY date DESC
        LIMIT ?
        """,
        (filename, limit)
    )
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def get_import_history(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Get complete import history as a pandas DataFrame.

    Retrieves all import runs ordered by import time (newest first).
    Suitable for display in Streamlit tables.

    Args:
        conn: SQLite database connection

    Returns:
        DataFrame with columns: id, filename, bank_format, rows_imported,
        rows_skipped, status, error_message, imported_at
    """
    query = """
        SELECT id, filename, bank_format, rows_imported, rows_skipped, status,
               error_message, imported_at
        FROM import_runs
        ORDER BY imported_at DESC
    """
    return pd.read_sql_query(query, conn)


def get_uncategorized(conn: sqlite3.Connection, limit: int = 500) -> pd.DataFrame:
    """
    Return transactions where user_category IS NULL.

    Args:
        conn: SQLite database connection
        limit: Maximum number of transactions to return (default 500)

    Returns:
        DataFrame of uncategorized transactions ordered by date descending
    """
    query = """
        SELECT id, date, description, amount, raw_category, user_category,
               source_file, bank_format, imported_at
        FROM transactions
        WHERE user_category IS NULL
        ORDER BY date DESC
        LIMIT ?
    """
    return pd.read_sql_query(query, conn, params=(limit,))


def get_all_categories(conn: sqlite3.Connection) -> list:
    """
    Return distinct category names from categories table plus any used in transactions.

    Args:
        conn: SQLite database connection

    Returns:
        Sorted list of unique category names
    """
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT name FROM categories
        UNION
        SELECT DISTINCT user_category FROM transactions
        WHERE user_category IS NOT NULL
        ORDER BY name
        """
    )
    return [row[0] for row in cursor.fetchall()]


def save_category(
    conn: sqlite3.Connection,
    transaction_id: str,
    category: str,
) -> None:
    """
    Set user_category for a single transaction and ensure the category exists.

    Args:
        conn: SQLite database connection
        transaction_id: Transaction ID to update
        category: Category name to assign
    """
    conn.execute(
        "INSERT OR IGNORE INTO categories (name) VALUES (?)",
        (category,),
    )
    conn.execute(
        "UPDATE transactions SET user_category = ? WHERE id = ?",
        (category, transaction_id),
    )
    conn.commit()


def _escape_like_pattern(pattern: str) -> str:
    """
    Escape SQLite LIKE metacharacters in a pattern string.

    Escapes ``%``, ``_``, and ``\\`` so that they are treated as literal
    characters when used inside a LIKE expression with ``ESCAPE '\\'``.

    Args:
        pattern: Raw user-supplied substring pattern

    Returns:
        Pattern with ``%``, ``_``, and ``\\`` replaced by their escaped forms
    """
    pattern = pattern.replace("\\", "\\\\")
    pattern = pattern.replace("%", "\\%")
    pattern = pattern.replace("_", "\\_")
    return pattern


def save_bulk_category(
    conn: sqlite3.Connection,
    description_pattern: str,
    category: str,
) -> tuple:
    """
    Apply category to all transactions where description LIKE %pattern%.
    Also saves a categorization_rule for future imports.

    Metacharacters ``%`` and ``_`` in *description_pattern* are escaped so
    that the LIKE match treats them as literals.

    Args:
        conn: SQLite database connection
        description_pattern: Substring pattern to match against descriptions
        category: Category name to apply

    Returns:
        Tuple of (updated_transaction_count, rule_id)
    """
    conn.execute(
        "INSERT OR IGNORE INTO categories (name) VALUES (?)",
        (category,),
    )

    escaped = _escape_like_pattern(description_pattern)
    cursor = conn.execute(
        """
        UPDATE transactions
        SET user_category = ?
        WHERE description LIKE ? ESCAPE '\\'
          AND (user_category IS NULL)
        """,
        (category, f"%{escaped}%"),
    )
    updated_count = cursor.rowcount

    rule_cursor = conn.execute(
        """
        INSERT OR IGNORE INTO categorization_rules (pattern, category)
        VALUES (?, ?)
        """,
        (description_pattern, category),
    )
    if rule_cursor.lastrowid and rule_cursor.rowcount == 1:
        rule_id = rule_cursor.lastrowid
    else:
        # Rule already existed — fetch its id
        row = conn.execute(
            "SELECT id FROM categorization_rules WHERE pattern = ? AND category = ?",
            (description_pattern, category),
        ).fetchone()
        rule_id = row[0] if row else 0

    conn.commit()
    return (updated_count, rule_id)


def get_merchant_match_count(conn: sqlite3.Connection, pattern: str) -> int:
    """
    Count uncategorized transactions whose description matches pattern.

    Metacharacters ``%`` and ``_`` in *pattern* are escaped so that the LIKE
    match treats them as literals.

    Args:
        conn: SQLite database connection
        pattern: Substring pattern to match against descriptions

    Returns:
        Number of uncategorized transactions matching the pattern
    """
    escaped = _escape_like_pattern(pattern)
    cursor = conn.execute(
        """
        SELECT COUNT(*) FROM transactions
        WHERE user_category IS NULL
          AND description LIKE ? ESCAPE '\\'
        """,
        (f"%{escaped}%",),
    )
    return cursor.fetchone()[0]


def get_spend_by_category(
    conn: sqlite3.Connection,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Returns DataFrame: category, total_amount, transaction_count, pct_of_total.
    Only includes rows where user_category IS NOT NULL and amount < 0 (expenses).

    Args:
        conn: SQLite database connection
        start_date: Start date (ISO format YYYY-MM-DD)
        end_date: End date (ISO format YYYY-MM-DD)

    Returns:
        DataFrame with columns: category, total_amount, transaction_count, pct_of_total
    """
    query = """
        SELECT
            user_category as category,
            SUM(amount) as total_amount,
            COUNT(*) as transaction_count
        FROM transactions
        WHERE user_category IS NOT NULL
          AND amount < 0
          AND date >= ?
          AND date <= ?
        GROUP BY user_category
        ORDER BY total_amount ASC
    """
    df = pd.read_sql_query(query, conn, params=(start_date, end_date))

    if df.empty:
        df['pct_of_total'] = []
        return df

    total = df['total_amount'].sum()
    df['pct_of_total'] = (df['total_amount'] / total * 100).round(2)

    return df


def get_transactions_for_category(
    conn: sqlite3.Connection,
    category: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Returns all transactions for the given category in the date range.

    Args:
        conn: SQLite database connection
        category: Category name to filter by
        start_date: Start date (ISO format YYYY-MM-DD)
        end_date: End date (ISO format YYYY-MM-DD)

    Returns:
        DataFrame with all transactions for the given category
    """
    query = """
        SELECT id, date, description, amount, raw_category, user_category,
               source_file, bank_format, imported_at
        FROM transactions
        WHERE user_category = ?
          AND date >= ?
          AND date <= ?
        ORDER BY date DESC
    """
    return pd.read_sql_query(query, conn, params=(category, start_date, end_date))


def get_date_range(conn: sqlite3.Connection) -> tuple[str, str]:
    """
    Returns (min_date, max_date) of all transactions in DB.

    Args:
        conn: SQLite database connection

    Returns:
        Tuple of (min_date, max_date) as ISO format strings (YYYY-MM-DD)
        Returns ("", "") if no transactions exist
    """
    cursor = conn.execute(
        "SELECT MIN(date), MAX(date) FROM transactions"
    )
    row = cursor.fetchone()

    if row[0] is None or row[1] is None:
        return ("", "")

    return (row[0], row[1])
