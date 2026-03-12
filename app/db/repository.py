"""
Database repository for transaction and import tracking operations.
Provides functions to insert transactions, deduplicate, and log import runs.
"""

import sqlite3
from typing import Optional
from datetime import datetime
from app.models.transaction import Transaction


def insert_transactions(
    conn: sqlite3.Connection,
    transactions: list[Transaction],
    source_file: str,
) -> tuple[int, int]:
    """
    Insert transactions into the database with deduplication.

    Skips transactions that already exist (based on transaction ID hash).
    Returns counts of inserted and skipped transactions.

    Args:
        conn: SQLite database connection
        transactions: List of Transaction objects to insert
        source_file: Source filename for reference

    Returns:
        Tuple of (inserted_count, skipped_count)
    """
    cursor = conn.cursor()
    inserted = 0
    skipped = 0

    for txn in transactions:
        try:
            # Check if transaction already exists
            cursor.execute(
                "SELECT id FROM transactions WHERE id = ?",
                (txn.id,)
            )
            if cursor.fetchone():
                skipped += 1
                continue

            # Insert new transaction
            cursor.execute(
                """
                INSERT INTO transactions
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
                )
            )
            inserted += 1
        except sqlite3.IntegrityError:
            # Handle duplicate key error
            skipped += 1
        except Exception as e:
            # Log but don't fail on individual transaction errors
            print(f"Warning: Failed to insert transaction {txn.id}: {e}")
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
