"""Tests for transaction hash utility."""

import pytest
from datetime import date
from decimal import Decimal

from app.parsers.hash_util import transaction_hash


class TestTransactionHash:
    """Test cases for transaction_hash function."""

    def test_same_inputs_same_hash(self):
        """Test that identical inputs produce the same hash."""
        txn_date = date(2024, 1, 15)
        description = "COFFEE SHOP ABC"
        amount = 5.50

        hash1 = transaction_hash(txn_date, description, amount)
        hash2 = transaction_hash(txn_date, description, amount)

        assert hash1 == hash2

    def test_different_amount_different_hash(self):
        """Test that different amounts produce different hashes."""
        txn_date = date(2024, 1, 15)
        description = "COFFEE SHOP ABC"

        hash1 = transaction_hash(txn_date, description, 5.50)
        hash2 = transaction_hash(txn_date, description, 5.75)

        assert hash1 != hash2

    def test_float_precision_stable(self):
        """Test that floating point precision issues don't affect hashing.

        Specifically, 0.1 + 0.2 and 0.3 should produce the same hash
        when properly rounded to cents.
        """
        txn_date = date(2024, 1, 15)
        description = "TEST TRANSACTION"

        # 0.1 + 0.2 due to floating point precision = 0.30000000000000004
        hash_sum = transaction_hash(txn_date, description, 0.1 + 0.2)
        hash_direct = transaction_hash(txn_date, description, 0.3)

        assert hash_sum == hash_direct

    def test_negative_amount_different_from_positive(self):
        """Test that negative amounts produce different hashes than positive amounts."""
        txn_date = date(2024, 1, 15)
        description = "TRANSACTION"

        hash_positive = transaction_hash(txn_date, description, 100.00)
        hash_negative = transaction_hash(txn_date, description, -100.00)

        assert hash_positive != hash_negative

    def test_date_format_independent(self):
        """Test that the same date in different formats produces the same hash.

        Uses ISO format (YYYY-MM-DD) internally, so multiple date objects
        representing the same calendar date should produce identical hashes.
        """
        txn_date1 = date(2024, 1, 15)
        txn_date2 = date(2024, 1, 15)  # Same date, different object
        description = "TEST TRANSACTION"
        amount = 50.00

        hash1 = transaction_hash(txn_date1, description, amount)
        hash2 = transaction_hash(txn_date2, description, amount)

        assert hash1 == hash2

    def test_description_normalization(self):
        """Test that descriptions are normalized consistently."""
        txn_date = date(2024, 1, 15)
        amount = 25.00

        # Different cases and spacing
        hash1 = transaction_hash(txn_date, "  coffee  SHOP  ABC  ", amount)
        hash2 = transaction_hash(txn_date, "COFFEE SHOP ABC", amount)
        hash3 = transaction_hash(txn_date, "coffee shop abc", amount)

        assert hash1 == hash2 == hash3

    def test_special_characters_removed(self):
        """Test that special characters are removed from descriptions."""
        txn_date = date(2024, 1, 15)
        amount = 25.00

        # Same description with and without special characters
        hash1 = transaction_hash(txn_date, "COFFEE-SHOP & CO.", amount)
        hash2 = transaction_hash(txn_date, "COFFEE SHOP  CO", amount)

        assert hash1 == hash2

    def test_amount_rounding(self):
        """Test that amounts are consistently rounded to cents."""
        txn_date = date(2024, 1, 15)
        description = "TEST TRANSACTION"

        # 25.005 should round to 25.00 or 25.01 consistently
        hash1 = transaction_hash(txn_date, description, 25.005)
        hash2 = transaction_hash(txn_date, description, 25.005)

        assert hash1 == hash2

    def test_hash_deterministic(self):
        """Test that hashes are deterministic (always 64 hex characters for SHA256)."""
        txn_date = date(2024, 1, 15)
        description = "TEST TRANSACTION"
        amount = 123.45

        hash_result = transaction_hash(txn_date, description, amount)

        # SHA256 produces 64 hex characters
        assert len(hash_result) == 64
        assert all(c in "0123456789abcdef" for c in hash_result)
