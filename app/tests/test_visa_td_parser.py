"""Tests for Visa TD parser."""

import pytest
from pathlib import Path
from datetime import date
import tempfile
import csv

from app.parsers.visa_td import VisaTDParser
from app.models.transaction import Transaction


class TestVisaTDParser:
    """Test cases for VisaTDParser."""

    @pytest.fixture
    def parser(self):
        """Create a VisaTDParser instance."""
        return VisaTDParser()

    @pytest.fixture
    def sample_csv(self, tmp_path):
        """Create a sample Visa TD CSV file for testing."""
        csv_file = tmp_path / "sample_visa.csv"
        rows = [
            [
                "Date",
                "Posted Date",
                "Reference Number",
                "Activity Type",
                "Status",
                "Transaction Card Number",
                "Merchant Category",
                "Merchant Name",
                "Merchant City",
                "Merchant State/Province",
                "Merchant Country",
                "Merchant Postal Code/Zip",
                "Amount",
                "Rewards",
                "Name on Card",
            ],
            [
                "2026-02-12",
                "2026-02-13",
                '"74064496043820197996430"',
                "TRANS",
                "APPROVED",
                "************7684",
                "Transportation Services-not elsewhere classified",
                "BCF - OAK BAY, QUEEN OF",
                "VICTORIA",
                "BC",
                "CAN",
                "00000",
                "$3.50",
                "2",
                "MACKLYN HARDY",
            ],
            [
                "2026-02-10",
                "2026-02-11",
                '"12345678901234567890"',
                "TRANS",
                "APPROVED",
                "************1234",
                "Restaurants",
                "COFFEE SHOP ABC",
                "VANCOUVER",
                "BC",
                "CAN",
                "V6B1A1",
                "$12.50",
                "0",
                "MACKLYN HARDY",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        return csv_file

    def test_format_name(self, parser):
        """Test that FORMAT_NAME is correctly set."""
        assert parser.FORMAT_NAME == "visa_td"

    def test_required_columns(self, parser):
        """Test that REQUIRED_COLUMNS are correctly set."""
        expected_columns = [
            "Merchant Name",
            "Merchant Category",
            "Amount",
            "Date",
            "Posted Date",
        ]
        assert parser.REQUIRED_COLUMNS == expected_columns

    def test_can_parse_with_all_required_columns(self, parser):
        """Test can_parse returns True when all required columns present."""
        headers = [
            "Date",
            "Posted Date",
            "Merchant Name",
            "Merchant Category",
            "Amount",
            "Extra Column",
        ]
        assert parser.can_parse(headers) is True

    def test_can_parse_missing_merchant_name(self, parser):
        """Test can_parse returns False when Merchant Name is missing."""
        headers = ["Date", "Posted Date", "Merchant Category", "Amount"]
        assert parser.can_parse(headers) is False

    def test_can_parse_missing_amount(self, parser):
        """Test can_parse returns False when Amount is missing."""
        headers = ["Date", "Posted Date", "Merchant Name", "Merchant Category"]
        assert parser.can_parse(headers) is False

    def test_can_parse_empty_headers(self, parser):
        """Test can_parse returns False with empty headers."""
        headers = []
        assert parser.can_parse(headers) is False

    def test_parse_sample_csv(self, parser, sample_csv):
        """Test parsing a sample CSV file."""
        transactions = parser.parse(sample_csv)

        assert isinstance(transactions, list)
        assert len(transactions) == 2

        # Check first transaction
        txn1 = transactions[0]
        assert isinstance(txn1, Transaction)
        assert txn1.date == date(2026, 2, 12)
        assert txn1.description == "BCF - OAK BAY, QUEEN OF"
        assert txn1.amount == -3.50  # Amount should be negated
        assert (
            txn1.raw_category
            == "Transportation Services-not elsewhere classified"
        )
        assert txn1.source_file == "sample_visa.csv"
        assert txn1.bank_format == "visa_td"

        # Check second transaction
        txn2 = transactions[1]
        assert txn2.date == date(2026, 2, 10)
        assert txn2.description == "COFFEE SHOP ABC"
        assert txn2.amount == -12.50  # Amount should be negated
        assert txn2.raw_category == "Restaurants"

    def test_parse_amount_negation(self, parser, sample_csv):
        """Test that amounts are negated (charges are expenses)."""
        transactions = parser.parse(sample_csv)

        # All amounts should be negative (expenses)
        for txn in transactions:
            assert txn.amount < 0

    def test_parse_description_stripping(self, parser, sample_csv):
        """Test that merchant names are stripped of whitespace."""
        transactions = parser.parse(sample_csv)

        for txn in transactions:
            # Description should not have leading/trailing whitespace
            assert txn.description == txn.description.strip()

    def test_parse_raw_category_stripping(self, parser, sample_csv):
        """Test that merchant categories are stripped of whitespace."""
        transactions = parser.parse(sample_csv)

        for txn in transactions:
            # Raw category should not have leading/trailing whitespace
            assert txn.raw_category == txn.raw_category.strip()

    def test_transaction_id_is_generated(self, parser, sample_csv):
        """Test that transaction ID (hash) is generated."""
        transactions = parser.parse(sample_csv)

        for txn in transactions:
            # Hash should be 64 hex characters (SHA256)
            assert len(txn.id) == 64
            assert all(c in "0123456789abcdef" for c in txn.id)

    def test_transaction_id_deterministic(self, parser, sample_csv):
        """Test that transaction ID is deterministic."""
        transactions1 = parser.parse(sample_csv)
        transactions2 = parser.parse(sample_csv)

        # Same file parsed twice should produce same IDs
        assert len(transactions1) == len(transactions2)
        for t1, t2 in zip(transactions1, transactions2):
            assert t1.id == t2.id

    def test_parse_missing_required_columns_raises_error(self, parser, tmp_path):
        """Test that parsing CSV with missing required columns raises error."""
        csv_file = tmp_path / "invalid.csv"
        rows = [
            ["Date", "Amount"],  # Missing required columns
            ["2026-02-12", "$3.50"],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        with pytest.raises(ValueError):
            parser.parse(csv_file)

    def test_parse_handles_various_date_formats(self, parser, tmp_path):
        """Test parsing with different date formats."""
        csv_file = tmp_path / "date_formats.csv"
        rows = [
            [
                "Date",
                "Posted Date",
                "Merchant Name",
                "Merchant Category",
                "Amount",
            ],
            ["2026-02-12", "2026-02-13", "Shop A", "Retail", "$10.00"],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = parser.parse(csv_file)
        assert len(transactions) == 1
        assert transactions[0].date == date(2026, 2, 12)

    def test_parse_returns_transaction_objects(self, parser, sample_csv):
        """Test that parse returns proper Transaction objects."""
        transactions = parser.parse(sample_csv)

        for txn in transactions:
            assert isinstance(txn, Transaction)
            assert hasattr(txn, "id")
            assert hasattr(txn, "date")
            assert hasattr(txn, "description")
            assert hasattr(txn, "amount")
            assert hasattr(txn, "raw_category")
            assert hasattr(txn, "source_file")
            assert hasattr(txn, "bank_format")
