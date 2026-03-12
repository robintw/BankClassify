"""Tests for Amex parser."""

import pytest
from pathlib import Path
from datetime import date
import tempfile
import csv

from app.parsers.amex import AmexParser
from app.models.transaction import Transaction


class TestAmexParser:
    """Test cases for AmexParser."""

    @pytest.fixture
    def parser(self):
        """Create an AmexParser instance."""
        return AmexParser()

    @pytest.fixture
    def sample_csv(self, tmp_path):
        """Create a sample Amex CSV file for testing."""
        csv_file = tmp_path / "sample_amex.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Airline",
                "ELIZA HENSHAW",
                "XXX-XXXXX-72004",
                "Airline",
                "13/08/2025",
                "August",
                "WESTJET AIRLINES 410000 CAMBRIDGE BAY",
                "262.90",
                " ",
                "",
            ],
            [
                "Meals",
                "JOHN DOE",
                "XXX-XXXXX-12345",
                "Restaurants",
                "10/08/2025",
                "August",
                "COFFEE SHOP ABC",
                "12.50",
                " ",
                "",
            ],
            [
                "Travel",
                "JANE SMITH",
                "XXX-XXXXX-54321",
                "Accommodation",
                "15/08/2025",
                "August",
                "HOTEL XYZ BOOKING",
                "1200.00",
                " ",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        return csv_file

    @pytest.fixture
    def sample_csv_with_credits(self, tmp_path):
        """Create a sample Amex CSV with credit entries."""
        csv_file = tmp_path / "sample_amex_credits.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Refunds",
                "JOHN DOE",
                "XXX-XXXXX-12345",
                "Refunds",
                "10/08/2025",
                "August",
                "REFUND - AIRLINE TICKET",
                " ",
                "100.00",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        return csv_file

    def test_format_name(self, parser):
        """Test that FORMAT_NAME is correctly set."""
        assert parser.FORMAT_NAME == "amex"

    def test_required_columns(self, parser):
        """Test that REQUIRED_COLUMNS are correctly set."""
        expected_columns = [
            "Transaction",
            "Charges $",
            "Credits $",
            "Category",
            "Date",
            "Card Member",
        ]
        assert parser.REQUIRED_COLUMNS == expected_columns

    def test_can_parse_with_all_required_columns(self, parser):
        """Test can_parse returns True when all required columns present."""
        headers = [
            "Category",
            "Card Member",
            "Account Number",
            "Sub-Category",
            "Date",
            "Month-Billed",
            "Transaction",
            "Charges $",
            "Credits $",
            "Personal Spend",
        ]
        assert parser.can_parse(headers) is True

    def test_can_parse_missing_transaction(self, parser):
        """Test can_parse returns False when Transaction is missing."""
        headers = [
            "Category",
            "Card Member",
            "Charges $",
            "Credits $",
            "Date",
        ]
        assert parser.can_parse(headers) is False

    def test_can_parse_missing_date(self, parser):
        """Test can_parse returns False when Date is missing."""
        headers = [
            "Transaction",
            "Charges $",
            "Credits $",
            "Category",
            "Card Member",
        ]
        assert parser.can_parse(headers) is False

    def test_can_parse_empty_headers(self, parser):
        """Test can_parse returns False with empty headers."""
        headers = []
        assert parser.can_parse(headers) is False

    def test_parse_sample_csv(self, parser, sample_csv):
        """Test parsing a sample CSV file."""
        transactions = parser.parse(sample_csv)

        assert isinstance(transactions, list)
        assert len(transactions) == 3

        # Check first transaction
        txn1 = transactions[0]
        assert isinstance(txn1, Transaction)
        assert txn1.date == date(2025, 8, 13)
        assert txn1.description == "WESTJET AIRLINES 410000 CAMBRIDGE BAY"
        assert txn1.amount == -262.90  # Charge should be negative
        assert txn1.raw_category == "Airline"  # Same category and sub-category
        assert txn1.source_file == "sample_amex.csv"
        assert txn1.bank_format == "amex"

        # Check second transaction
        txn2 = transactions[1]
        assert txn2.date == date(2025, 8, 10)
        assert txn2.description == "COFFEE SHOP ABC"
        assert txn2.amount == -12.50
        assert txn2.raw_category == "Meals / Restaurants"  # Different categories

        # Check third transaction
        txn3 = transactions[2]
        assert txn3.date == date(2025, 8, 15)
        assert txn3.amount == -1200.00

    def test_parse_charges_negation(self, parser, sample_csv):
        """Test that charges are negated (expenses are negative)."""
        transactions = parser.parse(sample_csv)

        # All amounts should be negative (all are charges)
        for txn in transactions:
            assert txn.amount < 0

    def test_parse_credits_positive(self, parser, sample_csv_with_credits):
        """Test that credits are positive (income)."""
        transactions = parser.parse(sample_csv_with_credits)

        assert len(transactions) == 1
        # Credit should be positive
        assert transactions[0].amount == 100.00

    def test_parse_description_stripping(self, parser, sample_csv):
        """Test that transaction descriptions are stripped of whitespace."""
        transactions = parser.parse(sample_csv)

        for txn in transactions:
            # Description should not have leading/trailing whitespace
            assert txn.description == txn.description.strip()

    def test_parse_raw_category_stripping(self, parser, sample_csv):
        """Test that categories are stripped of whitespace."""
        transactions = parser.parse(sample_csv)

        for txn in transactions:
            if txn.raw_category:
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
            ["13/08/2025", "262.90"],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        with pytest.raises(ValueError):
            parser.parse(csv_file)

    def test_parse_handles_dd_mm_yyyy_date_format(self, parser, tmp_path):
        """Test parsing with DD/MM/YYYY date format."""
        csv_file = tmp_path / "date_format.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Test",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Test",
                "13/08/2025",
                "August",
                "TEST TRANSACTION",
                "100.00",
                " ",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = parser.parse(csv_file)
        assert len(transactions) == 1
        assert transactions[0].date == date(2025, 8, 13)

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

    def test_parse_category_with_subcategory_different(self, parser, tmp_path):
        """Test that category and subcategory are combined when different."""
        csv_file = tmp_path / "categories.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Travel",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Accommodation",
                "13/08/2025",
                "August",
                "HOTEL BOOKING",
                "150.00",
                " ",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = parser.parse(csv_file)
        assert transactions[0].raw_category == "Travel / Accommodation"

    def test_parse_category_same_as_subcategory(self, parser, tmp_path):
        """Test that only category is used when subcategory is the same."""
        csv_file = tmp_path / "categories_same.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Airline",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Airline",
                "13/08/2025",
                "August",
                "AIRLINE TICKET",
                "500.00",
                " ",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = parser.parse(csv_file)
        assert transactions[0].raw_category == "Airline"

    def test_parse_handles_amount_with_comma(self, parser, tmp_path):
        """Test parsing amount with comma separator."""
        csv_file = tmp_path / "amount_format.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Business",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Business",
                "13/08/2025",
                "August",
                "CONFERENCE REGISTRATION",
                "5,488.97",
                " ",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = parser.parse(csv_file)
        assert len(transactions) == 1
        assert transactions[0].amount == -5488.97

    def test_parse_skips_empty_amount_rows(self, parser, tmp_path):
        """Test that rows with no amount (both charges and credits empty) are skipped."""
        csv_file = tmp_path / "empty_amount.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Test",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Test",
                "13/08/2025",
                "August",
                "TRANSACTION WITH NO AMOUNT",
                " ",
                " ",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = parser.parse(csv_file)
        assert len(transactions) == 0

    def test_parse_handles_both_charges_and_credits_present(self, parser, tmp_path):
        """Test behavior when both charges and credits are present (charges should take priority)."""
        csv_file = tmp_path / "both_amounts.csv"
        rows = [
            [
                "Category",
                "Card Member",
                "Account Number",
                "Sub-Category",
                "Date",
                "Month-Billed",
                "Transaction",
                "Charges $",
                "Credits $",
                "Personal Spend",
            ],
            [
                "Test",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Test",
                "13/08/2025",
                "August",
                "TEST TRANSACTION",
                "100.00",
                "50.00",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = parser.parse(csv_file)
        assert len(transactions) == 1
        # Charges should take priority
        assert transactions[0].amount == -100.00
