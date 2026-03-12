"""Comprehensive tests for all parsers and the detector.

This module tests:
- Visa TD parser with real test data
- Amex parser with real test data
- Format detector with both formats
- Deduplication behavior
- Amount negation for charges
- Parse utility functions
"""

import pytest
import tempfile
import csv
from pathlib import Path
from datetime import date

from app.parsers.visa_td import VisaTDParser
from app.parsers.amex import AmexParser
from app.parsers.detector import detect_and_parse
from app.parsers.parse_utils import parse_amount
from app.models.transaction import Transaction
from app.db.repository import insert_transactions


class TestVisaTDParserWithRealData:
    """Test Visa TD parser using real test data."""

    @pytest.fixture
    def parser(self):
        """Create a VisaTDParser instance."""
        return VisaTDParser()

    @pytest.fixture
    def visa_test_data(self):
        """Path to real Visa test CSV data."""
        return Path("/Users/mackh/Sites/spend-classifier/BankClassify/mack-data-test/visa-test.csv")

    def test_visa_parser(self, parser, visa_test_data):
        """Test parsing the real Visa test CSV file.

        Expects:
        - 1 transaction
        - amount=-3.50
        - description="BCF - OAK BAY, QUEEN OF"
        - raw_category contains "Transportation"
        """
        transactions = parser.parse(visa_test_data)

        # Should parse exactly 1 transaction
        assert len(transactions) == 1

        txn = transactions[0]
        assert isinstance(txn, Transaction)

        # Check amount is negated (charge is expense)
        assert txn.amount == -3.50

        # Check description
        assert txn.description == "BCF - OAK BAY, QUEEN OF"

        # Check raw_category contains "Transportation"
        assert "Transportation" in txn.raw_category

        # Verify other fields are set
        assert txn.date == date(2026, 2, 12)
        assert txn.source_file == "visa-test.csv"
        assert txn.bank_format == "visa_td"


class TestAmexParserWithRealData:
    """Test Amex parser using real test data."""

    @pytest.fixture
    def parser(self):
        """Create an AmexParser instance."""
        return AmexParser()

    @pytest.fixture
    def amex_test_data(self):
        """Path to real Amex test CSV data."""
        return Path("/Users/mackh/Sites/spend-classifier/BankClassify/mack-data-test/amex-test.csv")

    def test_amex_parser(self, parser, amex_test_data):
        """Test parsing the real Amex test CSV file.

        Expects:
        - 1 transaction
        - amount=-262.90
        - description="WESTJET AIRLINES..."
        - raw_category="Airline"
        """
        transactions = parser.parse(amex_test_data)

        # Should parse exactly 1 transaction
        assert len(transactions) == 1

        txn = transactions[0]
        assert isinstance(txn, Transaction)

        # Check amount is negated (charge is expense)
        assert txn.amount == -262.90

        # Check description starts with WESTJET AIRLINES
        assert txn.description.startswith("WESTJET AIRLINES")

        # Check raw_category
        assert txn.raw_category == "Airline"

        # Verify other fields are set
        assert txn.date == date(2025, 8, 13)
        assert txn.source_file == "amex-test.csv"
        assert txn.bank_format == "amex"


class TestDetectorWithRealData:
    """Test the format detector with real test data."""

    @pytest.fixture
    def visa_test_data(self):
        """Path to real Visa test CSV data."""
        return Path("/Users/mackh/Sites/spend-classifier/BankClassify/mack-data-test/visa-test.csv")

    @pytest.fixture
    def amex_test_data(self):
        """Path to real Amex test CSV data."""
        return Path("/Users/mackh/Sites/spend-classifier/BankClassify/mack-data-test/amex-test.csv")

    def test_detector_visa(self, visa_test_data):
        """Test detection and parsing of Visa CSV.

        Expects:
        - detect_and_parse(visa-test.csv) returns ("visa_td", [...])
        """
        fmt, transactions = detect_and_parse(visa_test_data)

        assert fmt == "visa_td"
        assert isinstance(transactions, list)
        assert len(transactions) == 1
        assert isinstance(transactions[0], Transaction)

    def test_detector_amex(self, amex_test_data):
        """Test detection and parsing of Amex CSV.

        Expects:
        - detect_and_parse(amex-test.csv) returns ("amex", [...])
        """
        fmt, transactions = detect_and_parse(amex_test_data)

        assert fmt == "amex"
        assert isinstance(transactions, list)
        assert len(transactions) == 1
        assert isinstance(transactions[0], Transaction)


class TestDeduplicationBehavior:
    """Test that duplicate imports are properly skipped."""

    def test_dedup_skips_reimport(self, db_conn):
        """Test that importing the same transactions twice skips duplicates.

        Expects:
        - First insert returns (1, 0) for a single transaction
        - Second insert of same transactions returns (0, 1)
        """
        # Create a simple transaction for testing
        txn = Transaction(
            id="abc123def456",
            date=date(2026, 2, 12),
            description="Test Transaction",
            amount=-100.00,
            raw_category="Test",
            user_category=None,
            source_file="test.csv",
            bank_format="test_format"
        )

        # First insert should succeed
        inserted1, skipped1 = insert_transactions(db_conn, [txn], "test.csv")
        assert inserted1 == 1
        assert skipped1 == 0

        # Second insert of same transaction should skip it
        inserted2, skipped2 = insert_transactions(db_conn, [txn], "test.csv")
        assert inserted2 == 0
        assert skipped2 == 1


class TestAmountNegationForCharges:
    """Test that all charges are negated to represent expenses."""

    @pytest.fixture
    def visa_parser(self):
        """Create a VisaTDParser instance."""
        return VisaTDParser()

    @pytest.fixture
    def amex_parser(self):
        """Create an AmexParser instance."""
        return AmexParser()

    def test_amount_is_negative_for_charges_visa(self, visa_parser, tmp_path):
        """Test that Visa TD parser negates all charges (makes them negative)."""
        csv_file = tmp_path / "visa_charges.csv"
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
                "Transportation",
                "COFFEE SHOP",
                "VICTORIA",
                "BC",
                "CAN",
                "00000",
                "$50.00",
                "0",
                "TEST USER",
            ],
            [
                "2026-02-10",
                "2026-02-11",
                '"12345678901234567890"',
                "TRANS",
                "APPROVED",
                "************1234",
                "Restaurants",
                "RESTAURANT ABC",
                "VANCOUVER",
                "BC",
                "CAN",
                "V6B1A1",
                "$25.75",
                "0",
                "TEST USER",
            ],
            [
                "2026-02-08",
                "2026-02-09",
                '"99999999999999999999"',
                "TRANS",
                "APPROVED",
                "************9999",
                "Gas",
                "GAS STATION",
                "BURNABY",
                "BC",
                "CAN",
                "V5H1A1",
                "$60.00",
                "0",
                "TEST USER",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = visa_parser.parse(csv_file)

        # All amounts should be negative
        assert len(transactions) == 3
        for txn in transactions:
            assert txn.amount < 0
            assert txn.amount in [-50.00, -25.75, -60.00]

    def test_amount_is_negative_for_charges_amex(self, amex_parser, tmp_path):
        """Test that Amex parser negates all charges (makes them negative)."""
        csv_file = tmp_path / "amex_charges.csv"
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
            [
                "Restaurants",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Restaurants",
                "10/08/2025",
                "August",
                "RESTAURANT ABC",
                "75.50",
                " ",
                "",
            ],
            [
                "Groceries",
                "TEST USER",
                "XXX-XXXXX-00000",
                "Groceries",
                "05/08/2025",
                "August",
                "GROCERY STORE",
                "120.30",
                " ",
                "",
            ],
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        transactions = amex_parser.parse(csv_file)

        # All amounts should be negative
        assert len(transactions) == 3
        for txn in transactions:
            assert txn.amount < 0
            assert txn.amount in [-500.00, -75.50, -120.30]


class TestParseUtilsAmount:
    """Test parse_amount utility function."""

    def test_parse_amount_dollar_sign(self):
        """Test parse_amount with dollar sign."""
        assert parse_amount("$3.50") == 3.50

    def test_parse_amount_comma(self):
        """Test parse_amount with comma separator."""
        assert parse_amount("5,488.97") == 5488.97

    def test_parse_amount_dollar_and_comma(self):
        """Test parse_amount with dollar sign and comma."""
        assert parse_amount("$5,488.97") == 5488.97

    def test_parse_amount_no_decimals(self):
        """Test parse_amount with no decimal places."""
        assert parse_amount("262.90") == 262.90

    def test_parse_amount_various_formats(self):
        """Test parse_amount with various formats from task requirements."""
        assert parse_amount("$3.50") == 3.50
        assert parse_amount("5,488.97") == 5488.97
        assert parse_amount("262.90") == 262.90
        assert parse_amount("100.00") == 100.00
