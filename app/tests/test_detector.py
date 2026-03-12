"""Tests for CSV format detector."""

import pytest
import tempfile
import pandas as pd
from pathlib import Path
from datetime import date
from app.parsers.detector import detect_and_parse
from app.models.transaction import Transaction


class TestDetectAndParse:
    """Test the format detection and parsing functionality."""

    def test_detect_visa_td_format(self):
        """Test detection of Visa TD format."""
        # Create a temporary CSV with Visa TD format
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Date,Posted Date,Merchant Name,Merchant Category,Amount\n")
            f.write("2024-01-15,2024-01-16,COFFEE SHOP,Restaurants,5.50\n")
            f.write("2024-01-16,2024-01-17,GAS STATION,Fuel,45.00\n")
            f.flush()
            temp_path = Path(f.name)

        try:
            fmt, transactions = detect_and_parse(temp_path)

            assert fmt == "visa_td"
            assert len(transactions) == 2
            assert transactions[0].description == "COFFEE SHOP"
            # Visa TD parser applies negative sign
            assert transactions[0].amount == -5.50
            assert isinstance(transactions[0], Transaction)
        finally:
            temp_path.unlink()

    def test_detect_unsupported_format(self):
        """Test detection fails for unsupported formats."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Unknown,Header,Format\n")
            f.write("data1,data2,data3\n")
            f.flush()
            temp_path = Path(f.name)

        try:
            with pytest.raises(ValueError, match="Unable to detect CSV format"):
                detect_and_parse(temp_path)
        finally:
            temp_path.unlink()

    def test_detect_file_not_found(self):
        """Test detection fails if file doesn't exist."""
        nonexistent = Path("/tmp/nonexistent_file_12345.csv")

        with pytest.raises(FileNotFoundError):
            detect_and_parse(nonexistent)

    def test_detect_empty_csv(self):
        """Test detection fails for empty CSV."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Date,Posted Date,Merchant Name,Merchant Category,Amount\n")
            f.flush()
            temp_path = Path(f.name)

        try:
            with pytest.raises(ValueError, match="CSV file is empty"):
                detect_and_parse(temp_path)
        finally:
            temp_path.unlink()

    def test_detect_invalid_csv(self):
        """Test detection fails for invalid CSV."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            # Write a CSV with unrecognized headers and a data row
            f.write("Unknown,Header,Format\n")
            f.write("data1,data2,data3\n")
            f.flush()
            temp_path = Path(f.name)

        try:
            # This should fail because the format is unrecognized
            with pytest.raises(ValueError, match="Unable to detect CSV format"):
                detect_and_parse(temp_path)
        finally:
            temp_path.unlink()

    def test_visa_td_with_extra_columns(self):
        """Test Visa TD detection works with extra columns."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("Date,Posted Date,Merchant Name,Merchant Category,Amount,ExtraCol\n")
            f.write("2024-01-15,2024-01-16,COFFEE SHOP,Restaurants,-5.50,extra\n")
            f.flush()
            temp_path = Path(f.name)

        try:
            fmt, transactions = detect_and_parse(temp_path)

            assert fmt == "visa_td"
            assert len(transactions) == 1
        finally:
            temp_path.unlink()
