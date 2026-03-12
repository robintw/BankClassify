"""Tests for parse_utils parsing utilities."""

import pytest
from datetime import date

from app.parsers.parse_utils import parse_amount, parse_date


class TestParseAmount:
    """Test cases for parse_amount function."""

    def test_simple_integer(self):
        """Test parsing a simple integer string."""
        assert parse_amount("100") == 100.0

    def test_decimal_number(self):
        """Test parsing decimal numbers."""
        assert parse_amount("123.45") == 123.45

    def test_dollar_sign(self):
        """Test parsing with dollar sign."""
        assert parse_amount("$50.00") == 50.0

    def test_negative_amount(self):
        """Test parsing negative amounts."""
        assert parse_amount("-$100.00") == -100.0
        assert parse_amount("-50.25") == -50.25

    def test_comma_separator(self):
        """Test parsing with comma thousands separator."""
        assert parse_amount("$1,234.56") == 1234.56
        assert parse_amount("1,000.00") == 1000.0

    def test_dollar_and_comma(self):
        """Test parsing with both dollar sign and comma separators."""
        assert parse_amount("$1,234.56") == 1234.56
        assert parse_amount("$10,000.00") == 10000.0

    def test_whitespace_handling(self):
        """Test that whitespace is handled correctly."""
        assert parse_amount("  $100.00  ") == 100.0
        assert parse_amount("\t50.50\n") == 50.50

    def test_non_string_input(self):
        """Test parsing non-string numeric inputs."""
        assert parse_amount(100) == 100.0
        assert parse_amount(50.5) == 50.5

    def test_large_amount(self):
        """Test parsing large amounts."""
        assert parse_amount("$999,999.99") == 999999.99

    def test_zero(self):
        """Test parsing zero."""
        assert parse_amount("0") == 0.0
        assert parse_amount("$0.00") == 0.0


class TestParseDate:
    """Test cases for parse_date function."""

    def test_iso_format_yyyy_mm_dd(self):
        """Test parsing ISO format YYYY-MM-DD."""
        result = parse_date("2024-01-15")
        assert result == date(2024, 1, 15)

    def test_dd_mm_yyyy_format(self):
        """Test parsing DD/MM/YYYY format."""
        result = parse_date("15/01/2024")
        assert result == date(2024, 1, 15)

    def test_mm_dd_yyyy_format(self):
        """Test parsing MM/DD/YYYY format."""
        result = parse_date("01/15/2024")
        assert result == date(2024, 1, 15)

    def test_dd_mon_yyyy_format(self):
        """Test parsing DD Mon YYYY format (e.g., 15 Jan 2024)."""
        result = parse_date("15 Jan 2024")
        assert result == date(2024, 1, 15)

    def test_dd_mon_yyyy_with_3_letter_month(self):
        """Test parsing DD Mon YYYY with various 3-letter month abbreviations."""
        assert parse_date("15 Feb 2024") == date(2024, 2, 15)
        assert parse_date("15 Mar 2024") == date(2024, 3, 15)
        assert parse_date("15 Dec 2024") == date(2024, 12, 15)

    def test_dd_mm_yyyy_with_dash(self):
        """Test parsing DD-MM-YYYY format."""
        result = parse_date("15-01-2024")
        assert result == date(2024, 1, 15)

    def test_mm_dd_yyyy_with_dash(self):
        """Test parsing MM-DD-YYYY format."""
        result = parse_date("01-15-2024")
        assert result == date(2024, 1, 15)

    def test_whitespace_handling(self):
        """Test that whitespace is handled correctly."""
        assert parse_date("  2024-01-15  ") == date(2024, 1, 15)
        assert parse_date("\t15 Jan 2024\n") == date(2024, 1, 15)

    def test_non_string_input(self):
        """Test parsing non-string numeric inputs."""
        # Integer is converted to string "20240115" which fromisoformat can parse
        result = parse_date(20240115)
        assert result == date(2024, 1, 15)

    def test_invalid_date_string(self):
        """Test that invalid date strings raise ValueError."""
        with pytest.raises(ValueError):
            parse_date("not-a-date")

    def test_invalid_date_value(self):
        """Test that invalid date values raise ValueError."""
        with pytest.raises(ValueError):
            parse_date("2024-13-01")  # Month 13 doesn't exist

    def test_leap_year_date(self):
        """Test parsing leap year dates."""
        result = parse_date("2024-02-29")
        assert result == date(2024, 2, 29)

    def test_various_valid_dates(self):
        """Test parsing various valid dates."""
        assert parse_date("2023-12-25") == date(2023, 12, 25)
        assert parse_date("25/12/2023") == date(2023, 12, 25)
        assert parse_date("12/25/2023") == date(2023, 12, 25)
        assert parse_date("25 Dec 2023") == date(2023, 12, 25)
