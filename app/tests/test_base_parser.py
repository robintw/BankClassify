"""Tests for BaseParser ABC."""

import pytest
from pathlib import Path
from datetime import date

from app.parsers.base import BaseParser
from app.models.transaction import Transaction


class ConcreteParser(BaseParser):
    """Concrete implementation of BaseParser for testing."""

    FORMAT_NAME = "TEST_FORMAT"
    REQUIRED_COLUMNS = ["Date", "Amount", "Description"]

    def parse(self, filepath: Path) -> list[Transaction]:
        """Simple test implementation."""
        return [
            Transaction(
                id="test_hash",
                date=date(2024, 1, 15),
                description="Test Transaction",
                amount=100.0,
            )
        ]


class TestBaseParser:
    """Test cases for BaseParser ABC."""

    def test_format_name_attribute(self):
        """Test that FORMAT_NAME can be set."""
        assert ConcreteParser.FORMAT_NAME == "TEST_FORMAT"

    def test_required_columns_attribute(self):
        """Test that REQUIRED_COLUMNS can be set."""
        assert ConcreteParser.REQUIRED_COLUMNS == ["Date", "Amount", "Description"]

    def test_can_parse_all_columns_present(self):
        """Test can_parse returns True when all required columns present."""
        headers = ["Date", "Amount", "Description", "Extra"]
        assert ConcreteParser.can_parse(headers) is True

    def test_can_parse_exact_columns(self):
        """Test can_parse returns True with exact required columns."""
        headers = ["Date", "Amount", "Description"]
        assert ConcreteParser.can_parse(headers) is True

    def test_can_parse_missing_column(self):
        """Test can_parse returns False when a required column is missing."""
        headers = ["Date", "Description"]  # Missing "Amount"
        assert ConcreteParser.can_parse(headers) is False

    def test_can_parse_empty_headers(self):
        """Test can_parse returns False with empty headers."""
        headers = []
        assert ConcreteParser.can_parse(headers) is False

    def test_can_parse_case_sensitive(self):
        """Test that can_parse is case-sensitive."""
        headers = ["date", "amount", "description"]  # lowercase
        assert ConcreteParser.can_parse(headers) is False

    def test_parse_returns_list_of_transactions(self):
        """Test that parse method returns list of Transaction objects."""
        parser = ConcreteParser()
        result = parser.parse(Path("dummy.csv"))

        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(t, Transaction) for t in result)

    def test_abstract_parser_cannot_instantiate(self):
        """Test that BaseParser cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseParser()

    def test_concrete_parser_can_instantiate(self):
        """Test that concrete implementations can be instantiated."""
        parser = ConcreteParser()
        assert isinstance(parser, BaseParser)
        assert parser.FORMAT_NAME == "TEST_FORMAT"
