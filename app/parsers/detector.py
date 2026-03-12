"""
CSV format detector - identifies and parses various bank CSV formats.
Supports format detection by analyzing CSV headers and delegating to appropriate parser.
"""

from pathlib import Path
import pandas as pd
from app.parsers.base import BaseParser
from app.parsers.visa_td import VisaTDParser
from app.models.transaction import Transaction


# Registry of available parsers
PARSERS = [
    VisaTDParser(),
    # Additional parsers (e.g., AmexParser) will be added here
]


def detect_and_parse(filepath: Path) -> tuple[str, list[Transaction]]:
    """
    Detect CSV format and parse transactions.

    Reads the CSV headers and tries to match against known parsers.
    Returns the format name and list of parsed transactions.

    Args:
        filepath: Path to the CSV file

    Returns:
        Tuple of (format_name, list of Transaction objects)

    Raises:
        ValueError: If no parser can handle the CSV format
        FileNotFoundError: If the file doesn't exist
    """
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Read CSV to get headers
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}")

    if df.empty:
        raise ValueError("CSV file is empty")

    headers = df.columns.tolist()

    # Try each parser in order
    for parser in PARSERS:
        if parser.can_parse(headers):
            transactions = parser.parse(filepath)
            return parser.FORMAT_NAME, transactions

    # No parser found
    raise ValueError(
        f"Unable to detect CSV format. Headers: {', '.join(headers)}"
    )
