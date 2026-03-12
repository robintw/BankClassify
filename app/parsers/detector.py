"""
CSV format detector - identifies and parses various bank CSV formats.
Supports format detection by analyzing CSV headers and delegating to appropriate parser.
"""

from pathlib import Path
import pandas as pd
from app.parsers.visa_td import VisaTDParser
from app.parsers.amex import AmexParser
from app.models.transaction import Transaction


# Registry of available parser classes (not instances)
PARSERS = [
    VisaTDParser,
    AmexParser,
]


def detect_and_parse(filepath: Path) -> tuple[str, list[Transaction]]:
    """
    Detect CSV format and parse transactions.

    Reads only the CSV headers (nrows=0) and tries to match against known parsers.
    Returns the format name and list of parsed transactions.

    Args:
        filepath: Path to the CSV file

    Returns:
        Tuple of (format_name, list of Transaction objects)

    Raises:
        ValueError: If no parser can handle the CSV format, or if the file is empty
        FileNotFoundError: If the file doesn't exist
    """
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Read only headers for efficient format detection
    try:
        headers = pd.read_csv(filepath, nrows=0).columns.tolist()
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}")

    # Try each parser class in order
    for ParserClass in PARSERS:
        if ParserClass.can_parse(headers):
            parser = ParserClass()
            transactions = parser.parse(filepath)
            if len(transactions) == 0:
                raise ValueError("CSV file is empty")
            return parser.FORMAT_NAME, transactions

    # No parser found
    raise ValueError(
        f"Unable to detect CSV format. Headers: {', '.join(headers)}"
    )
