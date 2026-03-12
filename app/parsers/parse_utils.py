from datetime import date
import re


def parse_amount(s: str) -> float:
    """
    Parse an amount string and return a float.
    Strips $, commas, and handles negative amounts.

    Examples:
        "$1,234.56" -> 1234.56
        "-$50.00" -> -50.0
        "1000" -> 1000.0
    """
    if not isinstance(s, str):
        s = str(s).strip()
    else:
        s = s.strip()

    # Remove $ symbol
    s = s.replace('$', '')

    # Remove commas
    s = s.replace(',', '')

    # Convert to float
    return float(s)


def parse_date(s: str) -> date:
    """
    Parse a date string and return a date object.
    Tries multiple common formats:
    - YYYY-MM-DD (ISO format)
    - DD/MM/YYYY
    - MM/DD/YYYY
    - DD Mon YYYY (e.g., 15 Mar 2024)

    Args:
        s: String representation of a date

    Returns:
        date object

    Raises:
        ValueError: If date cannot be parsed in any known format
    """
    if not isinstance(s, str):
        s = str(s).strip()
    else:
        s = s.strip()

    # List of formats to try in order
    formats = [
        "%Y-%m-%d",      # YYYY-MM-DD
        "%d/%m/%Y",      # DD/MM/YYYY
        "%m/%d/%Y",      # MM/DD/YYYY
        "%d %b %Y",      # DD Mon YYYY (e.g., 15 Mar 2024)
        "%d-%m-%Y",      # DD-MM-YYYY
        "%m-%d-%Y",      # MM-DD-YYYY
    ]

    for fmt in formats:
        try:
            return date.fromisoformat(s) if fmt == "%Y-%m-%d" and "T" not in s else __parse_with_format(s, fmt)
        except ValueError:
            continue

    # If we get here, none of the formats worked
    raise ValueError(f"Unable to parse date: {s}")


def __parse_with_format(s: str, fmt: str) -> date:
    """Helper function to parse date with a specific format."""
    from datetime import datetime
    return datetime.strptime(s, fmt).date()
