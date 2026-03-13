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


def parse_date(s: str, fmt: str = None) -> date:
    """
    Parse a date string and return a date object.

    Args:
        s: String representation of a date
        fmt: Optional strptime format string. If provided, only this format is tried,
             avoiding silent mis-parsing of ambiguous dates (e.g. DD/MM vs MM/DD).

    Returns:
        date object

    Raises:
        ValueError: If date cannot be parsed
    """
    if not isinstance(s, str):
        s = str(s).strip()
    else:
        s = s.strip()

    if fmt is not None:
        return __parse_with_format(s, fmt)

    # Fallback: try common formats in unambiguous-first order
    formats = [
        "%Y-%m-%d",      # YYYY-MM-DD (ISO — unambiguous)
        "%Y%m%d",        # YYYYMMDD (compact ISO — unambiguous)
        "%d %b %Y",      # DD Mon YYYY (e.g., 15 Mar 2024 — unambiguous)
        "%d/%m/%Y",      # DD/MM/YYYY
        "%m/%d/%Y",      # MM/DD/YYYY
        "%d-%m-%Y",      # DD-MM-YYYY
        "%m-%d-%Y",      # MM-DD-YYYY
    ]

    for f in formats:
        try:
            return __parse_with_format(s, f)
        except ValueError:
            continue

    raise ValueError(f"Unable to parse date: {s}")


def __parse_with_format(s: str, fmt: str) -> date:
    """Helper function to parse date with a specific format."""
    from datetime import datetime
    return datetime.strptime(s, fmt).date()
