import hashlib
import re
from decimal import Decimal, InvalidOperation
from datetime import date


def transaction_hash(txn_date: date, description: str, amount: float) -> str:
    """
    Generate a deterministic hash for a transaction based on date, description, and amount.

    This hash is used for deduplication of transactions across imports.

    Args:
        txn_date: The transaction date
        description: The transaction description
        amount: The transaction amount

    Returns:
        A SHA256 hex digest of the canonical transaction representation
    """
    date_str = txn_date.isoformat()
    desc = description.lower().strip()
    desc = re.sub(r"[^\w\s]", " ", desc)
    desc = re.sub(r"\s+", " ", desc).strip()
    try:
        amount_str = str(Decimal(str(amount)).quantize(Decimal("0.01")))
    except InvalidOperation:
        amount_str = str(round(amount, 2))
    canonical = f"{date_str}|{desc}|{amount_str}"
    return hashlib.sha256(canonical.encode()).hexdigest()
