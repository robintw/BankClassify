from dataclasses import dataclass, field
from datetime import date
from typing import Optional


@dataclass
class Transaction:
    id: str                        # SHA-256 hash
    date: date
    description: str
    amount: float                  # negative=expense
    raw_category: Optional[str] = None
    user_category: Optional[str] = None
    source_file: Optional[str] = None
    bank_format: Optional[str] = None
