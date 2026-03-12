from dataclasses import dataclass
from typing import Optional


@dataclass
class CategorizationRule:
    pattern: str    # substring to match against description
    category: str
    id: Optional[int] = None
