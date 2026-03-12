from dataclasses import dataclass
from typing import Optional


@dataclass
class Category:
    name: str
    parent_name: Optional[str] = None
