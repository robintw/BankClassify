from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd
from app.models.transaction import Transaction


class BaseParser(ABC):
    FORMAT_NAME: str = ""
    REQUIRED_COLUMNS: list[str] = []  # column names that identify this format

    @abstractmethod
    def parse(self, filepath: Path) -> list[Transaction]:
        """Parse a CSV file and return a list of Transaction objects."""
        ...

    @classmethod
    def can_parse(cls, headers: list[str]) -> bool:
        """Return True if this parser can handle a CSV with these headers."""
        return all(col in headers for col in cls.REQUIRED_COLUMNS)
