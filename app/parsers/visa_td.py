"""Visa TD parser for Canadian Visa/MC format."""
import math
from pathlib import Path
import pandas as pd
from app.models.transaction import Transaction
from app.parsers.base import BaseParser
from app.parsers.parse_utils import parse_amount, parse_date
from app.parsers.hash_util import transaction_hash


class VisaTDParser(BaseParser):
    """Parser for Visa TD CSV files (Transaction history._*.csv format)."""

    FORMAT_NAME = "visa_td"
    REQUIRED_COLUMNS = [
        "Merchant Name",
        "Merchant Category",
        "Amount",
        "Date",
        "Posted Date",
    ]

    def parse(self, filepath: Path) -> list[Transaction]:
        """
        Parse a Visa TD CSV file and return a list of Transaction objects.

        Args:
            filepath: Path to the CSV file

        Returns:
            List of Transaction objects

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If required columns are missing
        """
        df = pd.read_csv(filepath)

        # Verify required columns exist
        if not self.can_parse(df.columns.tolist()):
            raise ValueError(
                f"CSV missing required columns. Expected: {self.REQUIRED_COLUMNS}"
            )

        transactions = []
        for _, row in df.iterrows():
            txn_date = parse_date(row["Date"], fmt="%Y-%m-%d")
            description = str(row["Merchant Name"]).strip()
            amount = -parse_amount(row["Amount"])  # charges are expenses (negative)
            txn_id = transaction_hash(txn_date, description, amount)

            mc_raw = row.get("Merchant Category", "")
            raw_category = "" if (isinstance(mc_raw, float) and math.isnan(mc_raw)) else str(mc_raw).strip()

            transactions.append(
                Transaction(
                    id=txn_id,
                    date=txn_date,
                    description=description,
                    amount=amount,
                    raw_category=raw_category,
                    source_file=str(filepath.name),
                    bank_format=self.FORMAT_NAME,
                )
            )

        return transactions
