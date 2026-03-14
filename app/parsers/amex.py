"""Amex parser for American Express Management Report format."""
import math
from pathlib import Path
import pandas as pd
from app.models.transaction import Transaction
from app.parsers.base import BaseParser
from app.parsers.parse_utils import parse_amount, parse_date
from app.parsers.hash_util import transaction_hash


class AmexParser(BaseParser):
    """Parser for Amex CSV files (ManagementReport*.csv format)."""

    FORMAT_NAME = "amex"
    REQUIRED_COLUMNS = [
        "Transaction",
        "Charges $",
        "Credits $",
        "Category",
        "Date",
        "Card Member",
    ]

    def parse(self, filepath: Path) -> list[Transaction]:
        """
        Parse an Amex CSV file and return a list of Transaction objects.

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
            txn_date = parse_date(row["Date"], fmt="%d/%m/%Y")
            description = str(row["Transaction"]).strip()

            # Guard against pandas float NaN leaking through str() as 'nan'
            def _cell(val):
                return "" if (isinstance(val, float) and math.isnan(val)) else str(val).strip()

            # Determine amount: Charges are expenses (negative), Credits are income (positive)
            charges = _cell(row.get("Charges $", ""))
            credits = _cell(row.get("Credits $", ""))

            if charges:
                amount = -parse_amount(charges)  # expenses are negative
            elif credits:
                amount = parse_amount(credits)  # income is positive
            else:
                # Skip rows with no amount
                continue

            txn_id = transaction_hash(txn_date, description, amount)

            # Build raw_category: Category + " / " + Sub-Category if different
            category = _cell(row.get("Category", ""))
            sub_category = _cell(row.get("Sub-Category", ""))

            if sub_category and sub_category != category:
                raw_category = f"{category} / {sub_category}"
            else:
                raw_category = category if category else None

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
