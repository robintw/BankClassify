"""
CSV file upload and import page for Spend Classifier.
Allows users to upload CSV files and import transaction data.
"""

import streamlit as st
import tempfile
import pathlib
import pandas as pd
from app.parsers.detector import detect_and_parse
from app.db.connection import get_cached_connection
from app.db.repository import insert_transactions, log_import_run, get_transactions_from_import


def main():
    """CSV import page."""
    st.title("Import CSV")
    st.write("Upload a bank statement CSV. Format is detected automatically.")

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        accept_multiple_files=True,
    )

    if uploaded:
        conn = get_cached_connection()

        for f in uploaded:
            tmp_path = None
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                tmp.write(f.read())
                tmp_path = pathlib.Path(tmp.name)

            try:
                # Detect format and parse transactions
                fmt, transactions = detect_and_parse(tmp_path)

                # Insert into database and get counts
                inserted, skipped = insert_transactions(conn, transactions, f.name)

                # Log the import run
                log_import_run(conn, f.name, fmt, inserted, skipped)

                # Show success message
                st.success(
                    f"**{f.name}** ({fmt}): {inserted} new transactions, "
                    f"{skipped} duplicates skipped."
                )

                # Show preview of imported transactions if any were inserted
                if inserted > 0:
                    st.subheader("Preview of Imported Transactions")
                    imported_txns = get_transactions_from_import(conn, f.name, limit=10)

                    if imported_txns:
                        # Create a DataFrame for display
                        df_display = pd.DataFrame(imported_txns)

                        # Format date column if it exists
                        if "date" in df_display.columns:
                            df_display["date"] = pd.to_datetime(df_display["date"])

                        # Select columns to display in logical order
                        display_cols = [
                            "date",
                            "description",
                            "amount",
                            "raw_category",
                            "bank_format",
                        ]
                        display_cols = [c for c in display_cols if c in df_display.columns]

                        st.dataframe(df_display[display_cols], use_container_width=True)

                        if len(imported_txns) >= 10:
                            st.caption(f"Showing first 10 of {inserted} imported transactions")

            except ValueError as e:
                # Handle parsing errors
                log_import_run(conn, f.name, None, 0, 0, status="error", error=str(e))
                st.error(f"**{f.name}**: {e}")

            except Exception as e:
                # Handle unexpected errors
                log_import_run(conn, f.name, None, 0, 0, status="error", error=str(e))
                st.error(f"**{f.name}**: Unexpected error: {e}")

            finally:
                # Clean up temporary file (guard against NamedTemporaryFile failure)
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
