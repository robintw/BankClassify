"""
Import history viewer for Spend Classifier.
Displays all import runs with status badges and error details.
"""

import streamlit as st
import pandas as pd
from app.db.connection import get_cached_connection
from app.db.repository import get_import_history


def main():
    """Import history page with table view and error details."""
    st.title("Import History")
    st.markdown("View all transaction imports and their status.")

    conn = get_cached_connection()
    history_df = get_import_history(conn)

    if history_df.empty:
        st.info("No imports yet. Go to the Import CSV page to start importing transactions.")
        return

    # Display import history table
    st.subheader("All Imports")

    # Create display dataframe with formatted columns
    display_df = history_df.copy()

    # Format imported_at as readable datetime
    display_df["imported_at"] = pd.to_datetime(display_df["imported_at"]).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    # Reorder columns for display
    display_cols = [
        "filename",
        "bank_format",
        "rows_imported",
        "rows_skipped",
        "status",
        "imported_at",
    ]
    display_cols = [c for c in display_cols if c in display_df.columns]

    st.dataframe(
        display_df[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "rows_imported": st.column_config.NumberColumn(
                "Imported",
                help="Number of new transactions imported",
            ),
            "rows_skipped": st.column_config.NumberColumn(
                "Skipped",
                help="Number of duplicate transactions skipped",
            ),
            "status": st.column_config.TextColumn(
                "Status",
                help="Import status (ok or error)",
            ),
            "imported_at": st.column_config.TextColumn(
                "Time",
                help="When the import occurred",
            ),
        },
    )

    # Show error details if any failed imports
    error_rows = history_df[history_df["status"] == "error"]
    if not error_rows.empty:
        st.subheader("Import Errors")
        for _, row in error_rows.iterrows():
            with st.expander(f"❌ {row['filename']} - {row['imported_at']}"):
                st.error(row["error_message"] or "No error message available")


if __name__ == "__main__":
    main()
