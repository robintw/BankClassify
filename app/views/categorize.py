"""
Transaction categorization page for Spend Classifier.
Allows users to review and categorize imported transactions with bulk operations.
"""

import streamlit as st
import pandas as pd
from db.connection import get_cached_connection
from db.repository import (
    get_uncategorized,
    get_all_categories,
    save_category,
    save_bulk_category,
    get_merchant_match_count,
)


def main():
    """Categorization page with editable data table and bulk rule creation."""
    st.title("Categorize Transactions")

    conn = get_cached_connection()
    categories = get_all_categories(conn)
    df = get_uncategorized(conn)

    st.caption(f"{len(df)} transactions awaiting categorization")

    if df.empty:
        st.success("All transactions have been categorized.")
        return

    # Display the editable table
    edited = st.data_editor(
        df[["date", "description", "amount", "raw_category", "user_category"]],
        column_config={
            "user_category": st.column_config.SelectboxColumn(
                "Your Category",
                options=categories,
                required=False,
                width="medium",
            ),
            "raw_category": st.column_config.TextColumn(
                "Card's Suggestion",
                disabled=True,
            ),
            "amount": st.column_config.NumberColumn(
                "Amount",
                format="$%.2f",
            ),
            "date": st.column_config.TextColumn(
                "Date",
                disabled=True,
            ),
            "description": st.column_config.TextColumn(
                "Description",
                disabled=True,
                width="large",
            ),
        },
        hide_index=True,
        use_container_width=True,
        key="txn_editor",
    )

    if st.button("Save Changes", type="primary"):
        changed = edited[edited["user_category"] != df["user_category"]]
        # Filter out rows where user_category is None or empty
        changed = changed[
            changed["user_category"].notna() & (changed["user_category"] != "")
        ]
        if changed.empty:
            st.info("No changes to save.")
        else:
            for idx, row in changed.iterrows():
                transaction_id = df.loc[idx, "id"]
                save_category(conn, transaction_id, row["user_category"])
            st.success(f"Saved {len(changed)} changes.")
            st.rerun()

    # Bulk rule creation section
    st.divider()
    with st.expander("Create Rule — apply a category to all matching transactions"):
        st.write(
            "Enter a merchant name or keyword to match against transaction descriptions. "
            "All matching uncategorized transactions will be assigned the chosen category, "
            "and a rule will be saved for future imports."
        )

        col1, col2 = st.columns([2, 1])

        with col1:
            merchant_input = st.text_input(
                "Merchant / keyword",
                placeholder="e.g. NETFLIX, UBER EATS, AMAZON",
                key="bulk_merchant",
            )

        with col2:
            bulk_category = st.selectbox(
                "Category",
                options=[""] + categories,
                key="bulk_category",
            )

        # Show live match count as user types
        if merchant_input.strip():
            match_count = get_merchant_match_count(conn, merchant_input.strip())
            if match_count == 0:
                st.caption("No uncategorized transactions match this keyword.")
            elif match_count == 1:
                st.caption(f"1 uncategorized transaction matches this keyword.")
            else:
                st.caption(
                    f"{match_count} uncategorized transactions match this keyword."
                )

        apply_disabled = not (merchant_input.strip() and bulk_category)
        if st.button("Apply to all matching", disabled=apply_disabled, key="apply_rule"):
            pattern = merchant_input.strip()
            updated_count, _rule_id = save_bulk_category(conn, pattern, bulk_category)
            st.success(
                f"Applied '{bulk_category}' to {updated_count} transactions. Rule saved."
            )
            st.rerun()


if __name__ == "__main__":
    main()
