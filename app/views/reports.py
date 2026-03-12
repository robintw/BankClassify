"""
Spending report and dashboard page for Spend Classifier.
Displays spending analytics with configurable timeframes and category breakdowns.
"""

from datetime import date, timedelta
import calendar

import streamlit as st
import pandas as pd
import plotly.express as px

from db.connection import get_cached_connection
from db.repository import (
    get_spend_by_category,
    get_transactions_for_category,
    get_date_range,
)


def _compute_date_range(preset: str) -> tuple[date, date]:
    """
    Compute start and end dates from a preset label.

    Args:
        preset: One of "This month", "Last month", "Last 3 months",
                "Last 12 months", or "Custom".

    Returns:
        Tuple of (start_date, end_date) as date objects.
        For "Custom" returns (first day of current month, today).
    """
    today = date.today()

    if preset == "This month":
        start = today.replace(day=1)
        end = today
    elif preset == "Last month":
        first_of_this_month = today.replace(day=1)
        last_of_last_month = first_of_this_month - timedelta(days=1)
        start = last_of_last_month.replace(day=1)
        end = last_of_last_month
    elif preset == "Last 3 months":
        # Go back ~3 calendar months
        month = today.month - 3
        year = today.year
        if month <= 0:
            month += 12
            year -= 1
        start = date(year, month, 1)
        end = today
    elif preset == "Last 12 months":
        month = today.month
        year = today.year - 1
        start = date(year, month, 1)
        end = today
    else:
        # Custom — caller will override with st.date_input values
        start = today.replace(day=1)
        end = today

    return start, end


def _get_all_transactions(
    conn,
    start_date: str,
    end_date: str,
    account_filter: str,
) -> pd.DataFrame:
    """
    Retrieve all expense transactions in the date range, optionally filtered by account.

    Args:
        conn: SQLite database connection
        start_date: ISO date string (YYYY-MM-DD)
        end_date: ISO date string (YYYY-MM-DD)
        account_filter: "All", "visa_td", or "amex"

    Returns:
        DataFrame of all matching transactions
    """
    import sqlite3

    query = """
        SELECT id, date, description, amount, raw_category, user_category,
               source_file, bank_format, imported_at
        FROM transactions
        WHERE amount < 0
          AND date >= ?
          AND date <= ?
    """
    params: list = [start_date, end_date]

    if account_filter != "All":
        query += " AND bank_format = ?"
        params.append(account_filter)

    query += " ORDER BY date DESC"

    return pd.read_sql_query(query, conn, params=params)


def main():
    """Reports page — spend dashboard with date picker and Plotly chart."""
    st.title("Spending Report")

    conn = get_cached_connection()

    # -------------------------------------------------------------------------
    # Sidebar: account filter
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("Filters")
        account_filter = st.selectbox(
            "Account",
            options=["All", "visa_td", "amex"],
            index=0,
            key="account_filter",
        )

    # -------------------------------------------------------------------------
    # Date range controls
    # -------------------------------------------------------------------------
    preset = st.selectbox(
        "Period",
        options=["This month", "Last month", "Last 3 months", "Last 12 months", "Custom"],
        index=0,
        key="period_preset",
    )

    default_start, default_end = _compute_date_range(preset)

    if preset == "Custom":
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            start_date = st.date_input("From", value=default_start, key="custom_start")
        with col_d2:
            end_date = st.date_input("To", value=default_end, key="custom_end")
    else:
        start_date = default_start
        end_date = default_end

    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    # -------------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------------
    df_summary = get_spend_by_category(conn, start_str, end_str)

    # Apply account filter to summary (re-query with filter if needed)
    if account_filter != "All":
        import sqlite3

        query_filtered = """
            SELECT
                user_category as category,
                SUM(amount) as total_amount,
                COUNT(*) as transaction_count
            FROM transactions
            WHERE user_category IS NOT NULL
              AND amount < 0
              AND date >= ?
              AND date <= ?
              AND bank_format = ?
            GROUP BY user_category
            ORDER BY total_amount ASC
        """
        df_summary = pd.read_sql_query(
            query_filtered, conn, params=(start_str, end_str, account_filter)
        )
        if not df_summary.empty:
            total = df_summary["total_amount"].sum()
            df_summary["pct_of_total"] = (
                df_summary["total_amount"] / total * 100
            ).round(2)
        else:
            df_summary["pct_of_total"] = []

    df_all_txns = _get_all_transactions(conn, start_str, end_str, account_filter)

    # -------------------------------------------------------------------------
    # Summary cards
    # -------------------------------------------------------------------------
    total_spend = abs(df_all_txns["amount"].sum()) if not df_all_txns.empty else 0.0
    num_transactions = len(df_all_txns)
    num_categories = (
        df_all_txns["user_category"].nunique() if not df_all_txns.empty else 0
    )
    largest_expense = (
        abs(df_all_txns["amount"].min()) if not df_all_txns.empty else 0.0
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Spend", f"${total_spend:,.2f}")
    col2.metric("Transactions", num_transactions)
    col3.metric("Categories Used", num_categories)
    col4.metric("Largest Expense", f"${largest_expense:,.2f}")

    st.divider()

    # -------------------------------------------------------------------------
    # Spend by category chart
    # -------------------------------------------------------------------------
    if df_summary.empty:
        st.info(
            "No categorized expense transactions found for the selected period. "
            "Import some CSV files and categorize transactions to see your spending breakdown."
        )
        # Still offer export of raw transactions if any exist
        if not df_all_txns.empty:
            st.download_button(
                "Export CSV",
                df_all_txns.to_csv(index=False),
                "spend_export.csv",
                "text/csv",
                key="export_btn_empty",
            )
        return

    # Make amounts positive for display
    df_chart = df_summary.copy()
    df_chart["display_amount"] = df_chart["total_amount"].abs()

    fig = px.bar(
        df_chart,
        x="category",
        y="display_amount",
        title="Spend by Category",
        text_auto=True,
        labels={"display_amount": "Total Spend ($)", "category": "Category"},
        color="display_amount",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        clickmode="event+select",
        coloraxis_showscale=False,
        xaxis_tickangle=-30,
    )
    fig.update_traces(texttemplate="$%{y:,.2f}", textposition="outside")

    event = st.plotly_chart(
        fig,
        key="cat_chart",
        on_select="rerun",
        use_container_width=True,
    )

    # -------------------------------------------------------------------------
    # Drill-down: show transactions for selected category
    # -------------------------------------------------------------------------
    selected_category: str | None = None
    if event and event.selection and event.selection.get("points"):
        points = event.selection["points"]
        if points:
            selected_category = points[0].get("x")

    if selected_category:
        st.subheader(f"Transactions — {selected_category}")

        df_drilldown = get_transactions_for_category(
            conn, selected_category, start_str, end_str
        )

        if account_filter != "All":
            df_drilldown = df_drilldown[
                df_drilldown["bank_format"] == account_filter
            ]

        if df_drilldown.empty:
            st.info("No transactions found for this category in the selected period.")
        else:
            st.caption(f"{len(df_drilldown)} transactions totalling ${abs(df_drilldown['amount'].sum()):,.2f}")
            st.dataframe(
                df_drilldown[
                    ["date", "description", "amount", "bank_format", "source_file"]
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    # -------------------------------------------------------------------------
    # Full transaction list and export
    # -------------------------------------------------------------------------
    with st.expander("All Transactions", expanded=False):
        if df_all_txns.empty:
            st.info("No expense transactions found for the selected period.")
        else:
            st.dataframe(
                df_all_txns[
                    ["date", "description", "amount", "user_category", "bank_format"]
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.download_button(
        "Export CSV",
        df_all_txns.to_csv(index=False),
        "spend_export.csv",
        "text/csv",
        key="export_btn",
    )


if __name__ == "__main__":
    main()
