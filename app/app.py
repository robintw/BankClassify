"""
Spend Classifier - Streamlit multi-page application
Entry point for the Spend Classifier application using Streamlit's modern navigation API.
"""

import streamlit as st
from db.connection import get_cached_connection


def main():
    """Main application entry point with multi-page navigation."""
    st.set_page_config(
        page_title="Spend Classifier",
        layout="wide",
        page_icon="💳"
    )

    # Initialize DB on first run
    conn = get_cached_connection()

    # Define pages for each section
    pages = {
        "Import": [
            st.Page("views/import_csv.py", title="Upload CSV", icon="📂"),
            st.Page("views/import_history.py", title="Import History", icon="📋"),
        ],
        "Classify": [
            st.Page("views/categorize.py", title="Categorize", icon="🏷️"),
        ],
        "Reports": [
            st.Page("views/reports.py", title="Spending Report", icon="📊"),
        ],
    }

    # Run the navigation
    pg = st.navigation(pages)
    pg.run()


if __name__ == "__main__":
    main()
