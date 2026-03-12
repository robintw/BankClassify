# Spend Classifier - Streamlit Application

A multi-page Streamlit application for managing and categorizing financial transactions.

## Setup

### Prerequisites

- Python 3.10+
- Virtual environment (recommended)

### Installation

1. Install dependencies:
```bash
pip install -r ../requirements.txt
```

2. Initialize the database (if not already done):
```bash
python -m app.db.init_db
```

## Running the Application

From the project root directory, run:

```bash
streamlit run app/app.py
```

The application will start on `http://localhost:8501` by default.

## Application Structure

The application uses Streamlit's modern `st.navigation` API for multi-page routing with the following sections:

### Import
- **Upload CSV**: Import transaction data from CSV files
- **Import History**: View previously imported data and re-import if needed

### Classify
- **Categorize**: Review and categorize imported transactions with bulk operations

### Reports
- **Spending Report**: View spending analytics with configurable timeframes and category breakdowns

## Project Layout

```
app/
├── app.py                 # Main entry point with Streamlit navigation
├── db/                    # Database connection and management
│   ├── connection.py      # Database connection and caching
│   ├── init_db.py         # Database initialization
│   └── repository.py      # Data access layer
├── models/                # Data models and dataclasses
├── parsers/               # CSV parser implementations
├── views/                 # Streamlit page components
│   ├── import_csv.py      # CSV upload and import
│   ├── import_history.py  # Import history viewer
│   ├── categorize.py      # Transaction categorization
│   └── reports.py         # Spending dashboard
├── watcher/               # File watcher for auto-import
└── tests/                 # Test suite
```

## Development

Run tests:
```bash
pytest app/tests/
```

## Database

The application uses SQLite for data persistence. The database is initialized on the first run of the application.
