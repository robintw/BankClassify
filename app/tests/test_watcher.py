"""Tests for file watcher CSV import handler."""

import pytest
import shutil
from pathlib import Path
from unittest.mock import Mock
from app.watcher.file_watcher import CSVImportHandler
from app.db.repository import get_recent_imports, get_transactions_from_import


class TestCSVImportHandler:
    """Test cases for CSVImportHandler."""

    @pytest.fixture
    def watch_dir(self, tmp_path):
        """Create a temporary watch directory for testing."""
        watch = tmp_path / "watch"
        watch.mkdir()
        return watch

    @pytest.fixture
    def handler(self, watch_dir, db_conn):
        """Create a CSVImportHandler instance with a temp watch directory."""
        # We'll create the handler but need to mock the db connection
        return CSVImportHandler(watch_dir)

    def test_csv_handler_imports_visa(self, watch_dir, db_conn):
        """Test that Visa CSV is correctly imported from watch directory."""
        # Copy visa-test.csv to the watch directory
        visa_test_path = Path(
            "/Users/mackh/Sites/spend-classifier/BankClassify/mack-data-test/visa-test.csv"
        )
        assert visa_test_path.exists(), f"Test file not found: {visa_test_path}"

        watch_csv = watch_dir / "visa-test.csv"
        shutil.copy(visa_test_path, watch_csv)
        assert watch_csv.exists()

        # Get the db path from the connection's database attribute
        db_path = db_conn.execute("PRAGMA database_list").fetchone()[2]

        # Create handler and manually trigger on_created
        handler = CSVImportHandler(watch_dir, db_path=db_path)

        # Create a mock event for the created file
        mock_event = Mock()
        mock_event.is_directory = False
        mock_event.src_path = str(watch_csv)

        # Process the file
        handler.on_created(mock_event)

        # Verify file was moved to processed/
        assert not watch_csv.exists(), "CSV should be moved from watch directory"
        processed_csv = watch_dir / "processed" / "visa-test.csv"
        assert processed_csv.exists(), "CSV should be moved to processed/"

        # Verify transaction was inserted
        recent_imports = get_recent_imports(db_conn, limit=1)
        assert len(recent_imports) > 0, "Import should be logged"

        import_run = recent_imports[0]
        assert import_run["filename"] == "visa-test.csv"
        assert import_run["bank_format"] == "visa_td"
        assert import_run["rows_imported"] > 0, "At least one transaction should be imported"
        assert import_run["status"] == "ok"

        # Verify transaction details
        transactions = get_transactions_from_import(db_conn, "visa-test.csv")
        assert len(transactions) > 0, "Transaction should be retrieved from database"
        assert transactions[0]["source_file"] == "visa-test.csv"

    def test_csv_handler_imports_amex(self, watch_dir, db_conn):
        """Test that Amex CSV is correctly imported from watch directory."""
        # Copy amex-test.csv to the watch directory
        amex_test_path = Path(
            "/Users/mackh/Sites/spend-classifier/BankClassify/mack-data-test/amex-test.csv"
        )
        assert amex_test_path.exists(), f"Test file not found: {amex_test_path}"

        watch_csv = watch_dir / "amex-test.csv"
        shutil.copy(amex_test_path, watch_csv)
        assert watch_csv.exists()

        # Get the db path from the connection's database attribute
        db_path = db_conn.execute("PRAGMA database_list").fetchone()[2]

        # Create handler and manually trigger on_created
        handler = CSVImportHandler(watch_dir, db_path=db_path)

        # Create a mock event for the created file
        mock_event = Mock()
        mock_event.is_directory = False
        mock_event.src_path = str(watch_csv)

        # Process the file
        handler.on_created(mock_event)

        # Verify file was moved to processed/
        assert not watch_csv.exists(), "CSV should be moved from watch directory"
        processed_csv = watch_dir / "processed" / "amex-test.csv"
        assert processed_csv.exists(), "CSV should be moved to processed/"

        # Verify transaction was inserted
        recent_imports = get_recent_imports(db_conn, limit=1)
        assert len(recent_imports) > 0, "Import should be logged"

        import_run = recent_imports[0]
        assert import_run["filename"] == "amex-test.csv"
        assert import_run["bank_format"] == "amex"
        assert import_run["rows_imported"] > 0, "At least one transaction should be imported"
        assert import_run["status"] == "ok"

        # Verify transaction details
        transactions = get_transactions_from_import(db_conn, "amex-test.csv")
        assert len(transactions) > 0, "Transaction should be retrieved from database"
        assert transactions[0]["source_file"] == "amex-test.csv"

    def test_bad_file_goes_to_errors(self, watch_dir, db_conn):
        """Test that malformed CSV files are moved to errors/ with .log file."""
        # Create a malformed CSV file
        bad_csv = watch_dir / "bad-file.csv"
        bad_csv.write_text("Invalid,Header,Format\ndata1,data2,data3\n")
        assert bad_csv.exists()

        # Get the db path from the connection's database attribute
        db_path = db_conn.execute("PRAGMA database_list").fetchone()[2]

        # Create handler and trigger on_created
        handler = CSVImportHandler(watch_dir, db_path=db_path)

        # Create a mock event for the created file
        mock_event = Mock()
        mock_event.is_directory = False
        mock_event.src_path = str(bad_csv)

        # Process the file
        handler.on_created(mock_event)

        # Verify file was moved to errors/
        assert not bad_csv.exists(), "Bad CSV should be moved from watch directory"
        error_csv = watch_dir / "errors" / "bad-file.csv"
        assert error_csv.exists(), "Bad CSV should be moved to errors/"

        # Verify .log file was created
        log_file = watch_dir / "errors" / "bad-file.log"
        assert log_file.exists(), ".log file should be created in errors/"
        log_content = log_file.read_text()
        assert len(log_content) > 0, "Log file should contain error message"

        # Verify error was logged in import_runs
        recent_imports = get_recent_imports(db_conn, limit=1)
        assert len(recent_imports) > 0, "Error import should be logged"

        import_run = recent_imports[0]
        assert import_run["filename"] == "bad-file.csv"
        assert import_run["status"] == "error"
        assert import_run["error_message"] is not None

    def test_dedup_on_double_watch(self, watch_dir, db_conn):
        """Test that importing the same file content twice results in deduplication."""
        # Copy visa-test.csv to the watch directory for first import
        visa_test_path = Path(
            "/Users/mackh/Sites/spend-classifier/BankClassify/mack-data-test/visa-test.csv"
        )
        assert visa_test_path.exists()

        # Get the db path from the connection's database attribute
        db_path = db_conn.execute("PRAGMA database_list").fetchone()[2]

        handler = CSVImportHandler(watch_dir, db_path=db_path)

        # First import
        watch_csv_1 = watch_dir / "visa-test.csv"
        shutil.copy(visa_test_path, watch_csv_1)
        assert watch_csv_1.exists()

        mock_event_1 = Mock()
        mock_event_1.is_directory = False
        mock_event_1.src_path = str(watch_csv_1)

        handler.on_created(mock_event_1)

        # Get the first import run details
        first_imports = get_recent_imports(db_conn, limit=1)
        first_import = first_imports[0]
        first_inserted = first_import["rows_imported"]
        assert first_inserted > 0, "First import should insert transactions"

        # Second import - copy the same file with a different name
        # to simulate importing the same data again
        watch_csv_2 = watch_dir / "visa-test-2.csv"
        shutil.copy(visa_test_path, watch_csv_2)
        assert watch_csv_2.exists()

        # Note: We do NOT clear the processed directory here because in production
        # the processed files remain in processed/ and wouldn't trigger another on_created event.
        # Instead, we directly call on_created with the new file to simulate a new watch event.

        mock_event_2 = Mock()
        mock_event_2.is_directory = False
        mock_event_2.src_path = str(watch_csv_2)

        handler.on_created(mock_event_2)

        # Get all import run details - should have at least 2
        all_imports = get_recent_imports(db_conn, limit=10)

        # Should have at least 2 imports
        visa_imports = [imp for imp in all_imports if imp['filename'].startswith('visa-test')]
        assert len(visa_imports) >= 2, (
            f"Expected at least 2 visa imports, got {len(visa_imports)}"
        )

        # Find the second import - look for visa-test-2.csv specifically
        second_import = None
        for imp in all_imports:
            if imp["filename"] == "visa-test-2.csv":
                second_import = imp
                break

        assert second_import is not None, (
            f"Could not find visa-test-2.csv import in {[imp['filename'] for imp in all_imports]}"
        )

        second_inserted = second_import["rows_imported"]
        second_skipped = second_import["rows_skipped"]

        # Verify deduplication: second import should show 0 inserted
        assert second_inserted == 0, (
            f"Second import should skip all rows (0 inserted), "
            f"but got {second_inserted} inserted"
        )
        assert second_skipped > 0, (
            f"Second import should show skipped rows, but got {second_skipped}"
        )

    def test_handler_creates_subdirectories(self, watch_dir):
        """Test that handler creates processed/ and errors/ subdirectories."""
        handler = CSVImportHandler(watch_dir)

        # Verify subdirectories were created
        assert (watch_dir / "processed").exists(), "processed/ should be created"
        assert (watch_dir / "errors").exists(), "errors/ should be created"
        assert (watch_dir / "processed").is_dir(), "processed/ should be a directory"
        assert (watch_dir / "errors").is_dir(), "errors/ should be a directory"

    def test_non_csv_files_ignored(self, watch_dir, db_conn):
        """Test that non-CSV files are ignored by the handler."""
        # Create a non-CSV file
        non_csv = watch_dir / "readme.txt"
        non_csv.write_text("This is not a CSV file")

        # Get the db path from the connection's database attribute
        db_path = db_conn.execute("PRAGMA database_list").fetchone()[2]

        handler = CSVImportHandler(watch_dir, db_path=db_path)

        # Create a mock event for the non-CSV file
        mock_event = Mock()
        mock_event.is_directory = False
        mock_event.src_path = str(non_csv)

        # Process the file - should be ignored
        handler.on_created(mock_event)

        # Verify file was not moved
        assert non_csv.exists(), "Non-CSV file should not be processed"
        assert not (watch_dir / "processed" / "readme.txt").exists()
        assert not (watch_dir / "errors" / "readme.txt").exists()

        # Verify no import was logged
        recent_imports = get_recent_imports(db_conn, limit=1)
        assert all(imp["filename"] != "readme.txt" for imp in recent_imports)

    def test_directories_ignored(self, watch_dir, db_conn):
        """Test that directory events are ignored by the handler."""
        # Create a subdirectory
        subdir = watch_dir / "subdir"
        subdir.mkdir()

        handler = CSVImportHandler(watch_dir)

        # Create a mock event for a directory
        mock_event = Mock()
        mock_event.is_directory = True
        mock_event.src_path = str(subdir)

        # Process the directory event - should be ignored
        handler.on_created(mock_event)

        # Verify directory was not moved
        assert subdir.exists(), "Directory should not be processed"
        assert not (watch_dir / "processed" / "subdir").exists()
        assert not (watch_dir / "errors" / "subdir").exists()
