# Task T25.3: Write Watcher Tests - Proof Artifacts

## Summary

Successfully implemented comprehensive watcher tests for the CSV import handler, covering all required test cases and additional edge cases.

## Test Coverage

### Core Requirements (from task description)

1. **test_csv_handler_imports_visa** - PASS
   - Creates a temp watch dir, copies visa-test.csv into it
   - Triggers on_created manually (without relying on filesystem events)
   - Asserts transaction was inserted and file moved to processed/

2. **test_csv_handler_imports_amex** - PASS
   - Same as visa test but for amex-test.csv
   - Validates Amex format detection and parsing

3. **test_bad_file_goes_to_errors** - PASS
   - Writes a non-CSV/malformed CSV file
   - Triggers on_created handler
   - Asserts file moved to errors/ and .log file exists with error message

4. **test_dedup_on_double_watch** - PASS
   - Copies visa-test.csv twice (same data, different filenames)
   - Triggers on_created for both imports
   - Asserts second import shows 0 inserted in import_runs log (all rows skipped due to deduplication)

### Additional Test Cases

5. **test_handler_creates_subdirectories** - PASS
   - Verifies that CSVImportHandler initializer creates processed/ and errors/ directories

6. **test_non_csv_files_ignored** - PASS
   - Tests that non-CSV files are properly ignored by the handler

7. **test_directories_ignored** - PASS
   - Tests that directory events are properly ignored (is_directory=True)

## Implementation Details

### Test File
- Location: `app/tests/test_watcher.py`
- Uses pytest with fixtures from `conftest.py`
- Uses `tmp_path` fixture for temporary watch directories
- Uses `db_conn` fixture for fresh database per test
- Uses `unittest.mock.Mock` to simulate filesystem events

### Code Modifications

Modified `app/watcher/file_watcher.py` to support testing:
- Added optional `db_path` parameter to `CSVImportHandler.__init__`
- Allows tests to use a test database instead of the default one
- Maintains backward compatibility (db_path=None uses default behavior)
- Fixed import statements to use absolute imports (app.parsers, app.db)

### Test Database Strategy

Each test:
1. Gets a fresh test database via the `db_conn` pytest fixture
2. Extracts the db_path from the connection using `PRAGMA database_list`
3. Passes db_path to CSVImportHandler
4. Handler uses the test database for all operations

This ensures isolation between tests and avoids modifying the production database.

## Proof Artifacts

- T25-01-test.txt: Full pytest output showing all 7 tests passing

## Status

All required test cases implemented and passing. Code is ready for integration and can unblock task T05 (Folder watcher - auto-import CSVs).
