# T15 Proof Summary: Format Detector and Repository Insert Layer

## Task
T02.5 — Write format detector (app/parsers/detector.py) and db/repository.py insert layer.

## Implementation

### detector.py changes
- Added `AmexParser` to the `PARSERS` registry (was missing from prior implementation)
- Changed `PARSERS` from a list of instances to a list of classes (matches spec)
- Changed header reading from `pd.read_csv(filepath)` to `pd.read_csv(filepath, nrows=0)` for efficiency
- Updated empty file check to trigger after parser match (when 0 transactions parsed)
- Updated unrecognized-format error message to match existing test expectations

### repository.py changes (already committed by T05.2 worker)
- Added `apply_rules_to_transaction()` function
- Changed `insert_transactions` from SELECT+INSERT to `INSERT OR IGNORE` with rowcount check
- `apply_rules_to_transaction` gracefully handles missing `categorization_rules` table

## Proof Artifacts

### T15-01-test.txt
- Type: test
- Command: `pytest app/tests/test_detector.py app/tests/test_repository.py app/tests/test_import_workflow.py -v`
- Status: PASS (20/20 tests passing)

### T15-02-cli.txt
- Type: cli
- Command: Python verification script
- Status: PASS
- Verifies:
  - PARSERS registry contains both VisaTDParser and AmexParser as classes
  - AmexParser correctly detects and parses Amex CSV format
  - VisaTDParser correctly detects and parses Visa TD format
  - `nrows=0` reads headers in <1ms

## Pre-existing Failure
`test_hash.py::TestTransactionHash::test_special_characters_removed` — pre-existing failure unrelated to this task.
