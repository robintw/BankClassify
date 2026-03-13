# Proof Summary: T30 — LIKE Metacharacter Injection Fix

**Task**: FIX-REVIEW #30
**Issue**: LIKE metacharacter injection in `save_bulk_category` and `get_merchant_match_count`
**File**: `app/db/repository.py`
**Status**: PASS

## What Was Fixed

Added `_escape_like_pattern()` helper that escapes SQLite LIKE metacharacters (`%`, `_`, `\`)
before building the LIKE operand. Both `save_bulk_category` and `get_merchant_match_count`
now call this helper and include `ESCAPE '\\'` in their SQL LIKE expressions.

Previously, a pattern like `100%` would match every row (% is a wildcard). After the fix,
`100%` is escaped to `100\%` and treated as a literal percent sign.

## Proof Artifacts

| Artifact | Type | Status |
|---|---|---|
| T30-01-test.txt | test — pytest for _escape_like_pattern, TestSaveBulkCategory, TestGetMerchantMatchCount | PASS |
| T30-02-cli.txt | cli — direct invocation of _escape_like_pattern helper | PASS |
| T30-03-file.txt | file — grep verification of ESCAPE clause presence | PASS |

## Files Changed

- `app/db/repository.py` — Added `_escape_like_pattern()` helper; updated `save_bulk_category` and `get_merchant_match_count` to escape patterns and use ESCAPE clause
- `app/tests/test_repository.py` — Added `TestEscapeLikePattern` class (5 tests) and metacharacter injection tests to `TestSaveBulkCategory` (2 new tests) and `TestGetMerchantMatchCount` (2 new tests)

## Security Note

No credentials or sensitive data in proof artifacts.
