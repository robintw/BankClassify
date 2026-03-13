# T32 Proof Summary

**Task**: FIX-REVIEW #32 — Amex parser whitespace-only cell guard simplification
**File Modified**: `app/parsers/amex.py`
**Timestamp**: 2026-03-13T00:00:00Z
**Status**: PASS

## Issue Fixed

ISSUE-7 from code review: Amex parser used dead `!= ' '` guard combination on amount cells.
After `.strip()`, the `!= ' '` check is always redundant — a single-space string becomes empty
string after strip, making it falsy. Tab characters and multi-space strings also become empty
after strip. The guard was therefore dead code but created confusion.

## Fix Applied

Simplified amount detection logic in `app/parsers/amex.py` lines 54-57:

Before:
```python
if charges and charges != " ":
    amount = -parse_amount(charges)
elif credits and credits != " ":
    amount = parse_amount(credits)
```

After:
```python
if charges:
    amount = -parse_amount(charges)
elif credits:
    amount = parse_amount(credits)
```

## Proof Artifacts

| Artifact | Type | Status |
|----------|------|--------|
| T32-01-test.txt | test | PASS |
| T32-02-cli.txt | cli | PASS |

## Test Results

- 21/21 amex parser tests pass after fix
- 162/162 full test suite passes (no regressions)
- `test_parse_skips_empty_amount_rows` explicitly covers whitespace-only cells

## Security Scan

No credentials, tokens, passwords, API keys, or private keys in proof artifacts.
