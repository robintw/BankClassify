-- Spend Classifier Database Schema
-- Defines tables for transactions, categories, categorization rules, and import tracking

CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,          -- SHA-256 hash
    date TEXT NOT NULL,           -- ISO format YYYY-MM-DD
    description TEXT NOT NULL,
    amount REAL NOT NULL,         -- negative=expense, positive=income
    raw_category TEXT,            -- from card network
    user_category TEXT,           -- set by user
    source_file TEXT,
    bank_format TEXT,
    imported_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS categories (
    name TEXT PRIMARY KEY,
    parent_name TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS categorization_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern TEXT NOT NULL,        -- merchant name substring match
    category TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(pattern, category)
);

CREATE TABLE IF NOT EXISTS import_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    bank_format TEXT,
    rows_imported INTEGER DEFAULT 0,
    rows_skipped INTEGER DEFAULT 0,
    status TEXT DEFAULT 'ok',     -- 'ok' | 'error'
    error_message TEXT,
    imported_at TEXT DEFAULT (datetime('now'))
);
