"""
File Watcher - Watchdog-based CSV monitor for auto-importing transactions.

Monitors a directory for new CSV files and automatically imports them
into the database using the appropriate parser.
"""

import logging
import shutil
from pathlib import Path

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from app.parsers.detector import detect_and_parse
from app.db.init_db import get_connection, init_db, DB_PATH
from app.db.repository import insert_transactions, log_import_run

logger = logging.getLogger(__name__)


class CSVImportHandler(FileSystemEventHandler):
    """Handles new CSV files dropped into the watched directory."""

    def __init__(self, watch_dir: Path, db_path=None):
        """
        Initialise the handler and create processed/errors subdirectories.

        Args:
            watch_dir: The directory to watch for new CSV files.
            db_path: Optional custom database path for testing. Uses default if None.
        """
        self.watch_dir = watch_dir
        self.processed_dir = watch_dir / "processed"
        self.errors_dir = watch_dir / "errors"
        self.db_path = db_path
        self.processed_dir.mkdir(exist_ok=True)
        self.errors_dir.mkdir(exist_ok=True)

    def on_created(self, event):
        """Triggered when a new file is created in the watched directory."""
        if event.is_directory or not event.src_path.endswith(".csv"):
            return
        path = Path(event.src_path)
        self._process(path)

    def _process(self, path: Path):
        """
        Parse a CSV file, insert transactions, and move to processed or errors dir.

        On success the file is moved to processed/.
        On failure the file is moved to errors/ and a .log file is written.

        Args:
            path: Absolute path to the CSV file to process.
        """
        conn = get_connection(self.db_path) if self.db_path else get_connection()
        try:
            fmt, transactions = detect_and_parse(path)
            inserted, skipped = insert_transactions(conn, transactions, path.name)
            log_import_run(conn, path.name, fmt, inserted, skipped)
            logger.info(f"Imported {path.name}: {inserted} new, {skipped} skipped")
            shutil.move(str(path), str(self.processed_dir / path.name))
        except Exception as e:
            log_import_run(conn, path.name, None, 0, 0, "error", str(e))
            shutil.move(str(path), str(self.errors_dir / path.name))
            (self.errors_dir / (path.stem + ".log")).write_text(str(e))
            logger.error(f"Failed to import {path.name}: {e}")
        finally:
            conn.close()


def start_watcher(watch_dir: Path) -> Observer:
    """
    Initialise the database and start watching *watch_dir* for CSV files.

    Args:
        watch_dir: Directory to monitor for incoming CSV files.

    Returns:
        A running :class:`watchdog.observers.Observer` instance.
        Call ``observer.stop()`` followed by ``observer.join()`` to stop it.
    """
    init_db()
    handler = CSVImportHandler(watch_dir)
    observer = Observer()
    observer.schedule(handler, str(watch_dir), recursive=False)
    observer.start()
    return observer
