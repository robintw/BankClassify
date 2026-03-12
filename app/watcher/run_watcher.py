#!/usr/bin/env python3
"""
CLI to run the file watcher for automatic CSV importing.

Monitors a directory for new CSV files and imports them automatically.
Set SPEND_INBOX_DIR environment variable to specify the watch directory.
Default: ~/spend-inbox
"""

import os
import time
import logging
import signal
import sys
from pathlib import Path
from watcher.file_watcher import start_watcher

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

# Determine watch directory from environment or default
INBOX = Path(os.environ.get("SPEND_INBOX_DIR", Path.home() / "spend-inbox"))
INBOX.mkdir(exist_ok=True)

print(f"Watching {INBOX} for new CSV files. Press Ctrl+C to stop.")
observer = start_watcher(INBOX)


def shutdown(sig, frame):
    """Handle shutdown signal gracefully."""
    print("\nShutting down file watcher...")
    observer.stop()
    observer.join()
    sys.exit(0)


signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

# Keep the watcher running
while True:
    time.sleep(1)
