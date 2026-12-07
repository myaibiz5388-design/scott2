"""Interactive local brain prototype with periodic memory consolidation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sqlite3
import threading

from brain_memory import BrainMemory, DigitalBrain


class IdleConsolidator:
    """Revisit existing associations in bounded batches on a separate connection."""

    def __init__(self, path: str | Path, interval: float = 60.0, batch_size: int = 20):
        if str(path) == ":memory:":
            raise ValueError("Background consolidation requires a persistent database file")
        if interval <= 0 or batch_size < 1:
            raise ValueError("interval and batch_size must be positive")
        self.path = path
        self.interval = interval
        self.batch_size = batch_size
        self.error: sqlite3.Error | None = None
        self.cycles_completed = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="memory-consolidation", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        try:
            with BrainMemory(self.path) as memory:
                cursor = 0
                while not self._stop.wait(self.interval):
                    cursor = memory.consolidate(after_id=cursor, limit=self.batch_size)
                    self.cycles_completed += 1
        except sqlite3.Error as error:
            self.error = error
            logging.exception("Memory consolidation stopped because of a database error")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="brain_memories.sqlite3", help="SQLite memory file")
    parser.add_argument(
        "--consolidation-interval",
        type=float,
        default=60.0,
        help="seconds between idle memory-reorganization batches (default: 60)",
    )
    args = parser.parse_args()

    with DigitalBrain(args.database) as brain:
        worker = IdleConsolidator(args.database, interval=args.consolidation_interval)
        worker.start()
        try:
            print(f"Memory file: {Path(args.database).resolve()}")
            print("Messages are saved unencrypted. Type :quit to stop.")
            while True:
                try:
                    text = input("\nYou: ").strip()
                except EOFError:
                    break
                if text == ":quit":
                    break
                if not text:
                    print("Enter a message, or :quit to stop.")
                    continue
                print(brain.process_message(text).text)
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            worker.stop()


if __name__ == "__main__":
    main()
