"""Measure local end-to-end message processing with a synthetic memory set."""

import argparse
import math
from pathlib import Path
import statistics
import tempfile
import time

from brain_memory import DigitalBrain
from digital_brain_cli import IdleConsolidator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memories", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args()
    if args.memories < 1 or args.queries < 1:
        parser.error("--memories and --queries must be positive")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "benchmark.sqlite3"
        with DigitalBrain(path) as brain:
            for index in range(args.memories):
                brain.memory.remember_message(
                    f"topic{index} community{index // 10} garden sunlight", source="synthetic"
                )
            worker = IdleConsolidator(path, interval=0.1)
            worker.start()
            try:
                durations = []
                for index in range(args.queries):
                    start = time.perf_counter_ns()
                    brain.process_message(f"topic{index % args.memories}")
                    durations.append((time.perf_counter_ns() - start) / 1_000_000)
            finally:
                worker.stop()
            if worker.error is not None:
                raise RuntimeError("The idle memory worker failed during the benchmark") from worker.error
    durations.sort()
    p95 = durations[math.ceil(0.95 * len(durations)) - 1]
    print(f"Synthetic starting memories: {args.memories}; messages: {args.queries}")
    print("Timing includes recall, associations, and saving each message with the idle worker enabled.")
    print(f"Idle maintenance batches completed during the run: {worker.cycles_completed}")
    print(f"Median: {statistics.median(durations):.3f} ms; p95: {p95:.3f} ms; max: {durations[-1]:.3f} ms")
    print("Results depend on hardware and data and do not establish a general latency guarantee.")


if __name__ == "__main__":
    main()
