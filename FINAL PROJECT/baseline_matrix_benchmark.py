#!/usr/bin/env python3
"""Benchmark CPU NumPy matrix multiplication and write results to CSV.

Dependency:
    Python 3.9+ and NumPy. Install NumPy with:
        python -m pip install numpy

Usage (from the folder containing this file):
    python baseline_matrix_benchmark.py --sizes 512,1024,1536 --repeats 5 --out lab4.csv

Small verification run:
    python baseline_matrix_benchmark.py --sizes 32,64 --repeats 2 --out smoke.csv

Each size gets one untimed warm-up followed by the requested timed runs. The
CSV reports elapsed time and estimated throughput (2*n^3 floating-point
operations per square matrix product). Inputs are float64 arrays generated
once per size; array creation is not included in the timed interval. NumPy's
CPU backend may use multiple BLAS threads, depending on how NumPy was built
and the thread-related environment variables set on your system.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median


def parse_sizes(value: str) -> list[int]:
    """Parse a comma-separated list of positive matrix dimensions."""
    try:
        sizes = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "sizes must be comma-separated positive integers, e.g. 512,1024,1536"
        ) from exc

    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("every matrix size must be a positive integer")
    if len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("matrix sizes must not contain duplicates")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark CPU NumPy matrix multiplication and save one CSV row per size.",
        epilog=(
            "Requires Python 3.9+ and NumPy (install with: python -m pip install numpy). "
            "Example: python baseline_matrix_benchmark.py "
            "--sizes 512,1024,1536 --repeats 5 --out lab4.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sizes",
        type=parse_sizes,
        default=parse_sizes("512,1024,1536"),
        help="comma-separated positive square matrix dimensions (default: 512,1024,1536)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="number of timed multiplications per size, after one warm-up (default: 5)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("lab4.csv"),
        help="CSV output path (default: lab4.csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="seed for reproducible input matrices (default: 12345)",
    )
    return parser


def thread_environment() -> str:
    names = (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    configured = [f"{name}={os.environ[name]}" for name in names if name in os.environ]
    return ";".join(configured) if configured else "not set (backend default)"


def benchmark_size(np, size: int, repeats: int, seed: int) -> dict[str, object]:
    # Inputs and their allocation are intentionally outside the timed section.
    rng = np.random.default_rng(seed + size)
    left = rng.standard_normal((size, size), dtype=np.float64)
    right = rng.standard_normal((size, size), dtype=np.float64)

    # Warm-up lets the numerical backend initialize before the measured runs.
    result = np.matmul(left, right)
    if result.shape != (size, size):
        raise RuntimeError(f"unexpected result shape for size {size}: {result.shape}")
    del result

    elapsed_seconds: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = np.matmul(left, right)
        elapsed = time.perf_counter() - start
        # Read a value after timing so the computed result is observably used.
        sample = float(result[0, 0])
        if not np.isfinite(sample):
            raise RuntimeError(f"matrix multiplication produced a non-finite value at size {size}")
        del result
        elapsed_seconds.append(elapsed)

    operations = 2 * size**3
    throughputs = [operations / seconds / 1e9 for seconds in elapsed_seconds]
    return {
        "size": size,
        "repeats": repeats,
        "warmups": 1,
        "median_seconds": median(elapsed_seconds),
        "mean_seconds": mean(elapsed_seconds),
        "min_seconds": min(elapsed_seconds),
        "max_seconds": max(elapsed_seconds),
        "median_gflops": median(throughputs),
        "mean_gflops": mean(throughputs),
    }


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    try:
        import numpy as np
    except ImportError:
        parser.error("NumPy is required. Install it with: python -m pip install numpy")

    rows: list[dict[str, object]] = []
    for size in args.sizes:
        print(f"Benchmarking {size}x{size} ({args.repeats} timed runs + 1 warm-up)...", flush=True)
        row = benchmark_size(np, size, args.repeats, args.seed)
        rows.append(row)
        print(
            f"  median {row['median_seconds']:.6f} s, "
            f"median {row['median_gflops']:.2f} GFLOP/s",
            flush=True,
        )

    fieldnames = [
        "size",
        "repeats",
        "warmups",
        "median_seconds",
        "mean_seconds",
        "min_seconds",
        "max_seconds",
        "median_gflops",
        "mean_gflops",
        "generated_at_utc",
        "python_version",
        "numpy_version",
        "platform",
        "blas_thread_environment",
    ]
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    system_info = {
        "generated_at_utc": generated_at,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "blas_thread_environment": thread_environment(),
    }

    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, **system_info})
    except OSError as exc:
        parser.error(f"could not write CSV file {args.out}: {exc}")

    print(f"Saved {len(rows)} result row(s) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
