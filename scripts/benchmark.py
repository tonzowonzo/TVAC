"""Benchmark TVAC inference latency, throughput, and peak memory.

Usage:
  uv run python scripts/benchmark.py --checkpoint runs/v7_s0/ft2.pt
  uv run python scripts/benchmark.py --pool foveated --batch-sizes 1 8 16
"""

import sys

from tvac import cli


def main() -> None:
    """Delegates to `tvac benchmark`."""
    cli.main(["benchmark", *sys.argv[1:]])


if __name__ == "__main__":
    main()
