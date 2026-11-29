"""Export a TVAC checkpoint (or synthetic model) to ONNX.

Usage:
  uv run python scripts/export_onnx.py --checkpoint runs/v7_s0/ft2.pt \
      --out tvac_v7.onnx
"""

import sys

from tvac import cli


def main() -> None:
    """Delegates to `tvac export-onnx`."""
    cli.main(["export-onnx", *sys.argv[1:]])


if __name__ == "__main__":
    main()
