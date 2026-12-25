"""Command-line entry point for curlwind."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .export_villa import verify_winding_inference_store
from .io_s3 import load_umbilicus


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="curlwind",
        description="Topological loop-closure relative-winding constraint generator for Vesuvius Challenge spiral fitting.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify a winding_inference_crossings v1 store.")
    p_ver.add_argument("store_dir", type=Path, help="Path to exported store directory.")
    p_ver.add_argument("--umbilicus", type=str, default=None, help="Optional umbilicus JSON path/S3 key.")
    p_ver.add_argument("--umbilicus-scale", type=float, default=1.0)

    args = parser.parse_args()
    if args.command == "verify":
        z_fn = None
        if args.umbilicus:
            umb = load_umbilicus(args.umbilicus, scale=args.umbilicus_scale)
            z_fn = umb.center_yx
        report = verify_winding_inference_store(args.store_dir, z_to_umbilicus_yx=z_fn)
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
