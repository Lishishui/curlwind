"""Fetch pinned unmodified pure-PyTorch ScrollPrize/villa/spiral-fitting modules.

Downloads the exact upstream commit used by curlwind's official RK4
SpiralAndTransform validation into ``_scratch/villa_official/`` (gitignored)
and writes ``VILLA_COMMIT.txt`` with byte counts and SHA-256 checksums.

Usage:
    python scripts/fetch_villa_official.py
    python scripts/fetch_villa_official.py --dest _scratch/villa_official
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import requests

VILLA_REPO = "ScrollPrize/villa"
VILLA_COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"
VILLA_SUBDIR = "spiral-fitting"

FILES = (
    "transforms.py",
    "flow_fields.py",
    "flow_triton.py",
    "flow_grad_smoothing.py",
    "gap_parameterization.py",
    "gap_triton.py",
    "geom_utils.py",
    "devices.py",
    "sample_spiral.py",
    "winding_supervision.py",
    "losses.py",
    "loss_maps.py",
    "surface_orientation.py",
    "prefetch.py",
    "dt_targets.py",
    "spiral_helpers.py",
    "fiber_trace_geometry.py",
    "tifxyz.py",
    "fit_session.py",
    "spiral_sampling.py",
    "config.py",
    "lasagna_source.py",
    "lazy_moment_adamw.py",
)


def _build_session() -> requests.Session:
    sess = requests.Session()
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if proxy:
        sess.proxies = {"http": proxy, "https": proxy}
    sess.headers.update({"User-Agent": "curlwind-repro/0.5.1"})
    return sess


def fetch_villa_official(dest_dir: Path, *, commit: str = VILLA_COMMIT, force: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    sess = _build_session()
    lines = [
        f"villa_commit={commit}",
        f"repo={VILLA_REPO}",
        f"path={VILLA_SUBDIR}/",
    ]
    for name in FILES:
        url = f"https://raw.githubusercontent.com/{VILLA_REPO}/{commit}/{VILLA_SUBDIR}/{name}"
        out = dest_dir / name
        if out.is_file() and not force:
            data = out.read_bytes()
            status = "cached"
        else:
            last_err: Exception | None = None
            data = b""
            for attempt in range(4):
                try:
                    resp = sess.get(url, timeout=30)
                    resp.raise_for_status()
                    data = resp.content
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.8 * (attempt + 1))
            else:
                assert last_err is not None
                raise last_err
            out.write_bytes(data)
            status = "fetched"
        digest = hashlib.sha256(data).hexdigest()
        lines.append(f"{name} {len(data)} bytes sha256={digest} {url}")
        print(f"  [{status}] {name:26s} {len(data):>8,d} B  {digest[:12]}")
    manifest = dest_dir / "VILLA_COMMIT.txt"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {manifest}")
    return manifest


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=repo_root / "_scratch" / "villa_official",
        help="Destination directory (default: _scratch/villa_official).",
    )
    parser.add_argument("--commit", type=str, default=VILLA_COMMIT)
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()
    fetch_villa_official(args.dest, commit=args.commit, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
