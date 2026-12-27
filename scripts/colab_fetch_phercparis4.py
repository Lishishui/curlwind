#!/usr/bin/env python3
"""Multi-threaded ROI downloader for PHercParis4 (Scroll 1) S3 assets on Colab/Linux.

Downloads ONLY the ROI z-chunks needed for z=[15308, 15564) (L2):
  - spiral dataset: umbilicus.json, relative_windings.json, outer_shell/, winding_inference/ -> stores/official_7gpu/
  - lasagna v2: manifests + .zarray + z-chunk prefixes:
      cos.ome.zarr/3/{119,120,121}/
      grad_mag.ome.zarr/4/{59,60,61}/
      nx.ome.zarr/4/{59,60,61}/
      ny.ome.zarr/4/{59,60,61}/

Idempotent: skips files that already exist locally with non-zero size.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import requests

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SPIRAL_PREFIX = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150"
LASAGNA_PREFIX = "PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2"
LASAGNA_BASENAME = "PHercParis4-20260411134726-las-sd2-5b17ff6c"

LASAGNA_GROUPS: List[Tuple[str, str, Tuple[int, ...]]] = [
    (f"{LASAGNA_BASENAME}_cos.ome.zarr", "3", (119, 120, 121)),
    (f"{LASAGNA_BASENAME}_grad_mag.ome.zarr", "4", (59, 60, 61)),
    (f"{LASAGNA_BASENAME}_nx.ome.zarr", "4", (59, 60, 61)),
    (f"{LASAGNA_BASENAME}_ny.ome.zarr", "4", (59, 60, 61)),
]

_TLS = threading.local()


def _session() -> requests.Session:
    sess = getattr(_TLS, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _TLS.sess = sess
    return sess


def list_s3_prefix(prefix: str, *, retries: int = 4) -> List[Tuple[str, int]]:
    """List all (key, size) objects under an S3 prefix via ListObjectsV2 XML."""
    out: List[Tuple[str, int]] = []
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        last_err: Exception | None = None
        data: bytes | None = None
        for attempt in range(retries):
            try:
                r = _session().get(f"{S3_BASE}/", params=params, timeout=30)
                r.raise_for_status()
                data = r.content
                break
            except Exception as e:
                last_err = e
                time.sleep(0.5 * (2 ** attempt))
        if data is None:
            raise RuntimeError(f"Failed to list S3 prefix {prefix}: {last_err}")

        root = ET.fromstring(data)
        ns = {"s3": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
        contents = root.findall(".//s3:Contents", ns) if ns else root.findall(".//Contents")
        for el in contents:
            key = el.findtext("s3:Key", namespaces=ns) if ns else el.findtext("Key")
            sz_txt = el.findtext("s3:Size", namespaces=ns) if ns else el.findtext("Size")
            if key:
                out.append((key, int(sz_txt or 0)))
        trunc = (
            root.findtext(".//s3:IsTruncated", namespaces=ns) if ns else root.findtext(".//IsTruncated")
        )
        if trunc and trunc.lower() == "true":
            token = (
                root.findtext(".//s3:NextContinuationToken", namespaces=ns)
                if ns
                else root.findtext(".//NextContinuationToken")
            )
            if not token:
                break
        else:
            break
    return out


def download_one(s3_key: str, dst: Path, expected_size: int | None = None, *, retries: int = 5) -> Tuple[int, bool]:
    """Download one S3 object idempotently. Returns (bytes_written_or_existing, was_downloaded)."""
    if dst.is_file():
        cur = dst.stat().st_size
        if expected_size is not None and expected_size >= 0 and cur == expected_size:
            return cur, False
        if expected_size is None and cur > 0:
            return cur, False

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    url = f"{S3_BASE}/{s3_key.lstrip('/')}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with _session().get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                n = 0
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
                            n += len(chunk)
            if expected_size is not None and n != expected_size:
                raise IOError(f"size mismatch for {s3_key}: got {n}, expected {expected_size}")
            tmp.replace(dst)
            return n, True
        except Exception as e:
            last_err = e
            if tmp.exists():
                tmp.unlink()
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"Failed downloading {s3_key} -> {dst}: {last_err}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download PHercParis4 ROI data from Vesuvius S3.")
    ap.add_argument("--data-root", type=Path, default=Path("/content/villa_p2/data"))
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.monotonic()
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, Path, int | None]] = [
        (f"{SPIRAL_PREFIX}/umbilicus.json", root / "umbilicus.json", None),
        (f"{SPIRAL_PREFIX}/relative_windings.json", root / "relative_windings.json", None),
        (f"{SPIRAL_PREFIX}/outer_shell/meta.json", root / "outer_shell" / "meta.json", None),
        (f"{SPIRAL_PREFIX}/outer_shell/x.tif", root / "outer_shell" / "x.tif", None),
        (f"{SPIRAL_PREFIX}/outer_shell/y.tif", root / "outer_shell" / "y.tif", None),
        (f"{SPIRAL_PREFIX}/outer_shell/z.tif", root / "outer_shell" / "z.tif", None),
        (f"{LASAGNA_PREFIX}/{LASAGNA_BASENAME}.lasagna.json", root / "lasagna" / f"{LASAGNA_BASENAME}.lasagna.json", None),
        (f"{LASAGNA_PREFIX}/inference.json", root / "lasagna" / "inference.json", None),
    ]

    # 1. Fetch official_7gpu manifest first to enumerate exact shards & arrays
    off_dir = root / "stores" / "official_7gpu"
    wi_manifest_key = f"{SPIRAL_PREFIX}/winding_inference/manifest.json"
    wi_manifest_path = off_dir / "manifest.json"
    download_one(wi_manifest_key, wi_manifest_path)
    wi_man = json.loads(wi_manifest_path.read_text(encoding="utf-8"))
    for sh in wi_man["shards"]:
        sname = sh["name"]
        tasks.append((f"{SPIRAL_PREFIX}/winding_inference/{sname}/manifest.json", off_dir / sname / "manifest.json", None))
        for _akey, ainfo in sh["arrays"].items():
            fname = ainfo["file"]
            tasks.append((f"{SPIRAL_PREFIX}/winding_inference/{sname}/{fname}", off_dir / sname / fname, None))

    # 2. Enumerate ONLY ROI z-chunks for lasagna v2
    print("Listing lasagna ROI z-chunk prefixes on S3...", flush=True)
    for zarr_name, level, z_idxs in LASAGNA_GROUPS:
        zarray_key = f"{LASAGNA_PREFIX}/{zarr_name}/{level}/.zarray"
        tasks.append((zarray_key, root / "lasagna" / zarr_name / level / ".zarray", None))
        for zi in z_idxs:
            pfx = f"{LASAGNA_PREFIX}/{zarr_name}/{level}/{zi}/"
            objs = list_s3_prefix(pfx)
            print(f"  {zarr_name}/{level}/{zi}/ -> {len(objs)} chunks ({sum(s for _, s in objs) / 1e6:.1f} MB)", flush=True)
            for key, sz in objs:
                rel = key[len(LASAGNA_PREFIX) + 1 :]
                tasks.append((key, root / "lasagna" / rel, sz))

    print(f"Downloading {len(tasks)} files with {args.workers} workers into {root} ...", flush=True)
    total_bytes = 0
    downloaded = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(download_one, k, d, sz): (k, d) for k, d, sz in tasks}
        done_n = 0
        for fut in as_completed(futs):
            n, was_dl = fut.result()
            total_bytes += n
            if was_dl:
                downloaded += 1
            else:
                skipped += 1
            done_n += 1
            if done_n % 500 == 0 or done_n == len(tasks):
                print(
                    f"  progress: {done_n}/{len(tasks)} files "
                    f"(dl={downloaded}, cached={skipped}, {total_bytes / 1e6:.1f} MB)",
                    flush=True,
                )

    elapsed = time.monotonic() - t0
    print(f"DONE in {elapsed:.1f}s: {total_bytes / 1e6:.1f} MB total (dl={downloaded}, cached={skipped})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
