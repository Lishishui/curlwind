#!/usr/bin/env python3
"""Full-radius PHercParis4 (Scroll 1, r=[150, 3250]) curlwind extraction, merge & GT benchmark.

Closes the r>1550 0-ray gap observed in v0.6.1's r<=1550 store by extracting across the
entire physical scroll radius (outer_shell max r ~ 3233 in z=[15308, 15564)) directly
from local lasagna SSD chunks + streamed S3 CT chunks via constant-memory extract_streaming.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from curlwind.export_villa import (
    VerifiedCrossingStore,
    merge_winding_inference_stores,
    verify_winding_inference_store,
)
from curlwind.io_s3 import S3ZarrVolume, Umbilicus, load_umbilicus
from curlwind.streaming import extract_streaming

# Reuse exact Scroll 1 GT loading and fair ray-matching scorer from run_phercparis4_benchmark.py
from run_phercparis4_benchmark import (
    _interp_level_on_ray,
    load_store_arrays_roi,
    score_store_on_gt_pairs,
)

CT_KEY = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
LASAGNA_MANIFEST_NAME = "PHercParis4-20260411134726-las-sd2-5b17ff6c.lasagna.json"

Z0, Z1, DZ = 15308, 15564, 4
R0, R1, DR = 150.0, 3250.0, 1.0
NTHETA = 360
THRESHOLD = 0.75
TILE_Z_SAMPLES = 12
OVERLAP_Z_SAMPLES = 3
BOX_PAD = 2
MAX_RAYS_PER_SHARD = 50_000


def _load_gt_pairs_split(
    rw_path: Path, umb: Umbilicus, z0: float, z1: float, r_lo: float, r_hi: float
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rw = json.loads(rw_path.read_text(encoding="utf-8"))
    cols = rw.get("collections", rw)
    all_pairs: List[Dict[str, Any]] = []
    r1550_pairs: List[Dict[str, Any]] = []
    r_gt_1550_pairs: List[Dict[str, Any]] = []
    for cid, c in cols.items():
        pts = []
        for _pid, p in c.get("points", {}).items():
            if "p" not in p or p.get("wind_a") is None:
                continue
            x, y, z = float(p["p"][0]), float(p["p"][1]), float(p["p"][2])
            if not (z0 <= z < z1):
                continue
            cx, cy = umb.center_xy(z)
            r = math.hypot(x - cx, y - cy)
            if r < r_lo or r > r_hi:
                continue
            pts.append((float(p["wind_a"]), [z, y, x], r))
        pts.sort(key=lambda t: t[0])
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dw = pts[j][0] - pts[i][0]
                if dw <= 0:
                    continue
                rec = {
                    "cid": str(cid),
                    "a": pts[i][1],
                    "b": pts[j][1],
                    "r_a": pts[i][2],
                    "r_b": pts[j][2],
                    "dw_gt": float(dw),
                }
                all_pairs.append(rec)
                if pts[i][2] <= 1550.0 and pts[j][2] <= 1550.0:
                    r1550_pairs.append(rec)
                else:
                    r_gt_1550_pairs.append(rec)
    return r1550_pairs, r_gt_1550_pairs, all_pairs


def _pair_coverage_mask(
    store: Dict[str, Any], pairs: Sequence[Dict[str, Any]], *, tol_perp: float = 12.0, tol_z: float = 12.0, margin_t: float = 8.0
) -> np.ndarray:
    """Boolean mask of which GT pairs are covered by at least one ray in `store`."""
    origins = store["origin"].astype(np.float64)
    steps = store["step"].astype(np.float64)
    ts_all = store["crossing_t"]
    offsets = store["offset"]
    step_n2 = np.maximum((steps * steps).sum(axis=1), 1e-12)
    step_norm = np.sqrt(step_n2)
    t_first = ts_all[offsets[:-1]].astype(np.float64)
    t_last = ts_all[offsets[1:] - 1].astype(np.float64)
    z_mid = origins[:, 0] + 0.5 * (t_first + t_last) * steps[:, 0]
    cov = np.zeros(len(pairs), dtype=bool)
    for idx, p in enumerate(pairs):
        pa = np.asarray(p["a"], dtype=np.float64)
        pb = np.asarray(p["b"], dtype=np.float64)
        cand = np.flatnonzero((z_mid >= min(pa[0], pb[0]) - tol_z - 32.0) & (z_mid <= max(pa[0], pb[0]) + tol_z + 32.0))
        if cand.size == 0:
            continue
        o, s, n2, sn, tf, tl = origins[cand], steps[cand], step_n2[cand], step_norm[cand], t_first[cand], t_last[cand]
        da = pa[None, :] - o
        ta = (da * s).sum(axis=1) / n2
        proj_a = o + ta[:, None] * s
        db = pb[None, :] - o
        tb = (db * s).sum(axis=1) / n2
        proj_b = o + tb[:, None] * s
        ok = (
            (np.linalg.norm(pa[None, :] - proj_a, axis=1) <= tol_perp)
            & (np.linalg.norm(pb[None, :] - proj_b, axis=1) <= tol_perp)
            & (np.abs(pa[0] - proj_a[:, 0]) <= tol_z)
            & (np.abs(pb[0] - proj_b[:, 0]) <= tol_z)
            & (ta >= tf - margin_t / sn) & (ta <= tl + margin_t / sn)
            & (tb >= tf - margin_t / sn) & (tb <= tl + margin_t / sn)
        )
        if np.any(ok):
            cov[idx] = True
    return cov


def _subsample_store_dict(store: Dict[str, Any], target_n: int, seed: int) -> Dict[str, Any]:
    n = len(store["origin"])
    if n <= target_n:
        return store
    keep = np.sort(np.random.default_rng(seed).choice(n, size=target_n, replace=False))
    lo = store["offset"]
    lens = lo[keep + 1] - lo[keep]
    tot = int(lens.sum())
    ct = np.empty(tot, dtype=np.float32)
    cl = np.empty(tot, dtype=np.int32)
    pos = 0
    for ri, L in zip(keep.tolist(), lens.tolist()):
        a, b = int(lo[ri]), int(lo[ri + 1])
        ct[pos : pos + L] = store["crossing_t"][a:b]
        cl[pos : pos + L] = store["crossing_level"][a:b]
        pos += L
    offs = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(lens, dtype=np.int64)])
    return {
        "origin": store["origin"][keep],
        "step": store["step"][keep],
        "crossing_t": ct,
        "crossing_level": cl,
        "offset": offs,
        "orientation": store["orientation"][keep],
    }


def _shared_intersection_metrics(
    off_store: Dict[str, Any], cw_store: Dict[str, Any], pairs: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    off_sc = score_store_on_gt_pairs(off_store, pairs)
    cw_sc = score_store_on_gt_pairs(cw_store, pairs)
    m_off = _pair_coverage_mask(off_store, pairs)
    m_cw = _pair_coverage_mask(cw_store, pairs)
    shared = np.flatnonzero(m_off & m_cw)
    shared_pairs = [pairs[int(i)] for i in shared]
    return {
        "n_gt": len(pairs),
        "n_off_covered": int(m_off.sum()),
        "n_cw_covered": int(m_cw.sum()),
        "n_shared": int(shared.size),
        "n_union": int((m_off | m_cw).sum()),
        "union_coverage": float((m_off | m_cw).mean()) if pairs else 0.0,
        "n_cw_only": int((m_cw & ~m_off).sum()),
        "n_off_only": int((m_off & ~m_cw).sum()),
        "official_all": off_sc["buckets"]["all"],
        "curlwind_all": cw_sc["buckets"]["all"],
        "official_on_shared": score_store_on_gt_pairs(off_store, shared_pairs)["buckets"]["all"] if shared_pairs else None,
        "curlwind_on_shared": score_store_on_gt_pairs(cw_store, shared_pairs)["buckets"]["all"] if shared_pairs else None,
    }


def _radial_coverage_stats(store_dir: Path, umb: Umbilicus) -> Dict[str, Any]:
    st = VerifiedCrossingStore(store_dir, verify=False)
    if len(st.origin) == 0:
        return {"num_rays": 0, "num_crossings": 0, "rays_r_gt_1550": 0, "r_min": 0.0, "r_p95": 0.0, "r_max": 0.0}
    pf = st.origin + st.crossing_t[st.offset[:-1], None] * st.step
    pl = st.origin + st.crossing_t[st.offset[1:] - 1, None] * st.step
    cfx, cfy = umb.center_xy(pf[:, 0])
    clx, cly = umb.center_xy(pl[:, 0])
    rf = np.hypot(pf[:, 2] - cfx, pf[:, 1] - cfy)
    rl = np.hypot(pl[:, 2] - clx, pl[:, 1] - cly)
    r_lo = np.minimum(rf, rl)
    r_hi = np.maximum(rf, rl)
    return {
        "num_rays": int(len(st.origin)),
        "num_crossings": int(len(st.crossing_t)),
        "rays_r_gt_1550": int((r_hi > 1550.0).sum()),
        "pct_rays_r_gt_1550": float(100.0 * (r_hi > 1550.0).mean()),
        "r_min": float(r_lo.min()),
        "r_p95": float(np.percentile(r_hi, 95)),
        "r_max": float(r_hi.max()),
        "pct_eligible_delta3": float(100.0 * (st.length >= 4).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract and evaluate full-radius PHercParis4 curlwind store.")
    ap.add_argument("--data-root", type=Path, default=Path("/content/villa_p2/data"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/villa_p2/s3_cache"))
    ap.add_argument("--lasagna", type=Path, default=None, help="Override path to local .lasagna.json manifest.")
    ap.add_argument("--out-store", type=Path, default=None, help="Default: <data-root>/stores/curlwind_full_r")
    ap.add_argument("--out-merged", type=Path, default=None, help="Default: <data-root>/stores/merged_full_r_50_50")
    ap.add_argument("--out-json", type=Path, default=Path("/content/results_phercparis4_full_radius.json"))
    ap.add_argument("--skip-extract", action="store_true", help="Reuse existing --out-store if already built.")
    ap.add_argument("--tile-z", type=int, default=TILE_Z_SAMPLES, help="Axial z-samples per streaming tile.")
    ap.add_argument("--overlap-z", type=int, default=OVERLAP_Z_SAMPLES, help="Axial overlap z-samples between tiles.")
    ap.add_argument("--max-workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.monotonic()
    data_root = args.data_root.resolve()
    lasagna_manifest = str((args.lasagna or (data_root / "lasagna" / LASAGNA_MANIFEST_NAME)).resolve())
    out_store = (args.out_store or (data_root / "stores" / "curlwind_full_r")).resolve()
    out_merged = (args.out_merged or (data_root / "stores" / "merged_full_r_50_50")).resolve()
    official_dir = (data_root / "stores" / "official_7gpu").resolve()

    umb = load_umbilicus(data_root / "umbilicus.json")
    z_values = np.arange(Z0, Z1, DZ, dtype=np.float64)
    dtheta = 2.0 * math.pi / NTHETA

    extract_stats: Dict[str, Any]
    if args.skip_extract and (out_store / "manifest.json").is_file():
        print(f"Skipping extraction; reusing existing store: {out_store}", flush=True)
        extract_stats = {"skipped": True}
    else:
        print(
            f"Extracting PHercParis4 full radius z=[{Z0}, {Z1}) dz={DZ}, r=[{R0}, {R1}] dr={DR}, "
            f"ntheta={NTHETA}, tile_z={args.tile_z}, overlap_z={args.overlap_z}, box_pad={BOX_PAD} ...",
            flush=True,
        )
        ct_vol = S3ZarrVolume(CT_KEY, cache_dir=args.cache_dir, max_workers=args.max_workers)
        rays, extract_stats = extract_streaming(
            ct_vol,
            umb,
            z_values=z_values,
            theta_start=-math.pi,
            theta_end=math.pi,
            dtheta=dtheta,
            r_start=R0,
            r_end=R1,
            dr=DR,
            lasagna_manifest=lasagna_manifest,
            modality="ct+lasagna",
            lasagna_cos_sign=1.0,
            full_circle=True,
            tile_z_samples=args.tile_z,
            overlap_z_samples=args.overlap_z,
            box_pad=BOX_PAD,
            threshold=THRESHOLD,
            verbose=True,
            min_crossings=2,
            include_same_winding=False,
            export_same_winding_pairs=False,
            coord_scale=1.0,
            max_rays_per_shard=MAX_RAYS_PER_SHARD,
            output_dir=out_store.parent / f".tmp_stream_{out_store.name}",
            source_extra_metadata={
                "scroll": "PHercParis4",
                "level": "L2",
                "z_range": [Z0, Z1],
                "r_range": [R0, R1],
                "modality": "ct+lasagna",
            },
        )
        # extract_streaming writes crossings_store inside output_dir
        stream_out = out_store.parent / f".tmp_stream_{out_store.name}"
        src_store = stream_out / "crossings_store"
        import shutil
        if out_store.exists():
            shutil.rmtree(out_store)
        out_store.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_store), str(out_store))
        shutil.rmtree(stream_out, ignore_errors=True)
        print(f"Extracted {len(rays)} certified rays -> {out_store}", flush=True)

    # Verify exported full-radius store
    ver_cw = verify_winding_inference_store(out_store, z_to_umbilicus_yx=umb.center_yx)
    rad_cw = _radial_coverage_stats(out_store, umb)
    print(f"curlwind_full_r verified: {ver_cw}", flush=True)
    print(f"curlwind_full_r radial stats: {rad_cw}", flush=True)
    if rad_cw["rays_r_gt_1550"] == 0:
        raise RuntimeError("ERROR: full-radius extraction produced 0 rays at r > 1550!")

    # Build balanced 50/50 merged store restricted to ROI z=[Z0, Z1)
    print(f"Building balanced 50/50 merged store -> {out_merged} ...", flush=True)
    ver_merged = merge_winding_inference_stores(
        [official_dir, out_store],
        out_merged,
        balance=True,
        z_range=(float(Z0), float(Z1)),
        seed=0,
        max_rays_per_shard=MAX_RAYS_PER_SHARD,
        z_to_umbilicus_yx=umb.center_yx,
    )
    rad_merged = _radial_coverage_stats(out_merged, umb)
    print(f"merged_full_r_50_50 verified: {ver_merged}", flush=True)
    print(f"merged_full_r_50_50 radial stats: {rad_merged}", flush=True)

    # Store-level GT benchmark (r<=1550, r>1550, ALL)
    rw_path = data_root / "relative_windings.json"
    gt_r1550, gt_rgt, gt_all = _load_gt_pairs_split(rw_path, umb, Z0, Z1, R0, R1)
    print(f"GT pairs: r<=1550={len(gt_r1550)}, r>1550={len(gt_rgt)}, ALL={len(gt_all)}", flush=True)

    off_roi = load_store_arrays_roi(official_dir, Z0, Z1, umb)
    cw_roi = load_store_arrays_roi(out_store, Z0, Z1, umb)

    eval_r1550 = _shared_intersection_metrics(off_roi, cw_roi, gt_r1550)
    eval_rgt = _shared_intersection_metrics(off_roi, cw_roi, gt_rgt)
    eval_all = _shared_intersection_metrics(off_roi, cw_roi, gt_all)

    # Equal-ray-budget coverage (3 seeds)
    n_eq = min(len(off_roi["origin"]), len(cw_roi["origin"]))
    eq_off_cov = []
    eq_cw_cov = []
    for sd in (0, 1, 2):
        eq_off_cov.append(float(_pair_coverage_mask(_subsample_store_dict(off_roi, n_eq, sd), gt_all).mean()))
        eq_cw_cov.append(float(_pair_coverage_mask(_subsample_store_dict(cw_roi, n_eq, sd), gt_all).mean()))

    report = {
        "schema": "curlwind_phercparis4_full_radius_v1",
        "roi": {"z_begin": Z0, "z_end": Z1, "dz": DZ, "r_min": R0, "r_max": R1, "dr": DR, "ntheta": NTHETA},
        "threshold": THRESHOLD,
        "extract_stats": extract_stats,
        "curlwind_full_r": {"verify": ver_cw, "radial": rad_cw},
        "merged_full_r_50_50": {"verify": ver_merged, "radial": rad_merged},
        "official_7gpu_roi": {
            "num_rays": int(len(off_roi["origin"])),
            "r_min_max": off_roi["r_min_max"],
            "r_p95_max": off_roi["r_p95_max"],
            "delta3_frac": off_roi["delta3_frac"],
        },
        "eval_r_le_1550": eval_r1550,
        "eval_r_gt_1550": eval_rgt,
        "eval_all_radii": eval_all,
        "equal_ray_budget_all_radii": {
            "n_rays": int(n_eq),
            "official_cov_mean": float(np.mean(eq_off_cov)),
            "official_cov_std": float(np.std(eq_off_cov)),
            "curlwind_cov_mean": float(np.mean(eq_cw_cov)),
            "curlwind_cov_std": float(np.std(eq_cw_cov)),
            "ratio_cw_over_off": float(np.mean(eq_cw_cov) / max(np.mean(eq_off_cov), 1e-9)),
        },
        "elapsed_seconds": float(time.monotonic() - t0),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full-radius report -> {args.out_json} ({report['elapsed_seconds']:.1f}s)", flush=True)
    print(
        f"  r<=1550 union={eval_r1550['n_union']}/{eval_r1550['n_gt']} | "
        f"r>1550 cw={eval_rgt['n_cw_covered']} off={eval_rgt['n_off_covered']} union={eval_rgt['n_union']}/{eval_rgt['n_gt']} | "
        f"ALL union={eval_all['n_union']}/{eval_all['n_gt']} ({eval_all['union_coverage']*100:.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
