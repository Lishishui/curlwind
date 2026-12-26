"""Clean-subprocess 1,024-slice streaming extraction benchmark on cached PHerc0139 (z=4400..5424).

Streams 256 axial samples (dz=4 -> 9.59 mm tall, 23,296 polar rays) with a 100%-blind
official affine umbilicus, exports a multi-shard native winding_inference_crossings v1
store, verifies SHA-256 + ray_orientation, and evaluates exact Δw accuracy across all
6 published wraps (w025..w030) without holding the full 3D CT/m7 stack in memory.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
from pathlib import Path

import numpy as np

from benchmarks.run_real_benchmarks import (
    PHERC0139_TF_KEY,
    PHERC0139_UMB_KEY,
    build_gt_ray_table,
    score_rays_against_gt,
)
from curlwind.io_s3 import S3ZarrVolume, load_tifxyz, load_transformed_umbilicus
from curlwind.polar import PolarSlab
from curlwind.streaming import extract_streaming

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "pherc0139_1024sl_streaming"
STORE_DEST = ROOT / "outputs" / "stores" / "pherc0139_1024sl_streaming"
SCRATCH_JSON = ROOT / "_scratch" / "curlwind_1024_streaming.json"


def get_peak_rss_mb() -> float:
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PMC),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 0.0


def main() -> None:
    ct_vol = S3ZarrVolume("PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0")
    m7_vol = S3ZarrVolume(
        "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
    )
    umb = load_transformed_umbilicus(PHERC0139_UMB_KEY, PHERC0139_TF_KEY)

    z_vals = np.arange(4400, 5424, 4, dtype=np.float64)  # 256 samples across 1,024 slices (9.59 mm)
    th0, th1, dtheta = 1.14, 1.86, 0.008
    r0, r1, dr = 550.0, 770.0, 0.5
    ntheta = max(2, int(round((th1 - th0) / dtheta)) + 1)
    thetas = np.linspace(th0, th1, ntheta)
    rs = np.arange(r0, r1 + 1e-9, dr)

    rays, stats = extract_streaming(
        ct_vol,
        umb,
        z_values=z_vals,
        theta_start=th0,
        theta_end=th1,
        dtheta=dtheta,
        r_start=r0,
        r_end=r1,
        dr=dr,
        m7_source=m7_vol,
        modality="ct+m7",
        tile_z_samples=32,
        overlap_z_samples=4,
        w_theta=3,
        w_z=2,
        threshold=0.75,
        coord_scale=1.0,
        max_rays_per_shard=4000,
        output_dir=OUT_DIR,
        source_extra_metadata={"benchmark": "PHerc0139_1024sl_streaming"},
    )
    peak_rss_mb = get_peak_rss_mb()

    # Copy/mirror store into outputs/stores/pherc0139_1024sl_streaming so GPU fitter finds all 4 stores uniformly
    import shutil

    src_store = OUT_DIR / "crossings_store"
    if STORE_DEST.exists():
        shutil.rmtree(STORE_DEST)
    STORE_DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_store, STORE_DEST)

    # Evaluate GT Δw accuracy across all 6 wraps chunk-by-chunk (zero full-stack RAM!)
    meshes = {
        w: load_tifxyz(f"PHerc0139/segments/{s}/mesh/{s.split('-')[0]}-on-20250728140407-9.362um.tifxyz")
        for w, s in [
            (25, "20250108000000-w025_2025010863"),
            (26, "20250108000001-w026_2025010854"),
            (27, "20250108000002-w027_2025010845"),
            (28, "20250108000003-w028_2025010836"),
            (29, "20250108000004-w029_2025010827"),
            (30, "20250108000005-w030_2025010818"),
        ]
    }
    cx_all, cy_all = umb.center_xy(z_vals)
    dummy_slab = PolarSlab(
        ct=np.empty((z_vals.size, ntheta, 1), dtype=np.float32),
        zs=z_vals,
        thetas=thetas,
        rs=rs,
        cx=np.asarray(cx_all, dtype=np.float64),
        cy=np.asarray(cy_all, dtype=np.float64),
        dz=4.0,
        dtheta=float(thetas[1] - thetas[0]),
        dr=dr,
        theta_wraps=False,
    )
    gt_table = build_gt_ray_table(meshes, dummy_slab)
    gt_score = score_rays_against_gt(rays, gt_table)

    # Per-slice (iz) defect / ray coverage summary for fig6
    rays_per_iz = [0] * z_vals.size
    cross_per_iz = [0] * z_vals.size
    for r in rays:
        rays_per_iz[r.iz] += 1
        cross_per_iz[r.iz] += int(r.r_crossings.size)

    report = {
        "benchmark": "PHerc0139_1024sl_streaming",
        "z_range": [4400, 5424],
        "dz": 4,
        "height_mm": round(1024 * 9.362 / 1000.0, 2),
        "theta_range": [th0, th1],
        "r_range": [r0, r1],
        "peak_rss_mb": peak_rss_mb,
        "num_shards": len((json.loads((STORE_DEST / "manifest.json").read_text(encoding="utf-8")))["shards"]),
        "streaming_stats": stats,
        "gt_score": gt_score,
        "per_z_rays": rays_per_iz,
        "per_z_crossings": cross_per_iz,
    }
    SCRATCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    SCRATCH_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "peak_rss_mb": peak_rss_mb,
        "num_tiles": stats["num_tiles"],
        "num_shards": report["num_shards"],
        "total_polar_rays": stats["total_polar_rays"],
        "n_certified_rays": stats["n_certified_rays"],
        "n_certified_crossings": stats["n_certified_crossings"],
        "n_same_winding_pairs": stats["n_same_winding_pairs"],
        "zero_curl_edge_pct": stats["zero_curl_edge_pct"],
        "rays_per_sec": stats["rays_per_sec"],
        "tile_ws_mb": [stats["min_tile_ws_mb"], stats["max_tile_ws_mb"]],
        "villa_valid": stats["villa_store_verification"]["valid"],
        "num_inward_rays": stats["villa_store_verification"]["num_inward_rays"],
        "num_eligible_delta3_rays": stats["villa_store_verification"]["num_eligible_delta3_rays"],
        "vc3d_pcls_valid": stats["vc3d_pcls_validation"]["valid"],
        "gt_score_summary": {k: gt_score[k] for k in ("n_pairs", "exact_int_pct", "within_050_pct", "off_by_1_plus_pct", "mae_wraps")},
    }, indent=2))


if __name__ == "__main__":
    main()
