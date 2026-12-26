"""Head-to-head benchmark on PHercParis4 (Scroll 1) vs official 7-GPU neural winding_inference/.

Compares:
  1. Official ScrollPrize 7-GPU neural winding_inference/ (77.8 GPU-hr, 4,610-patch seed)
  2. curlwind v0.5.0 (ct+lasagna)  -- zero training, CPU only, 0 prior patches
  3. curlwind v0.5.0 (ct+m7)       -- zero training, CPU only, 0 prior patches
  4. curlwind v0.5.0 (ct-only)     -- zero training, CPU only, 0 prior patches
  5. lasagna grad_mag line integral baseline

All stores are scored identically on human-annotated relative_windings.json pairs
inside z=[15308, 15564), r=[150, 1550] (L2 voxels, 9.6 um/vx).

Also computes blind spiral_outward_sense (CW/ACW) across all 5 real scrolls using
cached data where available.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from curlwind.detector import extract_ray_crossings
from curlwind.export_villa import (
    VerifiedCrossingStore,
    export_winding_inference_crossings,
    verify_winding_inference_store,
)
from curlwind.io_s3 import (
    S3ZarrVolume,
    Umbilicus,
    estimate_umbilicus_from_pyramid,
    load_umbilicus,
    sample_lasagna_to_polar,
)
from curlwind.polar import (
    PolarSlab,
    estimate_local_slopes,
    estimate_spiral_outward_sense,
    resample_to_polar,
)
from curlwind.topology import run_curlwind

# ---------------------------------------------------------------------------
# PHercParis4 (Scroll 1) L2 paths (all verified on S3, shape [18946, 8174, 8174])
# ---------------------------------------------------------------------------
CT_KEY = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
M7_KEY = "PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"
LASAGNA_KEY = "PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c.lasagna.json"
SPIRAL_PREFIX = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150"
UMB_LOCAL = REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/umbilicus.json".split("/"))
RW_LOCAL = REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/relative_windings.json".split("/"))
OFFICIAL_WI_DIR = REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/winding_inference".split("/"))

Z0, Z1, DZ = 15308, 15564, 4  # 64 z-planes across 256 L2 slices (2.46 mm)
R0, R1, DR = 150.0, 1550.0, 1.0
NTHETA = 360
CHUNK_Z = 16  # streaming chunk size (16 * ~3110^2 = ~155 MB uint8 raw max)
THRESHOLD = 0.75

OUT_ROOT = REPO_ROOT / "outputs"
RESULT_PATH = REPO_ROOT / "benchmarks" / "results_phercparis4.json"


def _peak_rss_mb() -> float:
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass
    else:
        try:
            import resource
            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        except Exception:
            pass
    return 0.0


def load_gt_pairs(
    rw_path: Path, umb: Umbilicus, z0: float, z1: float, r0: float, r1: float
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load all intra-collection human GT relative_windings pairs inside the ROI."""
    rw = json.loads(rw_path.read_text(encoding="utf-8"))
    cols = rw.get("collections", rw)
    points_meta: List[Dict[str, Any]] = []
    pairs: List[Dict[str, Any]] = []

    for cid, c in cols.items():
        pdict = c.get("points", {})
        c_pts = []
        for pid, p in pdict.items():
            if "p" not in p or "wind_a" not in p or p["wind_a"] is None:
                continue
            x, y, z = float(p["p"][0]), float(p["p"][1]), float(p["p"][2])
            if not (z0 <= z < z1):
                continue
            cx, cy = umb.center_xy(z)
            r = math.hypot(x - cx, y - cy)
            if not (r0 <= r <= r1):
                continue
            rec = {
                "cid": str(cid),
                "pid": str(pid),
                "zyx": [z, y, x],
                "r": r,
                "theta": math.atan2(y - cy, x - cx),
                "wind_a": float(p["wind_a"]),
            }
            c_pts.append(rec)
            points_meta.append(rec)

        c_pts.sort(key=lambda d: d["wind_a"])
        for i in range(len(c_pts)):
            for j in range(i + 1, len(c_pts)):
                dw = c_pts[j]["wind_a"] - c_pts[i]["wind_a"]
                if dw <= 0:
                    continue
                pairs.append(
                    {
                        "cid": c_pts[i]["cid"],
                        "a": c_pts[i]["zyx"],
                        "b": c_pts[j]["zyx"],
                        "r_a": c_pts[i]["r"],
                        "r_b": c_pts[j]["r"],
                        "dw_gt": float(dw),
                    }
                )
    return points_meta, pairs


def build_streaming_polar_slab(umb: Umbilicus) -> Tuple[PolarSlab, Dict[str, Any]]:
    """Build PHercParis4 PolarSlab [64, 360, 1401] via 32-slice streaming chunks."""
    t0 = time.monotonic()
    ct_vol = S3ZarrVolume(CT_KEY, max_workers=8)
    m7_vol = S3ZarrVolume(M7_KEY, max_workers=8)

    z_all = np.arange(Z0, Z1, DZ, dtype=np.float64)
    dtheta = 2.0 * math.pi / NTHETA
    thetas = np.linspace(-math.pi, math.pi, NTHETA, endpoint=False)
    nr = int(round((R1 - R0) / DR)) + 1
    rs = np.linspace(R0, R1, nr)

    nz = z_all.size
    ct_pol = np.empty((nz, NTHETA, nr), dtype=np.float32)
    m7_pol = np.empty((nz, NTHETA, nr), dtype=np.float32)
    las_cos = np.empty((nz, NTHETA, nr), dtype=np.float32)
    las_cos_v = np.empty((nz, NTHETA, nr), dtype=bool)
    las_gm = np.empty((nz, NTHETA, nr), dtype=np.float32)
    las_gm_v = np.empty((nz, NTHETA, nr), dtype=bool)
    las_nr = np.empty((nz, NTHETA, nr), dtype=np.float32)
    las_nt = np.empty((nz, NTHETA, nr), dtype=np.float32)
    las_n_v = np.empty((nz, NTHETA, nr), dtype=bool)

    pad = 4
    cos_t = np.cos(thetas)[None, :, None]
    sin_t = np.sin(thetas)[None, :, None]

    for c_start in range(0, nz, max(1, CHUNK_Z // DZ)):
        z_chunk = z_all[c_start : c_start + max(1, CHUNK_Z // DZ)]
        c_end = c_start + z_chunk.size
        cx_c, cy_c = umb.center_xy(z_chunk)

        zb0 = int(math.floor(z_chunk.min())) - pad
        zb1 = int(math.ceil(z_chunk.max())) + pad + 1
        xs_c = cx_c[:, None, None] + np.array([R0, R1])[None, None, :] * cos_t
        ys_c = cy_c[:, None, None] + np.array([R0, R1])[None, None, :] * sin_t
        yb0 = int(math.floor(ys_c.min())) - pad
        yb1 = int(math.ceil(ys_c.max())) + pad + 1
        xb0 = int(math.floor(xs_c.min())) - pad
        xb1 = int(math.ceil(xs_c.max())) + pad + 1

        gz = np.broadcast_to(z_chunk[:, None, None], (z_chunk.size, NTHETA, nr)) - zb0
        gy = cy_c[:, None, None] + rs[None, None, :] * sin_t - yb0
        gx = cx_c[:, None, None] + rs[None, None, :] * cos_t - xb0
        coords = np.stack([gz, gy, gx], axis=0)

        print(f"  Chunk z=[{int(z_chunk[0])}..{int(z_chunk[-1])}] box=({zb1-zb0},{yb1-yb0},{xb1-xb0})...", flush=True)
        # CT
        ct_box = ct_vol.read_box(zb0, zb1, yb0, yb1, xb0, xb1)
        ct_pol[c_start:c_end] = map_coordinates(
            ct_box.astype(np.float32, copy=False), coords, order=1, mode="constant", cval=0.0
        )
        del ct_box
        gc.collect()

        # m7
        m7_box = m7_vol.read_box(zb0, zb1, yb0, yb1, xb0, xb1)
        m7_pol[c_start:c_end] = np.clip(
            map_coordinates(m7_box.astype(np.float32, copy=False) / 255.0, coords, order=1, mode="constant", cval=0.0),
            0.0, 1.0,
        )
        del m7_box
        gc.collect()

        # lasagna: direct-to-polar sampling (avoids 359M-voxel dense Cartesian upsampling!)
        las_p = sample_lasagna_to_polar(
            LASAGNA_KEY,
            ct_vol.shape,
            z_chunk,
            cy_c,
            cx_c,
            thetas,
            rs,
            max_workers=8,
        )
        las_cos[c_start:c_end] = las_p["cos"]
        las_cos_v[c_start:c_end] = las_p["cos_valid"]
        las_gm[c_start:c_end] = las_p["grad_mag"]
        las_gm_v[c_start:c_end] = las_p["grad_valid"]
        las_nr[c_start:c_end] = las_p["nr"]
        las_nt[c_start:c_end] = las_p["ntheta"]
        las_n_v[c_start:c_end] = las_p["norm_valid"]
        del las_p
        gc.collect()

    cx_all, cy_all = umb.center_xy(z_all)
    slab = PolarSlab(
        ct=ct_pol,
        zs=z_all,
        thetas=thetas,
        rs=rs,
        cx=np.asarray(cx_all, dtype=np.float64),
        cy=np.asarray(cy_all, dtype=np.float64),
        dz=float(DZ),
        dtheta=float(dtheta),
        dr=float(DR),
        theta_wraps=True,
        m7=m7_pol,
        las_cos=las_cos,
        las_cos_valid=las_cos_v,
        las_grad_mag=las_gm,
        las_grad_valid=las_gm_v,
        las_nr=las_nr,
        las_ntheta=las_nt,
        las_norm_valid=las_n_v,
    )
    # Blind polarity check for lasagna cos vs m7 & CT
    ok_m = las_cos_v & (m7_pol > 0.0)
    corr_m7 = float(np.corrcoef(las_cos[ok_m].ravel()[::32], m7_pol[ok_m].ravel()[::32])[0, 1]) if ok_m.any() else 0.0
    corr_ct = float(np.corrcoef(las_cos[las_cos_v].ravel()[::32], ct_pol[las_cos_v].ravel()[::32])[0, 1]) if las_cos_v.any() else 0.0
    las_sign = 1.0 if corr_m7 >= 0.0 else -1.0
    info = {
        "load_seconds": float(time.monotonic() - t0),
        "slab_shape": list(slab.shape),
        "corr_las_cos_vs_m7": corr_m7,
        "corr_las_cos_vs_ct": corr_ct,
        "chosen_lasagna_cos_sign_blind": las_sign,
        "m7_nonzero_frac": float((m7_pol > 0.1).mean()),
        "las_cos_valid_frac": float(las_cos_v.mean()),
        "las_gm_valid_frac": float(las_gm_v.mean()),
        "las_gm_median_valid": float(np.median(las_gm[las_gm_v])) if las_gm_v.any() else 0.0,
        "rss_after_load_mb": _peak_rss_mb(),
    }
    return slab, info


def load_store_arrays_roi(store_dir: Path, z0: float, z1: float, umb: Umbilicus) -> Dict[str, Any]:
    """Load only rays whose crossing z-interval overlaps [z0, z1)."""
    man = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    o_list, s_list, t_list, lv_list, off_list = [], [], [], [], [np.array([0], dtype=np.int64)]
    c_base = 0
    total_rays_global = int(man["num_rays"])
    total_cross_global = int(man["num_crossings"])

    for sh in man["shards"]:
        sd = store_dir / sh["name"]
        arrs = sh["arrays"]
        o = np.load(sd / arrs["ray_origin_zyx"]["file"], mmap_mode="r")
        s = np.load(sd / arrs["ray_step_zyx"]["file"], mmap_mode="r")
        ct = np.load(sd / arrs["crossing_t"]["file"], mmap_mode="r")
        cl = np.load(sd / arrs["crossing_level"]["file"], mmap_mode="r")
        lo = np.load(sd / arrs["crossing_offsets"]["file"], mmap_mode="r")

        first_idx = lo[:-1]
        last_idx = np.maximum(lo[1:] - 1, first_idx)
        z_f = o[:, 0] + ct[first_idx] * s[:, 0]
        z_l = o[:, 0] + ct[last_idx] * s[:, 0]
        keep = (np.maximum(z_f, z_l) >= z0 - 16.0) & (np.minimum(z_f, z_l) < z1 + 16.0) & ((lo[1:] - lo[:-1]) >= 2)
        k_idx = np.flatnonzero(keep)
        if k_idx.size == 0:
            continue

        o_k = np.asarray(o[k_idx], dtype=np.float32)
        s_k = np.asarray(s[k_idx], dtype=np.float32)
        lens = np.asarray(lo[k_idx + 1] - lo[k_idx], dtype=np.int64)
        ct_k = np.empty(int(lens.sum()), dtype=np.float32)
        cl_k = np.empty(int(lens.sum()), dtype=np.int32)
        pos = 0
        for ri, L in zip(k_idx, lens):
            a, b = int(lo[ri]), int(lo[ri + 1])
            ct_k[pos : pos + L] = ct[a:b]
            cl_k[pos : pos + L] = cl[a:b]
            pos += L
        o_list.append(o_k)
        s_list.append(s_k)
        t_list.append(ct_k)
        lv_list.append(cl_k)
        off_list.append(np.cumsum(lens, dtype=np.int64) + c_base)
        c_base += int(lens.sum())

    origins = np.concatenate(o_list) if o_list else np.empty((0, 3), np.float32)
    steps = np.concatenate(s_list) if s_list else np.empty((0, 3), np.float32)
    ts = np.concatenate(t_list) if t_list else np.empty(0, np.float32)
    lvs = np.concatenate(lv_list) if lv_list else np.empty(0, np.int32)
    offsets = np.concatenate(off_list)
    lengths = offsets[1:] - offsets[:-1]

    # Exact villa ray_orientation
    orient = np.ones(len(origins), dtype=np.float32)
    if len(origins) > 0:
        first = offsets[:-1]
        last = offsets[1:] - 1
        pf = origins + ts[first, None] * steps
        pl = origins + ts[last, None] * steps
        cfx, cfy = umb.center_xy(pf[:, 0])
        clx, cly = umb.center_xy(pl[:, 0])
        rf = np.hypot(pf[:, 2] - cfx, pf[:, 1] - cfy)
        rl = np.hypot(pl[:, 2] - clx, pl[:, 1] - cly)
        span = (ts[last] - ts[first]) * np.linalg.norm(steps, axis=-1)
        trend = (rl - rf) / np.maximum(span, 1e-9)
        orient[trend < -0.5] = -1.0

    # Precompute start/end positions for fast ray-to-point distance queries
    p_first = origins + ts[offsets[:-1], None] * steps if len(origins) else np.empty((0, 3), np.float32)
    p_last = origins + ts[offsets[1:] - 1, None] * steps if len(origins) else np.empty((0, 3), np.float32)
    cfx, cfy = umb.center_xy(p_first[:, 0]) if len(origins) else (np.empty(0), np.empty(0))
    clx, cly = umb.center_xy(p_last[:, 0]) if len(origins) else (np.empty(0), np.empty(0))
    r_first = np.hypot(p_first[:, 2] - cfx, p_first[:, 1] - cfy) if len(origins) else np.empty(0)
    r_last = np.hypot(p_last[:, 2] - clx, p_last[:, 1] - cly) if len(origins) else np.empty(0)

    return {
        "manifest": man,
        "global_num_rays": total_rays_global,
        "global_num_crossings": total_cross_global,
        "origin": origins,
        "step": steps,
        "crossing_t": ts,
        "crossing_level": lvs,
        "offset": offsets,
        "length": lengths,
        "orientation": orient,
        "r_min_max": [float(np.minimum(r_first, r_last).min()), float(np.maximum(r_first, r_last).max())] if len(origins) else [0.0, 0.0],
        "r_p95_max": float(np.percentile(np.maximum(r_first, r_last), 95)) if len(origins) else 0.0,
        "delta3_frac": float((lengths >= 4).mean()) if len(lengths) else 0.0,
        "delta3_rays": int((lengths >= 4).sum()),
        "median_crossings": float(np.median(lengths)) if len(lengths) else 0.0,
    }


def _interp_level_on_ray(ts: np.ndarray, lvs: np.ndarray, t_query: float) -> Tuple[float, float]:
    """Return (linearly interpolated crossing_level, distance to nearest crossing in t)."""
    idx = int(np.searchsorted(ts, t_query))
    if idx <= 0:
        return float(lvs[0]), abs(t_query - float(ts[0]))
    if idx >= ts.size:
        return float(lvs[-1]), abs(t_query - float(ts[-1]))
    t0, t1 = float(ts[idx - 1]), float(ts[idx])
    l0, l1 = float(lvs[idx - 1]), float(lvs[idx])
    frac = (t_query - t0) / max(t1 - t0, 1e-9)
    return l0 + frac * (l1 - l0), min(abs(t_query - t0), abs(t_query - t1))


def score_store_on_gt_pairs(
    store: Dict[str, Any],
    pairs: Sequence[Dict[str, Any]],
    *,
    tol_perp: float = 12.0,
    tol_z: float = 12.0,
    margin_t: float = 8.0,
) -> Dict[str, Any]:
    """Fairly score any winding_inference_crossings v1 store on human GT pairs.

    For each GT pair (a, b), finds the single best ray passing within (tol_perp, tol_z)
    of BOTH endpoints (within [t_first - margin_t, t_last + margin_t]) and predicts
    signed delta_w = orientation * (level(t_b) - level(t_a)).
    """
    origins = store["origin"].astype(np.float64)
    steps = store["step"].astype(np.float64)
    ts_all = store["crossing_t"]
    lvs_all = store["crossing_level"]
    offsets = store["offset"]
    orient = store["orientation"]

    step_n2 = np.maximum((steps * steps).sum(axis=1), 1e-12)
    step_norm = np.sqrt(step_n2)
    t_first = ts_all[offsets[:-1]].astype(np.float64)
    t_last = ts_all[offsets[1:] - 1].astype(np.float64)
    z_mid = origins[:, 0] + 0.5 * (t_first + t_last) * steps[:, 0]

    preds: List[Dict[str, Any]] = []
    # Also compute per-point ray coverage
    for p in pairs:
        pa = np.asarray(p["a"], dtype=np.float64)
        pb = np.asarray(p["b"], dtype=np.float64)
        # Fast prefilter in z
        z_lo = min(pa[0], pb[0]) - tol_z - 32.0
        z_hi = max(pa[0], pb[0]) + tol_z + 32.0
        cand = np.flatnonzero((z_mid >= z_lo) & (z_mid <= z_hi))
        if cand.size == 0:
            continue
        o = origins[cand]
        s = steps[cand]
        n2 = step_n2[cand]
        sn = step_norm[cand]
        tf = t_first[cand]
        tl = t_last[cand]

        da = pa[None, :] - o
        ta = (da * s).sum(axis=1) / n2
        proj_a = o + ta[:, None] * s
        dz_a = np.abs(pa[0] - proj_a[:, 0])
        d_perp_a = np.linalg.norm(pa[None, :] - proj_a, axis=1)

        db = pb[None, :] - o
        tb = (db * s).sum(axis=1) / n2
        proj_b = o + tb[:, None] * s
        dz_b = np.abs(pb[0] - proj_b[:, 0])
        d_perp_b = np.linalg.norm(pb[None, :] - proj_b, axis=1)

        ok = (
            (d_perp_a <= tol_perp)
            & (d_perp_b <= tol_perp)
            & (dz_a <= tol_z)
            & (dz_b <= tol_z)
            & (ta >= tf - margin_t / sn)
            & (ta <= tl + margin_t / sn)
            & (tb >= tf - margin_t / sn)
            & (tb <= tl + margin_t / sn)
        )
        ok_idx = np.flatnonzero(ok)
        if ok_idx.size == 0:
            continue
        # Pick the closest ray by max(d_perp_a, d_perp_b) + 0.25*(d_perp_a + d_perp_b)
        cost = np.maximum(d_perp_a[ok_idx], d_perp_b[ok_idx]) + 0.25 * (d_perp_a[ok_idx] + d_perp_b[ok_idx])
        best_local = int(ok_idx[int(np.argmin(cost))])
        ri = int(cand[best_local])
        s0, s1 = int(offsets[ri]), int(offsets[ri + 1])
        r_ts = ts_all[s0:s1]
        r_lvs = lvs_all[s0:s1]
        la, _ = _interp_level_on_ray(r_ts, r_lvs, float(ta[best_local]))
        lb, _ = _interp_level_on_ray(r_ts, r_lvs, float(tb[best_local]))
        pred_dw = float(orient[ri]) * (lb - la)
        gt_dw = float(p["dw_gt"])
        preds.append(
            {
                "cid": p["cid"],
                "dw_gt": gt_dw,
                "dw_pred": pred_dw,
                "err": pred_dw - gt_dw,
                "abs_err": abs(pred_dw - gt_dw),
                "exact": abs(round(pred_dw) - gt_dw) < 0.1,
                "pm1": abs(round(pred_dw) - gt_dw) <= 1.1,
                "r_a": p["r_a"],
                "r_b": p["r_b"],
                "d_perp": float(max(d_perp_a[best_local], d_perp_b[best_local])),
                "n_matching_rays": int(ok_idx.size),
            }
        )

    def _agg(sub: List[Dict[str, Any]], total_n: int) -> Dict[str, Any]:
        if not sub:
            return {"n_total": total_n, "n_covered": 0, "coverage": 0.0}
        errs = np.array([d["abs_err"] for d in sub], dtype=np.float64)
        exact = np.array([d["exact"] for d in sub], dtype=np.float64)
        pm1 = np.array([d["pm1"] for d in sub], dtype=np.float64)
        ratios = np.array([d["dw_pred"] / d["dw_gt"] for d in sub], dtype=np.float64)
        return {
            "n_total": int(total_n),
            "n_covered": len(sub),
            "coverage": float(len(sub) / max(total_n, 1)),
            "exact_acc": float(exact.mean()),
            "pm1_acc": float(pm1.mean()),
            "mae": float(errs.mean()),
            "p95_abs_err": float(np.percentile(errs, 95)),
            "median_scale_ratio": float(np.median(ratios)),
        }

    buckets = {
        "all": (lambda d: True),
        "hop_1": (lambda d: abs(d["dw_gt"] - 1.0) < 0.1),
        "hop_2_5": (lambda d: 2.0 <= d["dw_gt"] <= 5.0),
        "hop_6_plus": (lambda d: d["dw_gt"] >= 6.0),
        "villa_3_15": (lambda d: 3.0 <= d["dw_gt"] <= 15.0),
    }
    summary = {}
    for bname, fn in buckets.items():
        tot = sum(1 for p in pairs if fn(p))
        sub = [d for d in preds if fn(d)]
        summary[bname] = _agg(sub, tot)

    # Keep scatter pairs (up to 400 evenly sampled for compact JSON & figure)
    scatter = preds if len(preds) <= 400 else preds[:: max(1, len(preds) // 400)]
    return {"tol_perp": tol_perp, "tol_z": tol_z, "buckets": summary, "scatter": scatter}


def score_lasagna_grad_mag_baseline(
    slab: PolarSlab, pairs: Sequence[Dict[str, Any]], umb: Umbilicus
) -> Dict[str, Any]:
    """Integrate decoded lasagna grad_mag along straight segment p_a -> p_b (128 midpoints)."""
    assert slab.las_grad_mag is not None and slab.las_grad_valid is not None
    preds = []
    t_frac = (np.arange(128, dtype=np.float64) + 0.5) / 128.0
    for p in pairs:
        pa = np.asarray(p["a"], dtype=np.float64)
        pb = np.asarray(p["b"], dtype=np.float64)
        seg = pa[None, :] + t_frac[:, None] * (pb - pa)[None, :]
        seg_len = float(np.linalg.norm(pb - pa))
        cx, cy = umb.center_xy(seg[:, 0])
        r = np.hypot(seg[:, 2] - cx, seg[:, 1] - cy)
        th = np.arctan2(seg[:, 1] - cy, seg[:, 2] - cx)

        iz = np.clip((seg[:, 0] - slab.zs[0]) / slab.dz, 0.0, slab.shape[0] - 1.0)
        it = np.mod((th - slab.thetas[0]) / slab.dtheta, slab.shape[1])
        ir = np.clip((r - slab.rs[0]) / slab.dr, 0.0, slab.shape[2] - 1.0)
        coords = np.stack([iz, it, ir], axis=0)
        vals = map_coordinates(slab.las_grad_mag, coords, order=1, mode="nearest")
        val_ok = map_coordinates(slab.las_grad_valid.astype(np.float32), coords, order=1, mode="nearest") > 0.5
        if float(val_ok.mean()) < 0.8:
            continue
        # Fill sparse invalid points with mean valid density
        dens = float(np.mean(vals[val_ok]))
        pred_dw = dens * seg_len
        gt_dw = float(p["dw_gt"])
        preds.append(
            {
                "cid": p["cid"],
                "dw_gt": gt_dw,
                "dw_pred": pred_dw,
                "abs_err": abs(pred_dw - gt_dw),
                "exact": abs(round(pred_dw) - gt_dw) < 0.1,
                "pm1": abs(round(pred_dw) - gt_dw) <= 1.1,
            }
        )

    def _agg(sub: List[Dict[str, Any]], total_n: int) -> Dict[str, Any]:
        if not sub:
            return {"n_total": total_n, "n_covered": 0, "coverage": 0.0}
        return {
            "n_total": int(total_n),
            "n_covered": len(sub),
            "coverage": float(len(sub) / max(total_n, 1)),
            "exact_acc": float(np.mean([d["exact"] for d in sub])),
            "pm1_acc": float(np.mean([d["pm1"] for d in sub])),
            "mae": float(np.mean([d["abs_err"] for d in sub])),
            "median_scale_ratio": float(np.median([d["dw_pred"] / d["dw_gt"] for d in sub])),
        }

    buckets = {
        "all": (lambda d: True),
        "hop_1": (lambda d: abs(d["dw_gt"] - 1.0) < 0.1),
        "hop_2_5": (lambda d: 2.0 <= d["dw_gt"] <= 5.0),
        "hop_6_plus": (lambda d: d["dw_gt"] >= 6.0),
        "villa_3_15": (lambda d: 3.0 <= d["dw_gt"] <= 15.0),
    }
    return {
        "buckets": {
            b: _agg([d for d in preds if fn(d)], sum(1 for p in pairs if fn(p)))
            for b, fn in buckets.items()
        }
    }


def compute_5_scroll_sense() -> Dict[str, Any]:
    """Run blind estimate_spiral_outward_sense on the other 4 cached real scrolls."""
    out: Dict[str, Any] = {}
    # Reuse cached boxes where present
    checks = [
        {
            "name": "PHerc0139_R2",
            "ct_key": "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
            "m7_key": "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
            "umb_key": "PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json",
            "tf_key": "PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json",
            "cache": REPO_ROOT / "data_cache",
            "z_vals": np.arange(3850, 3890, 4, dtype=np.float64),
            "r0": 450.0,
            "r1": 750.0,
            "ntheta": 180,
        },
        {
            "name": "PHerc0211",
            "ct_key": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0",
            "m7_key": "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
            "umb_key": "PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json",
            "tf_key": None,
            "umb_scale": 1.0,
            "cache": Path(r"f:\ai\test\sheetlock\data_cache"),
            "z_vals": np.arange(8480, 8540, 6, dtype=np.float64),
            "r0": 450.0,
            "r1": 750.0,
            "ntheta": 180,
        },
        {
            "name": "PHerc1667",
            "ct_key": "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2",
            "m7_key": None,
            "las_key": "PHerc1667/representations/predictions/lasagna/20251217075048-lasagna-20260419180421-L2/PHerc1667-20251217075048-lasagna-20260724.lasagna.json",
            "umb_key": None,
            "pyramid_l5": "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/5",
            "tf_key": None,
            "cache": REPO_ROOT / "data_cache",
            "z_vals": np.arange(2200, 2240, 4, dtype=np.float64),
            "r0": 350.0,
            "r1": 650.0,
            "ntheta": 180,
        },
        {
            "name": "PHerc0332",
            "ct_key": "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2",
            "m7_key": "PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0",
            "umb_key": "PHerc0332/representations/umbilicus/20251211183505-umbilicus-20260828110920.json",
            "tf_key": None,
            "umb_scale": 0.25,
            "cache": Path(r"f:\ai\test\sheetlock\data_cache"),
            "z_vals": np.arange(3500, 3540, 4, dtype=np.float64),
            "r0": 450.0,
            "r1": 750.0,
            "ntheta": 180,
        },
    ]
    from curlwind.io_s3 import load_transformed_umbilicus

    for cfg in checks:
        try:
            z_vals = cfg["z_vals"]
            if cfg.get("tf_key"):
                umb = load_transformed_umbilicus(cfg["umb_key"], cfg["tf_key"], cache_dir=cfg["cache"])
            elif cfg.get("umb_key"):
                umb = load_umbilicus(cfg["umb_key"], scale=cfg.get("umb_scale", 1.0), cache_dir=cfg["cache"])
            else:
                umb = estimate_umbilicus_from_pyramid(
                    cfg["pyramid_l5"], float(z_vals[0]), float(z_vals[-1]),
                    z_scale=8.0, xy_scale=8.0, cache_dir=cfg["cache"],
                )
            cx, cy = umb.center_xy(z_vals)
            thetas = np.linspace(-math.pi, math.pi, cfg["ntheta"], endpoint=False)
            pad = 4
            zb0, zb1 = int(z_vals.min()) - pad, int(z_vals.max()) + pad + 1
            xs = cx[:, None, None] + np.array([cfg["r0"], cfg["r1"]])[None, None, :] * np.cos(thetas)[None, :, None]
            ys = cy[:, None, None] + np.array([cfg["r0"], cfg["r1"]])[None, None, :] * np.sin(thetas)[None, :, None]
            yb0, yb1 = int(math.floor(ys.min())) - pad, int(math.ceil(ys.max())) + pad + 1
            xb0, xb1 = int(math.floor(xs.min())) - pad, int(math.ceil(xs.max())) + pad + 1
            ct_vol = S3ZarrVolume(cfg["ct_key"], cache_dir=cfg["cache"])
            ct_box = ct_vol.read_box(zb0, zb1, yb0, yb1, xb0, xb1)
            m7_box = None
            if cfg.get("m7_key"):
                m7_vol = S3ZarrVolume(cfg["m7_key"], cache_dir=cfg["cache"])
                m7_box = m7_vol.read_box(zb0, zb1, yb0, yb1, xb0, xb1).astype(np.float32) / 255.0
            slab = resample_to_polar(
                ct_box, (zb0, yb0, xb0), umb,
                z_values=z_vals, theta_start=-math.pi, theta_end=math.pi,
                dtheta=2.0 * math.pi / cfg["ntheta"],
                r_start=cfg["r0"], r_end=cfg["r1"], dr=1.0,
                m7_box=m7_box, theta_wraps=True,
            )
            guide = slab.m7 if slab.m7 is not None else slab.ct
            if cfg.get("las_key"):
                rs = np.linspace(cfg["r0"], cfg["r1"], slab.shape[2])
                las_p = sample_lasagna_to_polar(
                    cfg["las_key"], ct_vol.shape, z_vals, cy, cx, thetas, rs, cache_dir=cfg["cache"]
                )
                ok = las_p["cos_valid"]
                corr = float(np.corrcoef(las_p["cos"][ok].ravel()[::16], slab.ct[ok].ravel()[::16])[0, 1]) if ok.any() else 1.0
                sgn = 1.0 if corr >= 0 else -1.0
                slab.las_nr = las_p["nr"]
                slab.las_ntheta = las_p["ntheta"]
                slab.las_norm_valid = las_p["norm_valid"]
                guide = sgn * las_p["cos"]
            estimate_local_slopes(slab, source_field=guide)
            est = estimate_spiral_outward_sense(slab)
            out[cfg["name"]] = est.to_dict()
            print(f"  sense {cfg['name']}: {est.sense} dr_signed={est.dr_per_winding_signed:+.2f} z={est.z_score:.1f} agree={est.ring_agreement:.2f}", flush=True)
        except Exception as e:
            out[cfg["name"]] = {"error": str(e)}
            print(f"  sense {cfg['name']} failed: {e}", flush=True)
    return out


def main() -> None:
    print("=== PHercParis4 (Scroll 1) vs Official 7-GPU Neural winding_inference/ ===", flush=True)
    umb = load_umbilicus(UMB_LOCAL)
    pts_meta, gt_pairs = load_gt_pairs(RW_LOCAL, umb, Z0, Z1, R0, R1)
    print(f"GT in ROI z=[{Z0},{Z1}), r=[{R0},{R1}]: {len(pts_meta)} pts, {len(gt_pairs)} pairs, max_dw={max(p['dw_gt'] for p in gt_pairs):.0f}", flush=True)

    # 1. Build streaming polar slab
    slab, load_info = build_streaming_polar_slab(umb)
    print("Slab loaded:", json.dumps(load_info, indent=2), flush=True)
    las_sign = load_info["chosen_lasagna_cos_sign_blind"]

    # 2. Blind spiral_outward_sense on PHercParis4 (three cues!)
    sense_results: Dict[str, Any] = {}
    for label, field in [
        ("ct+lasagna", las_sign * slab.las_cos),
        ("ct+m7", slab.m7),
        ("ct_only", slab.ct),
    ]:
        estimate_local_slopes(slab, source_field=field)
        est = estimate_spiral_outward_sense(slab)
        sense_results[label] = est.to_dict()
        print(f"  PHercParis4 sense ({label}): {est.sense} dr_signed={est.dr_per_winding_signed:+.2f} z={est.z_score:.1f} agree={est.ring_agreement:.2f} n_rings={est.n_rings}", flush=True)

    # 3. Official 7-GPU neural store (load ROI slice)
    print("\nLoading official 7-GPU neural winding_inference/ ROI...", flush=True)
    t_off = time.monotonic()
    off_store = load_store_arrays_roi(OFFICIAL_WI_DIR, Z0, Z1, umb)
    off_load_s = time.monotonic() - t_off
    r_lo, r_hi = off_store["r_min_max"]
    print(
        f"  Official 7-GPU ROI: {len(off_store['origin'])} rays ({off_store['global_num_rays']} global, "
        f"{off_store['global_num_crossings']} crossings, 77.8 GPU-hr), "
        f"r=[{r_lo:.1f}, {r_hi:.1f}] (p95={off_store['r_p95_max']:.1f}), "
        f"delta>=3: {off_store['delta3_frac']*100:.1f}%, med_cross={off_store['median_crossings']:.1f}",
        flush=True,
    )
    # Fair covered subset: pairs where both endpoints lie inside official store's radial span
    gt_pairs_off_covered = [p for p in gt_pairs if p["r_a"] <= off_store["r_p95_max"] and p["r_b"] <= off_store["r_p95_max"]]
    print(f"  GT pairs inside official neural r<=p95 ({off_store['r_p95_max']:.0f}): {len(gt_pairs_off_covered)} / {len(gt_pairs)}", flush=True)

    off_score_all = score_store_on_gt_pairs(off_store, gt_pairs, tol_perp=12.0, tol_z=12.0)
    off_score_cov = score_store_on_gt_pairs(off_store, gt_pairs_off_covered, tol_perp=12.0, tol_z=12.0)
    print(f"  Official 7-GPU (all GT):     {off_score_all['buckets']['all']}", flush=True)
    print(f"  Official 7-GPU (covered GT): {off_score_cov['buckets']['all']}", flush=True)

    # 4. Run curlwind v0.5.0 modes and export native winding_inference_crossings v1 stores
    cw_results: Dict[str, Any] = {}
    for mode, store_name, guide in [
        ("ct+lasagna", "phercparis4_curlwind_lasagna", las_sign * slab.las_cos),
        ("ct+m7", "phercparis4_curlwind_m7", slab.m7),
        ("ct-only", "phercparis4_curlwind_ct", slab.ct),
    ]:
        print(f"\nRunning curlwind v0.5.0 ({mode})...", flush=True)
        t0 = time.monotonic()
        estimate_local_slopes(slab, source_field=guide)
        cv = extract_ray_crossings(slab, modality=mode, lasagna_cos_sign=las_sign)
        t_det = time.monotonic() - t0
        res = run_curlwind(cv, threshold=THRESHOLD)
        t_tot = time.monotonic() - t0

        out_dir = OUT_ROOT / store_name
        export_winding_inference_crossings(
            res.certified_rays,
            out_dir,
            max_rays_per_shard=50000,
            coord_scale=1.0,
            spiral_outward_sense=sense_results.get(mode if mode != "ct-only" else "ct_only"),
            extra_metadata={"scroll": "PHercParis4", "level": "L2", "modality": mode, "z_range": [Z0, Z1], "r_range": [R0, R1]},
        )
        ver = verify_winding_inference_store(out_dir, z_to_umbilicus_yx=umb.center_yx)
        cw_store = load_store_arrays_roi(out_dir, Z0, Z1, umb)
        sc_all = score_store_on_gt_pairs(cw_store, gt_pairs, tol_perp=12.0, tol_z=12.0)
        sc_cov = score_store_on_gt_pairs(cw_store, gt_pairs_off_covered, tol_perp=12.0, tol_z=12.0)

        # Compute zero-curl fraction across interior edges
        n_edges = 0
        n_zero_curl = 0
        for iz in range(len(res.burgers.has_burgers_1step)):
            for it in range(len(res.burgers.has_burgers_1step[iz])):
                arr = res.burgers.has_burgers_1step[iz][it]
                n_edges += int(arr.size)
                n_zero_curl += int((~arr).sum())

        cw_results[mode] = {
            "store_dir": str(out_dir),
            "detect_seconds": float(t_det),
            "total_seconds": float(t_tot),
            "rays_per_sec": float((slab.shape[0] * slab.shape[1]) / max(t_tot, 1e-6)),
            "n_certified_rays": len(res.certified_rays),
            "n_same_winding_tracks": len(res.same_winding_tracks),
            "zero_curl_frac": float(n_zero_curl / max(n_edges, 1)),
            "delta3_rays": cw_store["delta3_rays"],
            "delta3_frac": cw_store["delta3_frac"],
            "median_crossings": cw_store["median_crossings"],
            "r_min_max": cw_store["r_min_max"],
            "villa_verify": ver,
            "score_all_gt": sc_all,
            "score_official_covered_gt": sc_cov,
        }
        print(
            f"  curlwind ({mode}): {t_tot:.2f}s | {len(res.certified_rays)} rays | "
            f"delta>=3: {cw_store['delta3_frac']*100:.1f}% | zero_curl: {cw_results[mode]['zero_curl_frac']*100:.1f}% | "
            f"all_GT={sc_all['buckets']['all']}",
            flush=True,
        )

    # 5. lasagna grad_mag baseline
    gm_all = score_lasagna_grad_mag_baseline(slab, gt_pairs, umb)
    gm_cov = score_lasagna_grad_mag_baseline(slab, gt_pairs_off_covered, umb)
    print(f"\n  lasagna grad_mag (all GT): {gm_all['buckets']['all']}", flush=True)

    # 6. Blind spiral_outward_sense across all 5 scrolls
    print("\nComputing blind spiral_outward_sense across other 4 scrolls...", flush=True)
    sense_other = compute_5_scroll_sense()
    sense_5scrolls = {"PHercParis4": sense_results["ct+lasagna"], **sense_other}

    # 7. Save JSON
    results = {
        "scroll": "PHercParis4 (Scroll 1, L2 9.6 um/vx)",
        "roi": {"z0": Z0, "z1": Z1, "dz": DZ, "r0": R0, "r1": R1, "dr": DR, "ntheta": NTHETA},
        "gt_summary": {
            "n_points": len(pts_meta),
            "n_pairs_all": len(gt_pairs),
            "n_pairs_official_covered": len(gt_pairs_off_covered),
            "max_dw_gt": float(max(p["dw_gt"] for p in gt_pairs)),
        },
        "load_info": load_info,
        "peak_rss_mb": _peak_rss_mb(),
        "spiral_outward_sense_phercparis4": sense_results,
        "spiral_outward_sense_5scrolls": sense_5scrolls,
        "official_7gpu_neural": {
            "compute_cost_seconds_7gpu": float(off_store["manifest"]["source_attributes"]["elapsed_seconds"]),
            "compute_cost_gpu_hours": float(off_store["manifest"]["source_attributes"]["elapsed_seconds"]) * 7.0 / 3600.0,
            "model_ckpt": off_store["manifest"]["source_attributes"]["model_ckpt"],
            "fit_checkpoint_seed": off_store["manifest"]["source_attributes"]["fit_checkpoint"],
            "global_num_rays": off_store["global_num_rays"],
            "global_num_crossings": off_store["global_num_crossings"],
            "roi_num_rays": len(off_store["origin"]),
            "roi_r_min_max": off_store["r_min_max"],
            "roi_r_p95_max": off_store["r_p95_max"],
            "roi_delta3_rays": off_store["delta3_rays"],
            "roi_delta3_frac": off_store["delta3_frac"],
            "roi_median_crossings": off_store["median_crossings"],
            "score_all_gt": off_score_all,
            "score_official_covered_gt": off_score_cov,
        },
        "curlwind_v050": cw_results,
        "lasagna_grad_mag_baseline": {
            "score_all_gt": gm_all,
            "score_official_covered_gt": gm_cov,
        },
    }
    RESULT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULT_PATH} (Peak RSS={_peak_rss_mb():.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
