"""Multi-scroll real-data benchmark suite for curlwind (4 Herculaneum scrolls, 3 modalities).

Benchmarks:
  1. PHerc0139_R2 (9.362 um, pinch & curvature, w025..w030): ct+m7 + ct-only
  2. PHerc0139_R1 (9.362 um, compressed hazy region, w025..w030): ct+m7 + ct-only
  3. PHerc1667    (2.399 um L2, w028..w035, ZERO m7): ct+lasagna + grad_mag_integral baseline
  4. PHerc0211    (9.362 um, crop1711 First Letters): cross-modality ct+m7 vs ct+lasagna vs ct-only
  5. PHerc0332    (2.399 um L2, blind unannotated scroll): throughput + defect map + villa export

Saves quantitative results to benchmarks/results.json and exports verified
villa/spiral-fitting winding_inference_crossings v1 stores to outputs/stores/.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d

from curlwind.detector import CrossingVolume, extract_ray_crossings
from curlwind.export_villa import (
    VerifiedCrossingStore,
    export_vc3d_point_collections,
    export_winding_inference_crossings,
    verify_winding_inference_store,
)
from curlwind.io_s3 import (
    S3ZarrVolume,
    TifxyzMesh,
    Umbilicus,
    estimate_umbilicus_from_pyramid,
    load_lasagna_slab,
    load_tifxyz,
    load_transformed_umbilicus,
    load_umbilicus,
)
from curlwind.polar import PolarSlab, estimate_local_slopes, resample_to_polar
from curlwind.topology import (
    BurgersField,
    CertifiedRay,
    SameWindingTrack,
    build_same_winding_pairs,
    certify_and_split_rays,
    compute_burgers_field,
    extract_same_winding_tracks,
)
from curlwind.winding_fit import evaluate_winding_field, fit_winding_field

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
STORE_DIR = OUT_DIR / "stores"
BENCH_JSON = ROOT / "benchmarks" / "results.json"


# ---------------------------------------------------------------------------
# Helpers: Ground-truth wrap extraction on polar rays & rigorous scoring
# ---------------------------------------------------------------------------

def _wrap_angle_diff(a: np.ndarray | float, b: float) -> np.ndarray:
    return (np.asarray(a, dtype=np.float64) - b + np.pi) % (2.0 * np.pi) - np.pi


# Blind official / L5 pyramid centerlines — zero ground-truth mesh usage!
PHERC0139_UMB_KEY = "PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json"
PHERC0139_TF_KEY = "PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json"
PHERC1667_PYRAMID_L5 = "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/5"


def build_gt_ray_table(
    meshes: Dict[int, TifxyzMesh],
    slab: PolarSlab,
    *,
    z_pad: float = 40.0,
    th_pad: float = 0.10,
) -> List[List[Tuple[np.ndarray, np.ndarray]]]:
    """Interpolate smooth GT wrap radii r_gt(w, z, theta) onto every polar ray."""
    Nz, Nt, _ = slab.shape
    z_lo, z_hi = float(slab.zs[0]) - z_pad, float(slab.zs[-1]) + z_pad
    th_mid = 0.5 * (float(slab.thetas[0]) + float(slab.thetas[-1]))
    th_hw = 0.5 * (float(slab.thetas[-1]) - float(slab.thetas[0])) + th_pad
    r_lo, r_hi = float(slab.rs[0]), float(slab.rs[-1])
    zz, tt = np.meshgrid(slab.zs, slab.thetas, indexing="ij")

    ws_sorted = sorted(meshes.keys())
    r_grid = np.full((len(ws_sorted), Nz, Nt), np.nan, dtype=np.float64)
    for wi, w in enumerate(ws_sorted):
        m = meshes[w]
        s = m.valid & (m.z >= z_lo) & (m.z <= z_hi)
        if int(s.sum()) < 10:
            continue
        mz = m.z[s].astype(np.float64)
        mx = m.x[s].astype(np.float64)
        my = m.y[s].astype(np.float64)
        cx = np.interp(mz, slab.zs, slab.cx)
        cy = np.interp(mz, slab.zs, slab.cy)
        rr = np.hypot(mx - cx, my - cy)
        th = np.arctan2(my - cy, mx - cx)
        th_u = th_mid + ((th - th_mid + np.pi) % (2.0 * np.pi) - np.pi)
        sm = (np.abs(th_u - th_mid) <= th_hw) & (rr >= r_lo - 25.0) & (rr <= r_hi + 25.0)
        if int(sm.sum()) < 6:
            continue
        pts = np.stack([mz[sm] / 20.0, th_u[sm] / 0.02], axis=1)
        fn = LinearNDInterpolator(pts, rr[sm])
        vals = fn(zz / 20.0, tt / 0.02)
        vals[(vals < r_lo) | (vals > r_hi)] = np.nan
        r_grid[wi] = vals

    ws_arr = np.asarray(ws_sorted, dtype=np.float64)
    table: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    for iz in range(Nz):
        row: List[Tuple[np.ndarray, np.ndarray]] = []
        for it in range(Nt):
            rv = r_grid[:, iz, it]
            ok = np.isfinite(rv)
            if int(ok.sum()) >= 2:
                ra = rv[ok]
                wa = ws_arr[ok]
                if np.all(np.diff(ra) > 0.5):
                    row.append((ra, wa))
                else:
                    row.append((np.empty(0), np.empty(0)))
            else:
                row.append((np.empty(0), np.empty(0)))
        table.append(row)
    return table


def collect_gt_eval_points(
    gt_table: List[List[Tuple[np.ndarray, np.ndarray]]], slab: PolarSlab
) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten GT polar table into (N, 3) zyx coordinates and integer winding labels."""
    pts, ws = [], []
    for iz in range(slab.shape[0]):
        zt = float(slab.zs[iz])
        cx, cy = float(slab.cx[iz]), float(slab.cy[iz])
        for it in range(slab.shape[1]):
            gr, gw = gt_table[iz][it]
            if gr.size == 0:
                continue
            th = float(slab.thetas[it])
            st, ct = math.sin(th), math.cos(th)
            for rv, wv in zip(gr, gw):
                pts.append([zt, cy + rv * st, cx + rv * ct])
                ws.append(wv)
    if not pts:
        return np.empty((0, 3), np.float64), np.empty(0, np.float64)
    return np.asarray(pts, dtype=np.float64), np.asarray(ws, dtype=np.float64)


def score_rays_against_gt(
    rays: List[CertifiedRay],
    gt_table: List[List[Tuple[np.ndarray, np.ndarray]]],
    *,
    max_pair_margin_vx: float = 4.0,
) -> Dict[str, Any]:
    """Evaluate relative-winding pairs against ground-truth wraps on the exact same rays.

    Reports BOTH continuous piecewise-linear GT winding errors AND discrete integer
    Δw accuracy (when endpoints match GT wraps).
    """
    abs_errs: List[float] = []
    dw_pred_list: List[int] = []
    exact_int_ok = 0
    exact_int_tot = 0
    long_ok = 0
    long_tot = 0
    rays_in_gt = 0
    crossings_in_gt = 0
    by_span: Dict[int, List[float]] = {}

    for r in rays:
        gr, gw = gt_table[r.iz][r.it]
        if gr.size < 2:
            continue
        r_lo, r_hi = float(gr[0]) - max_pair_margin_vx, float(gr[-1]) + max_pair_margin_vx
        mask = (r.r_crossings >= r_lo) & (r.r_crossings <= r_hi)
        idx_in = np.nonzero(mask)[0]
        if idx_in.size < 2:
            continue
        rays_in_gt += 1
        crossings_in_gt += int(idx_in.size)

        # Piecewise-linear GT winding function W_gt(r)
        w_gt_interp = interp1d(gr, gw, kind="linear", bounds_error=False, fill_value="extrapolate")
        r_sub = r.r_crossings[idx_in].astype(np.float64)
        l_sub = r.levels[idx_in].astype(np.int64)
        w_cont = w_gt_interp(r_sub)

        # Nearest GT wrap assignment for discrete integer metric
        nearest = np.array([int(np.argmin(np.abs(gr - rv))) for rv in r_sub])
        dist_nearest = np.array([abs(float(gr[nearest[k]] - r_sub[k])) for k in range(r_sub.size)])
        # Local half-gap tolerance
        med_gap = float(np.median(np.diff(gr))) if gr.size >= 2 else 12.0
        snap_ok = dist_nearest <= max(4.5, 0.55 * med_gap)

        L = r_sub.size
        for i in range(L):
            for j in range(i + 1, L):
                dw_p = int(l_sub[j] - l_sub[i])
                dw_t = float(w_cont[j] - w_cont[i])
                err = abs(dw_p - dw_t)
                abs_errs.append(err)
                dw_pred_list.append(dw_p)
                span_bin = min(dw_p, 6)
                by_span.setdefault(span_bin, []).append(err)
                if dw_p >= 3:
                    long_tot += 1
                    if err < 0.5:
                        long_ok += 1
                if snap_ok[i] and snap_ok[j]:
                    exact_int_tot += 1
                    if int(gw[nearest[j]] - gw[nearest[i]]) == dw_p:
                        exact_int_ok += 1

    if not abs_errs:
        return {
            "n_rays_in_gt": 0,
            "n_crossings_in_gt": 0,
            "n_pairs": 0,
            "mae_wraps": None,
            "exact_int_pct": None,
            "within_050_pct": None,
            "within_025_pct": None,
            "off_by_1_plus_pct": None,
            "long_range_ge3_n": 0,
            "long_range_ge3_pct": None,
            "by_span": {},
        }

    ea = np.asarray(abs_errs, dtype=np.float64)
    span_summary = {
        str(k): {
            "n": len(v),
            "within_050_pct": round(100.0 * float((np.asarray(v) < 0.5).mean()), 2),
            "mae": round(float(np.mean(v)), 4),
        }
        for k, v in sorted(by_span.items())
    }
    return {
        "n_rays_in_gt": int(rays_in_gt),
        "n_crossings_in_gt": int(crossings_in_gt),
        "n_pairs": int(ea.size),
        "mae_wraps": round(float(ea.mean()), 4),
        "p95_wraps": round(float(np.percentile(ea, 95)), 4),
        "exact_int_pct": round(100.0 * exact_int_ok / max(exact_int_tot, 1), 2),
        "exact_int_n": int(exact_int_tot),
        "within_050_pct": round(100.0 * float((ea < 0.5).mean()), 2),
        "within_025_pct": round(100.0 * float((ea <= 0.25).mean()), 2),
        "off_by_1_plus_pct": round(100.0 * float((ea >= 0.75).mean()), 2),
        "long_range_ge3_n": int(long_tot),
        "long_range_ge3_pct": round(100.0 * long_ok / max(long_tot, 1), 2) if long_tot else None,
        "by_span": span_summary,
    }


def score_grad_mag_integral(
    slab: PolarSlab,
    raw_rays: List[CertifiedRay],
    gt_table: List[List[Tuple[np.ndarray, np.ndarray]]],
) -> Dict[str, Any]:
    """Baseline: legacy spiral-fitting grad_mag line integration along the exact same rays."""
    if slab.las_grad_mag is None or slab.las_grad_valid is None:
        return {}
    rs = slab.rs
    dr = slab.dr
    abs_errs = []
    long_ok = long_tot = 0
    for r in raw_rays:
        gr, gw = gt_table[r.iz][r.it]
        if gr.size < 2:
            continue
        r_lo, r_hi = float(gr[0]) - 4.0, float(gr[-1]) + 4.0
        idx_in = np.nonzero((r.r_crossings >= r_lo) & (r.r_crossings <= r_hi))[0]
        if idx_in.size < 2:
            continue
        w_gt_interp = interp1d(gr, gw, kind="linear", bounds_error=False, fill_value="extrapolate")
        gm_1d = slab.las_grad_mag[r.iz, r.it]
        ok_1d = slab.las_grad_valid[r.iz, r.it]
        if not np.any(ok_1d):
            continue
        # Cumulative integral of grad_mag * dr along radial ray
        gm_clean = np.where(ok_1d, gm_1d, np.median(gm_1d[ok_1d]))
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (gm_clean[:-1] + gm_clean[1:]) * dr)])
        cum_interp = interp1d(rs, cum, kind="linear", bounds_error=False, fill_value="extrapolate")
        r_sub = r.r_crossings[idx_in].astype(np.float64)
        l_sub = r.levels[idx_in].astype(np.int64)
        p_int = cum_interp(r_sub)
        w_cont = w_gt_interp(r_sub)
        L = r_sub.size
        for i in range(L):
            for j in range(i + 1, L):
                err = abs(float(p_int[j] - p_int[i]) - float(w_cont[j] - w_cont[i]))
                abs_errs.append(err)
                if int(l_sub[j] - l_sub[i]) >= 3:
                    long_tot += 1
                    if err < 0.5:
                        long_ok += 1
    if not abs_errs:
        return {}
    ea = np.asarray(abs_errs, dtype=np.float64)
    return {
        "n_pairs": int(ea.size),
        "mae_wraps": round(float(ea.mean()), 4),
        "p95_wraps": round(float(np.percentile(ea, 95)), 4),
        "within_050_pct": round(100.0 * float((ea < 0.5).mean()), 2),
        "within_025_pct": round(100.0 * float((ea <= 0.25).mean()), 2),
        "off_by_1_plus_pct": round(100.0 * float((ea >= 0.75).mean()), 2),
        "long_range_ge3_n": int(long_tot),
        "long_range_ge3_pct": round(100.0 * long_ok / max(long_tot, 1), 2) if long_tot else None,
    }


def compute_defect_auroc(
    cv: CrossingVolume,
    bf: BurgersField,
    gt_table: List[List[Tuple[np.ndarray, np.ndarray]]],
) -> Dict[str, Any]:
    """Compute AUROC of curlwind confidence & Burgers defect flags at catching bad edges."""
    y_true = []  # 1 = BAD edge (|true_dw - 1| >= 0.45), 0 = GOOD edge
    s_cw = []
    s_spac = []
    s_topo = []
    n_def_flag = 0
    n_def_tp = 0

    for iz in range(cv.slab.shape[0]):
        for it in range(cv.slab.shape[1]):
            gr, gw = gt_table[iz][it]
            if gr.size < 2:
                continue
            rp = cv.r_cross[iz][it]
            if rp.size < 2:
                continue
            w_gt_interp = interp1d(gr, gw, kind="linear", bounds_error=False, fill_value="extrapolate")
            for k in range(rp.size - 1):
                r0, r1 = float(rp[k]), float(rp[k + 1])
                if r0 < float(gr[0]) - 3.0 or r1 > float(gr[-1]) + 3.0:
                    continue
                dw_t = float(w_gt_interp(r1) - w_gt_interp(r0))
                is_bad = 1 if abs(dw_t - 1.0) >= 0.45 else 0
                y_true.append(is_bad)
                s_cw.append(1.0 - float(bf.edge_confidence[iz][it][k]))
                s_spac.append(1.0 - float(bf.edge_spacing_only[iz][it][k]))
                s_topo.append(1.0 - float(bf.edge_topology_only[iz][it][k]))
                flagged = bool(
                    bf.has_burgers_1step[iz][it][k]
                    or bf.has_burgers_multi[iz][it][k]
                    or bf.has_corner_defect[iz][it][k]
                    or bf.has_ct_ghost[iz][it][k]
                )
                if flagged:
                    n_def_flag += 1
                    if is_bad:
                        n_def_tp += 1

    def _auroc(labels: np.ndarray, scores: np.ndarray) -> Optional[float]:
        pos = labels == 1
        neg = labels == 0
        if not np.any(pos) or not np.any(neg):
            return None
        # Exact Mann-Whitney U with tie averaging
        order = np.argsort(scores)
        ranks = np.empty_like(order, dtype=np.float64)
        s_sorted = scores[order]
        i = 0
        n = len(scores)
        while i < n:
            j = i
            while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        u = ranks[pos].sum() - pos.sum() * (pos.sum() + 1) * 0.5
        return round(float(u / (pos.sum() * neg.sum())), 4)

    yt = np.asarray(y_true, dtype=np.int32)
    return {
        "n_edges": int(yt.size),
        "n_bad_edges": int(yt.sum()),
        "bad_rate_pct": round(100.0 * float(yt.mean()), 2) if yt.size else 0.0,
        "auroc_curlwind": _auroc(yt, np.asarray(s_cw)),
        "auroc_topology_only": _auroc(yt, np.asarray(s_topo)),
        "auroc_spacing_only": _auroc(yt, np.asarray(s_spac)),
        "burgers_flagged_edges": int(n_def_flag),
        "burgers_flagged_precision_pct": round(100.0 * n_def_tp / max(n_def_flag, 1), 2) if n_def_flag else None,
        "burgers_flagged_recall_pct": round(100.0 * n_def_tp / max(int(yt.sum()), 1), 2) if yt.sum() else None,
    }


def _rays_to_pairs(rays: List[CertifiedRay], max_delta: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    pa, pb, tg = [], [], []
    for r in rays:
        L = r.r_crossings.size
        st, ct = math.sin(r.theta), math.cos(r.theta)
        for i in range(L):
            for j in range(i + 1, min(L, i + max_delta + 1)):
                ri, rj = float(r.r_crossings[i]), float(r.r_crossings[j])
                pa.append([r.z, r.y0 + ri * st, r.x0 + ri * ct])
                pb.append([r.z, r.y0 + rj * st, r.x0 + rj * ct])
                tg.append(float(int(r.levels[j] - r.levels[i])))
    if not pa:
        return np.empty((0, 2, 3), np.float32), np.empty(0, np.float32)
    return np.stack([np.asarray(pa, np.float32), np.asarray(pb, np.float32)], axis=1), np.asarray(tg, np.float32)


def _count_burgers_stats(bf: BurgersField) -> Dict[str, int]:
    b1 = bm = cn = gh = tot = 0
    for iz in range(len(bf.has_burgers_1step)):
        for it in range(len(bf.has_burgers_1step[iz])):
            a1 = bf.has_burgers_1step[iz][it]
            am = bf.has_burgers_multi[iz][it]
            ac = bf.has_corner_defect[iz][it]
            ag = bf.has_ct_ghost[iz][it]
            b1 += int(a1.sum())
            bm += int(am.sum())
            cn += int(ac.sum())
            gh += int(ag.sum())
            tot += int(a1.size)
    return {
        "total_edges": tot,
        "burgers_1step": b1,
        "burgers_multi": bm,
        "corner_defects": cn,
        "ct_ghost_flagged": gh,
    }


def _run_region_ablation(
    name: str,
    slab: PolarSlab,
    modality: str,
    gt_table: Optional[List[List[Tuple[np.ndarray, np.ndarray]]]],
    umbilicus: Umbilicus,
    *,
    lasagna_cos_sign: float = 1.0,
    threshold: float = 0.75,
    spacing_threshold: float = 0.48,
    export_name: Optional[str] = None,
    coord_scale: float = 1.0,
    fit_eval: bool = True,
    sweep_thresholds: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    cv = extract_ray_crossings(slab, modality=modality, lasagna_cos_sign=lasagna_cos_sign)
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)
    runtime_s = time.monotonic() - t0

    modes = ["raw_1d_peaks", "spacing_gate_1d", "topology_only", "drop_whole_ray", "curlwind"]
    mode_results: Dict[str, Any] = {}
    rays_by_mode: Dict[str, List[CertifiedRay]] = {}
    for m in modes:
        rays = certify_and_split_rays(
            cv, bf, mode=m, threshold=threshold, spacing_threshold=spacing_threshold
        )
        rays_by_mode[m] = rays
        entry: Dict[str, Any] = {
            "n_rays": len(rays),
            "n_crossings": int(sum(r.r_crossings.size for r in rays)),
            "n_multihop_ge3": int(sum(1 for r in rays if r.r_crossings.size >= 3)),
            "median_crossings_per_ray": float(np.median([r.r_crossings.size for r in rays])) if rays else 0.0,
        }
        if gt_table is not None:
            entry.update(score_rays_against_gt(rays, gt_table))
        mode_results[m] = entry

    if gt_table is not None and slab.las_grad_mag is not None:
        gm_res = score_grad_mag_integral(slab, rays_by_mode["raw_1d_peaks"], gt_table)
        if gm_res:
            mode_results["grad_mag_integral"] = gm_res

    defect_stats = _count_burgers_stats(bf)
    out: Dict[str, Any] = {
        "name": name,
        "modality": modality,
        "slab_shape": list(slab.shape),
        "runtime_s": round(runtime_s, 3),
        "rays_per_sec": round((slab.shape[0] * slab.shape[1]) / max(runtime_s, 1e-6), 1),
        "threshold": threshold,
        "burgers_stats": defect_stats,
        "modes": mode_results,
    }

    if gt_table is not None:
        out["defect_detection"] = compute_defect_auroc(cv, bf, gt_table)

        if sweep_thresholds:
            sweep = []
            for th in (0.40, 0.55, 0.65, 0.75, 0.85, 0.92):
                rr = certify_and_split_rays(cv, bf, mode="curlwind", threshold=th)
                sc = score_rays_against_gt(rr, gt_table)
                sweep.append({
                    "threshold": th,
                    "n_pairs": sc["n_pairs"],
                    "exact_int_pct": sc["exact_int_pct"],
                    "within_050_pct": sc["within_050_pct"],
                    "off_by_1_plus_pct": sc["off_by_1_plus_pct"],
                    "mae_wraps": sc["mae_wraps"],
                })
            out["threshold_sweep"] = sweep

        if fit_eval:
            gt_pts, gt_w = collect_gt_eval_points(gt_table, slab)
            if gt_pts.shape[0] >= 10:
                sp_raw, st_raw = build_same_winding_pairs(cv, bf, certified=False)
                sp_cert, st_cert = build_same_winding_pairs(cv, bf, threshold=threshold, certified=True)
                fit_specs = [
                    ("raw_1d_radial_only", "raw_1d_peaks", None, None),
                    ("raw_1d_plus_raw_same", "raw_1d_peaks", sp_raw, st_raw),
                    ("spacing_gate_1d_plus_raw_same", "spacing_gate_1d", sp_raw, st_raw),
                    ("curlwind_full", "curlwind", sp_cert, st_cert),
                ]
                fit_res = {}
                for label, fm, sp_p, st_p in fit_specs:
                    p_zyx, p_tgt = _rays_to_pairs(rays_by_mode[fm], max_delta=8)
                    if sp_p is not None and len(st_p) > 0 and len(p_tgt) > 0:
                        pts_all = np.concatenate([p_zyx, sp_p], axis=0)
                        tgt_all = np.concatenate([p_tgt, st_p], axis=0)
                        pw = np.concatenate([
                            np.full(len(p_tgt), 1.0 / len(p_tgt)),
                            np.full(len(st_p), 1.5 / len(st_p)),
                        ])
                    else:
                        pts_all, tgt_all, pw = p_zyx, p_tgt, None
                    mdl = fit_winding_field(
                        pts_all,
                        tgt_all,
                        umbilicus,
                        z_range=(float(slab.zs[0]), float(slab.zs[-1])),
                        theta_range=(float(slab.thetas[0]), float(slab.thetas[-1])),
                        r_range=(float(slab.rs[0]), float(slab.rs[-1])),
                        theta_wraps=slab.theta_wraps,
                        gz=5,
                        gt=24,
                        gr=16,
                        lam_smooth_t=0.03,
                        lam_smooth_z=0.03,
                        lam_smooth_r=0.03,
                        lam_mono_r=5.0,
                        max_iter=200,
                        pair_weights=pw,
                    )
                    ev = evaluate_winding_field(mdl, gt_pts, gt_w)
                    fit_res[label] = {
                        "n_rel_pairs": int(len(p_tgt)),
                        "n_same_pairs": int(0 if st_p is None else len(st_p)),
                        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()},
                    }
                out["downstream_winding_fit"] = fit_res

    if export_name:
        s_dir = STORE_DIR / export_name
        export_winding_inference_crossings(
            rays_by_mode["curlwind"],
            s_dir,
            coord_scale=coord_scale,
            extra_metadata={"benchmark": name, "modality": modality},
        )
        # Verify byte-for-byte with native contract checker
        def z_fn(z_arr):
            return umbilicus.center_yx(z_arr / coord_scale) * coord_scale

        ver = verify_winding_inference_store(s_dir, z_to_umbilicus_yx=z_fn)
        out["villa_store_verification"] = ver
        tracks = extract_same_winding_tracks(cv, bf, threshold=threshold, min_points=6)
        pcl_info = export_vc3d_point_collections(
            rays_by_mode["curlwind"],
            tracks,
            OUT_DIR / f"{export_name}_pcls.json",
            coord_scale=coord_scale,
        )
        out["same_winding_tracks_count"] = len(tracks)
        out["vc3d_pcls_export"] = pcl_info

    return out


# ---------------------------------------------------------------------------
# Scroll Benchmark Runners
# ---------------------------------------------------------------------------

def run_pherc0139() -> Dict[str, Any]:
    print("\n=== Benchmark 1: PHerc0139 (R2 pinch & R1 compressed) ===")
    ct_vol = S3ZarrVolume("PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0")
    m7_vol = S3ZarrVolume(
        "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
    )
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
    umb = load_transformed_umbilicus(PHERC0139_UMB_KEY, PHERC0139_TF_KEY)
    res: Dict[str, Any] = {}
    regions = [
        ("R2_pinch", np.arange(2848, 2912, 4, dtype=np.float64), -3.02, -2.05, 405.0, 625.0, 2560, 3260, 2176, 2720),
        ("R1_compressed", np.arange(5152, 5216, 4, dtype=np.float64), 1.14, 1.86, 595.0, 810.0, 3968, 4352, 2688, 3328),
    ]
    for rname, z_vals, th0, th1, r0, r1, y0, y1, x0, x1 in regions:
        z0, z1 = int(z_vals[0]) - 2, int(z_vals[-1]) + 3
        ct_box = ct_vol.read_box(z0, z1, y0, y1, x0, x1)
        m7_box = m7_vol.read_box(z0, z1, y0, y1, x0, x1).astype(np.float32) / 255.0

        slab = resample_to_polar(
            ct_box,
            (z0, y0, x0),
            umb,
            z_values=z_vals,
            theta_start=th0,
            theta_end=th1,
            dtheta=0.008,
            r_start=r0,
            r_end=r1,
            dr=0.5,
            m7_box=m7_box,
        )
        estimate_local_slopes(slab, source_field=slab.m7)
        gt = build_gt_ray_table(meshes, slab)

        out_m7 = _run_region_ablation(
            f"PHerc0139_{rname}_ct+m7",
            slab,
            "ct+m7",
            gt,
            umb,
            threshold=0.75,
            export_name=f"pherc0139_{rname.lower()}",
            coord_scale=1.0,
            fit_eval=True,
            sweep_thresholds=True,
        )
        print(f"  {rname} (ct+m7): raw={out_m7['modes']['raw_1d_peaks']['exact_int_pct']}% | "
              f"1d_spac={out_m7['modes']['spacing_gate_1d']['exact_int_pct']}% | "
              f"curlwind={out_m7['modes']['curlwind']['exact_int_pct']}% "
              f"(pairs={out_m7['modes']['curlwind']['n_pairs']}, auroc={out_m7['defect_detection']['auroc_curlwind']})")

        # CT-only ablation on exact same polar slab
        slab_ct = resample_to_polar(
            ct_box,
            (z0, y0, x0),
            umb,
            z_values=z_vals,
            theta_start=th0,
            theta_end=th1,
            dtheta=0.008,
            r_start=r0,
            r_end=r1,
            dr=0.5,
            m7_box=None,
        )
        estimate_local_slopes(slab_ct, source_field=slab_ct.ct)
        out_ct = _run_region_ablation(
            f"PHerc0139_{rname}_ct-only",
            slab_ct,
            "ct-only",
            gt,
            umb,
            threshold=0.65,
            fit_eval=False,
        )
        print(f"  {rname} (ct-only): raw={out_ct['modes']['raw_1d_peaks']['exact_int_pct']}% | "
              f"curlwind={out_ct['modes']['curlwind']['exact_int_pct']}% "
              f"(pairs={out_ct['modes']['curlwind']['n_pairs']})")

        res[f"{rname}_ct+m7"] = out_m7
        res[f"{rname}_ct-only"] = out_ct
    return res


def run_pherc1667() -> Dict[str, Any]:
    print("\n=== Benchmark 2: PHerc1667 (2.399 um L2, ct+lasagna, ZERO m7) ===")
    ct_vol = S3ZarrVolume("PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2")
    meshes = {
        w: load_tifxyz(f"PHerc1667/segments/{s}", coord_scale=0.25)
        for w, s in [
            (28, "20251208130119-w028_20251208130119156_flatboi/mesh/20251208130119-on-20251217075048-2.399um.tifxyz"),
            (29, "20251212185248-w029_20251212185248662_flatboi/mesh/20251212185248-on-20251217075048-2.399um.tifxyz"),
            (30, "20251220020000-w030_2025122002_flatboi/mesh/20251220020000-on-20251217075048-2.399um.tifxyz"),
            (31, "20251223230000-w031_2025122323_flatboi/mesh/20251223230000-on-20251217075048-2.399um.tifxyz"),
            (32, "20260105050000-w032_2026010505_flatboi/mesh/20260105050000-on-20251217075048-2.399um.tifxyz"),
            (33, "20260110010000-w033_2026011001_flatboi/mesh/20260110010000-on-20251217075048-2.399um.tifxyz"),
            (34, "20260115160000-w034_2026011516_flatboi/mesh/20260115160000-on-20251217075048-2.399um.tifxyz"),
            (35, "20260116230000-w035_2026011623_flatboi/mesh/20260116230000-on-20251217075048-2.399um.tifxyz"),
        ]
    }
    z_vals = np.arange(3984, 4018, 2, dtype=np.float64)
    z0, z1, y0, y1, x0, x1 = 3980, 4020, 2600, 2980, 1300, 1700
    ct_box = ct_vol.read_box(z0, z1, y0, y1, x0, x1)
    las = load_lasagna_slab(
        "PHerc1667/representations/predictions/lasagna/20251217075048-lasagna-20260419180421-L2/PHerc1667-20251217075048-lasagna-20260724.lasagna.json",
        ct_vol.shape, z0, z1, y0, y1, x0, x1,
    )
    # 100%-blind L5 CT pyramid mask centerline (PHerc1667 has no published umbilicus JSON)
    umb = estimate_umbilicus_from_pyramid(
        PHERC1667_PYRAMID_L5, float(z_vals[0]), float(z_vals[-1]), z_scale=8.0, xy_scale=8.0
    )

    slab = resample_to_polar(
        ct_box,
        (z0, y0, x0),
        umb,
        z_values=z_vals,
        theta_start=1.39,
        theta_end=1.74,
        dtheta=0.0055,
        r_start=860.0,
        r_end=1185.0,
        dr=0.5,
        lasagna=las,
    )
    estimate_local_slopes(slab, source_field=slab.las_cos)
    gt = build_gt_ray_table(meshes, slab, z_pad=20.0)

    out_las = _run_region_ablation(
        "PHerc1667_ct+lasagna",
        slab,
        "ct+lasagna",
        gt,
        umb,
        lasagna_cos_sign=1.0,
        threshold=0.75,
        spacing_threshold=0.45,
        export_name="pherc1667_lasagna",
        coord_scale=4.0,  # export back into 2.399 um base scale-0 voxel space!
        fit_eval=True,
        sweep_thresholds=True,
    )
    gm = out_las["modes"].get("grad_mag_integral", {})
    print(f"  ct+lasagna: raw={out_las['modes']['raw_1d_peaks']['within_050_pct']}% | "
          f"gm_int={gm.get('within_050_pct')}% | "
          f"1d_spac={out_las['modes']['spacing_gate_1d']['within_050_pct']}% | "
          f"curlwind={out_las['modes']['curlwind']['within_050_pct']}% "
          f"(exact_int={out_las['modes']['curlwind']['exact_int_pct']}%, "
          f"pairs={out_las['modes']['curlwind']['n_pairs']}, "
          f"auroc={out_las['defect_detection']['auroc_curlwind']})")
    return {"bottom_ct+lasagna": out_las}


def run_pherc0211() -> Dict[str, Any]:
    print("\n=== Benchmark 3: PHerc0211 (9.362 um, cross-modality ct+m7 vs ct+lasagna vs ct-only) ===")
    ct_vol = S3ZarrVolume("PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0")
    m7_vol = S3ZarrVolume(
        "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
    )
    umb = load_umbilicus(
        "PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json", scale=1.0
    )
    crop = load_tifxyz(
        "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz"
    )

    z0, z1, y0, y1, x0, x1 = 8352, 8400, 3260, 3560, 3360, 3800
    ct_box = ct_vol.read_box(z0, z1, y0, y1, x0, x1)
    m7_box = m7_vol.read_box(z0, z1, y0, y1, x0, x1).astype(np.float32) / 255.0
    las = load_lasagna_slab(
        "PHerc0211/representations/predictions/lasagna/20250821151803-lasagna-20260419180421/PHerc0211.lasagna.json",
        ct_vol.shape, z0, z1, y0, y1, x0, x1,
    )
    z_vals = np.arange(8356, 8396, 4, dtype=np.float64)
    # Top-right sector inside cached box centered on (3431, 3751)
    th0, th1 = -1.65, -0.95
    r0, r1 = 220.0, 440.0

    results: Dict[str, Any] = {}
    stores: Dict[str, List[CertifiedRay]] = {}
    for mod in ("ct+m7", "ct+lasagna", "ct-only"):
        slab = resample_to_polar(
            ct_box,
            (z0, y0, x0),
            umb,
            z_values=z_vals,
            theta_start=th0,
            theta_end=th1,
            dtheta=0.012,
            r_start=r0,
            r_end=r1,
            dr=0.5,
            m7_box=m7_box if mod == "ct+m7" else None,
            lasagna=las if mod == "ct+lasagna" else None,
        )
        guide = slab.m7 if mod == "ct+m7" else (slab.las_cos if mod == "ct+lasagna" else slab.ct)
        estimate_local_slopes(slab, source_field=guide)
        cv = extract_ray_crossings(slab, modality=mod, lasagna_cos_sign=1.0)
        bf = compute_burgers_field(cv, w_theta=3, w_z=2)
        th = 0.75 if mod in ("ct+m7", "ct+lasagna") else 0.65
        rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=th)
        tracks = extract_same_winding_tracks(cv, bf, threshold=th, min_points=6)
        stores[mod] = rays

        # Measure radial deviation of nearest certified same-winding track points to crop1711
        crop_s = crop.valid & (crop.z >= z0 + 2) & (crop.z < z1 - 2) & (crop.y >= y0) & (crop.y < y1) & (crop.x >= x0) & (crop.x < x1)
        track_dev_vx = None
        if crop_s.sum() > 10 and tracks:
            cz, cy, cx = crop.z[crop_s], crop.y[crop_s], crop.x[crop_s]
            c_pts = np.stack([cz, cy, cx], axis=1)
            devs = []
            for tr in tracks[:50]:
                # Nearest crop point in z,y,x
                dmat = np.linalg.norm(tr.points_zyx[:, None, :] - c_pts[None, :, :], axis=-1)
                md = dmat.min(axis=1)
                close = md[md <= 10.0]
                if close.size >= 3:
                    devs.append(float(np.median(close)))
            if devs:
                track_dev_vx = round(float(np.median(devs)), 3)

        bstats = _count_burgers_stats(bf)
        zero_curl_pct = round(
            100.0 * (1.0 - (bstats["burgers_1step"] + bstats["burgers_multi"]) / max(bstats["total_edges"], 1)),
            2,
        )
        results[mod] = {
            "n_rays": len(rays),
            "n_crossings": int(sum(r.r_crossings.size for r in rays)),
            "zero_curl_edge_pct": zero_curl_pct,
            "burgers_stats": bstats,
            "n_same_winding_tracks": len(tracks),
            "crop1711_median_track_dist_vx": track_dev_vx,
        }
        print(f"  {mod}: rays={len(rays)}, crossings={results[mod]['n_crossings']}, zero_curl={zero_curl_pct}%, tracks={len(tracks)}")

    # Cross-modality consistency: on shared (iz, it) rays, compare adjacent spacing Δr between ct+m7 & ct+lasagna
    def _build_map(rays: List[CertifiedRay]):
        m = {}
        for r in rays:
            m.setdefault((r.iz, r.it), []).append(r)
        return m

    m_m7 = _build_map(stores["ct+m7"])
    m_las = _build_map(stores["ct+lasagna"])
    agree_ok = agree_tot = 0
    for key in set(m_m7.keys()) & set(m_las.keys()):
        for r1 in m_m7[key]:
            for r2 in m_las[key]:
                # Match crossings within 4.0 vx
                matches = []
                for k1, v1 in enumerate(r1.r_crossings):
                    diffs = np.abs(r2.r_crossings - v1)
                    j = int(np.argmin(diffs))
                    if diffs[j] <= 4.0:
                        matches.append((int(r1.levels[k1]), int(r2.levels[j])))
                for a in range(len(matches)):
                    for b in range(a + 1, len(matches)):
                        agree_tot += 1
                        if (matches[b][0] - matches[a][0]) == (matches[b][1] - matches[a][1]):
                            agree_ok += 1
    results["cross_modality_m7_vs_lasagna"] = {
        "n_shared_pairs": agree_tot,
        "agreement_pct": round(100.0 * agree_ok / max(agree_tot, 1), 2) if agree_tot else None,
    }
    print(f"  cross-modality agreement (ct+m7 vs ct+lasagna): "
          f"{results['cross_modality_m7_vs_lasagna']['agreement_pct']}% ({agree_ok}/{agree_tot})")
    return results


def run_pherc0332() -> Dict[str, Any]:
    print("\n=== Benchmark 4: PHerc0332 (2.399 um L2, blind unannotated scroll, ct+m7) ===")
    ct_vol = S3ZarrVolume("PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2")
    m7_vol = S3ZarrVolume(
        "PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"
    )
    umb = load_umbilicus(
        "PHerc0332/representations/umbilicus/20251211183505-umbilicus-20260828110920.json", scale=0.25
    )
    z0, z1, y0, y1, x0, x1 = 4144, 4208, 2240, 2720, 2180, 2720
    ct_box = ct_vol.read_box(z0, z1, y0, y1, x0, x1)
    m7_box = m7_vol.read_box(z0, z1, y0, y1, x0, x1).astype(np.float32) / 255.0
    z_vals = np.arange(4152, 4200, 4, dtype=np.float64)

    # Bottom-right sector cached in sheetlock/data_cache (umb at (2006, 2094))
    slab = resample_to_polar(
        ct_box,
        (z0, y0, x0),
        umb,
        z_values=z_vals,
        theta_start=0.45,
        theta_end=1.15,
        dtheta=0.008,
        r_start=300.0,
        r_end=680.0,
        dr=0.5,
        m7_box=m7_box,
    )
    estimate_local_slopes(slab, source_field=slab.m7)
    out = _run_region_ablation(
        "PHerc0332_L2_blind_ct+m7",
        slab,
        "ct+m7",
        None,
        umb,
        threshold=0.75,
        export_name="pherc0332_l2_blind",
        coord_scale=4.0,  # scale-0 base coords
        fit_eval=False,
    )
    b = out["burgers_stats"]
    out["zero_curl_edge_pct"] = round(
        100.0 * (1.0 - (b["burgers_1step"] + b["burgers_multi"]) / max(b["total_edges"], 1)), 2
    )
    print(f"  PHerc0332 blind: rays={out['modes']['curlwind']['n_rays']}, "
          f"crossings={out['modes']['curlwind']['n_crossings']}, "
          f"zero_curl={out['zero_curl_edge_pct']}%, "
          f"throughput={out['rays_per_sec']} rays/s, "
          f"villa_valid={out['villa_store_verification']['valid']}")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "pherc0139": run_pherc0139(),
        "pherc1667": run_pherc1667(),
        "pherc0211": run_pherc0211(),
        "pherc0332": run_pherc0332(),
    }
    BENCH_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {BENCH_JSON}")


if __name__ == "__main__":
    main()
