"""2D/3D discrete Burgers-vector loop-closure topology engine for relative-winding rays.

Core idea:
  1. Match crossings between adjacent polar rays (both theta and z neighbors) using
     exact order-preserving Needleman-Wunsch monotone DP with slope prediction and
     midpoint ridge-bridge continuity checks.
  2. For every elementary radial edge e = (iz, it, k -> k+1), compute discrete
     plaquette Burgers vectors across immediate (1-step) and multi-step chains:
         B = (j2 - j1) - 1
     where B = 0 means curl-free loop closure and B != 0 pinpoints a sheet merger,
     compressed dropout, or split-sheet double-count WITHOUT ground truth.
  3. Check 3D (theta, z) corner commutativity on 4-ray squares to catch sheet jumps.
  4. Score each radial edge and split rays cleanly at defects (or emit baseline
     variants: raw_1d_peaks, spacing_gate_1d, drop_whole_ray) for fair ablation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .detector import CrossingVolume, _local_radial_zscore


@dataclass
class CertifiedRay:
    """Contiguous certified sub-ray with strictly ascending relative crossing levels."""

    iz: int
    it: int
    z: float
    y0: float
    x0: float
    theta: float
    r_crossings: np.ndarray        # float32 (L,) radial coords in target volume voxels
    levels: np.ndarray             # int16 (L,) 0, 1, ..., L-1
    orig_indices: np.ndarray       # int32 (L,) indices into CrossingVolume ray
    edge_confidences: np.ndarray   # float32 (L-1,) confidence per adjacent interval


@dataclass
class SameWindingTrack:
    """Zero-curl same-winding tangential chain (delta_w = 0)."""

    track_id: int
    points_zyx: np.ndarray         # float32 (K, 3)
    iz_indices: np.ndarray         # int32 (K,)
    it_indices: np.ndarray         # int32 (K,)
    min_confidence: float


@dataclass
class BurgersField:
    """Per-edge topological diagnostics matching CrossingVolume ragged layout."""

    # Forward matches: match_t_fwd[iz][it][k] = j on ray (iz, (it+1)%Nt) or -1
    match_t_fwd: List[List[np.ndarray]]
    match_t_bwd: List[List[np.ndarray]]
    match_z_fwd: List[List[np.ndarray]]
    match_z_bwd: List[List[np.ndarray]]
    # Per-edge arrays (length max(M-1, 0))
    has_burgers_1step: List[List[np.ndarray]]   # bool: any 1-step neighbor has |B| > 0
    has_burgers_multi: List[List[np.ndarray]]   # bool: any multi-step chain has |B| > 0
    has_corner_defect: List[List[np.ndarray]]   # bool: 3D (theta, z) square non-commutative
    has_ct_ghost: List[List[np.ndarray]]        # bool: peak-referenced CT interior ghost sheet
    max_abs_burgers: List[List[np.ndarray]]     # int16
    closed_frac: List[List[np.ndarray]]         # float32 in [0, 1]
    open_frac: List[List[np.ndarray]]           # float32 in [0, 1]
    multi_closed_steps: List[List[np.ndarray]]  # int16 count of verified multi-step closures
    edge_confidence: List[List[np.ndarray]]     # float32 calibrated [0, 1]
    edge_topology_only: List[List[np.ndarray]]  # float32 pure closure score (no spacing)
    edge_spacing_only: List[List[np.ndarray]]   # float32 pure 1D spacing+valley score


@dataclass
class TopologyResult:
    """Complete curlwind output for a CrossingVolume."""

    crossings: CrossingVolume
    burgers: BurgersField
    certified_rays: List[CertifiedRay]
    same_winding_tracks: List[SameWindingTrack] = field(default_factory=list)
    params: Dict[str, float] = field(default_factory=dict)


def _sample_bridge_min(
    score_u: np.ndarray,
    score_v: np.ndarray,
    r_start: float,
    dr: float,
    ru: float,
    rv: float,
    n_pts: int = 5,
) -> float:
    """Minimum ridge score along interior points connecting (u, ru) -> (v, rv)."""
    nr = score_u.size
    min_val = 1e9
    for s in range(1, n_pts + 1):
        alpha = s / (n_pts + 1)
        r = (1.0 - alpha) * ru + alpha * rv
        fidx = np.clip((r - r_start) / dr, 0.0, nr - 1.001)
        i0 = int(fidx)
        frac = fidx - i0
        vu = (1.0 - frac) * float(score_u[i0]) + frac * float(score_u[i0 + 1])
        vv = (1.0 - frac) * float(score_v[i0]) + frac * float(score_v[i0 + 1])
        val = (1.0 - alpha) * vu + alpha * vv
        if val < min_val:
            min_val = val
    return min_val


def _dp_monotone_match(
    ru: np.ndarray,
    rv: np.ndarray,
    pu: np.ndarray,
    pv: np.ndarray,
    su: np.ndarray,
    sv: np.ndarray,
    du: np.ndarray,
    dv: np.ndarray,
    score_u: np.ndarray,
    score_v: np.ndarray,
    r_start: float,
    dr: float,
    delta_coord: float,
    *,
    max_match_frac: float = 0.38,
    min_bridge: float = 0.18,
    bridge_weight: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Needleman-Wunsch order-preserving 1-to-1 matching between two rays.

    Returns (fwd[len(ru)] mapping u->v or -1, bwd[len(rv)] mapping v->u or -1).
    """
    mu = ru.size
    mv = rv.size
    fwd = np.full(mu, -1, dtype=np.int32)
    bwd = np.full(mv, -1, dtype=np.int32)
    if mu == 0 or mv == 0:
        return fwd, bwd

    # Score matrix (positive = eligible match; -inf = disallowed)
    dp = np.zeros((mu + 1, mv + 1), dtype=np.float32)
    choice = np.zeros((mu + 1, mv + 1), dtype=np.int8)  # 1=diag, 2=skip_u, 3=skip_v

    for i in range(mu):
        ri = float(ru[i])
        si = float(su[i])
        di = float(du[i])
        pi = float(pu[i])
        for j in range(mv):
            rj = float(rv[j])
            dj = float(dv[j])
            # Approximate local radial period accounting for midpoint slope
            d_loc = max(0.5 * (di + dj), 4.0)
            max_err = max(max_match_frac * d_loc, 2.2)
            r_pred = ri + 0.5 * (si + float(sv[j])) * delta_coord
            err = abs(rj - r_pred)

            best = dp[i, j + 1]
            ch = 2
            if dp[i + 1, j] > best:
                best = dp[i + 1, j]
                ch = 3

            if err <= max_err:
                bmin = _sample_bridge_min(score_u, score_v, r_start, dr, ri, rj, n_pts=3)
                if bmin >= min_bridge:
                    # Reward low residual error, strong endpoints, and continuous bridge
                    err_term = 1.0 - (err / max_err) ** 2
                    p_term = 0.5 * (pi + float(pv[j]))
                    match_gain = 1.0 + 0.9 * err_term + 0.3 * p_term + bridge_weight * bmin
                    cand = dp[i, j] + match_gain
                    if cand > best:
                        best = cand
                        ch = 1

            dp[i + 1, j + 1] = best
            choice[i + 1, j + 1] = ch

    # Backtrack
    i, j = mu, mv
    while i > 0 and j > 0:
        ch = choice[i, j]
        if ch == 1:
            fwd[i - 1] = j - 1
            bwd[j - 1] = i - 1
            i -= 1
            j -= 1
        elif ch == 2:
            i -= 1
        else:
            j -= 1
    return fwd, bwd


def match_adjacent_rays(
    cv: CrossingVolume,
    *,
    max_match_frac: float = 0.38,
    min_bridge: Optional[float] = None,
) -> Tuple[List[List[np.ndarray]], List[List[np.ndarray]], List[List[np.ndarray]], List[List[np.ndarray]]]:
    """Compute order-preserving monotone DP matches across all theta and z neighbors."""
    slab = cv.slab
    Nz, Nt, _ = slab.shape
    r_start = float(slab.rs[0])
    dr = slab.dr

    if min_bridge is None:
        min_bridge = 0.14 if cv.modality == "ct+m7" else (0.38 if cv.modality == "ct+lasagna" else 0.34)

    # Note: convert perpendicular period d_perp to radial period d_perp / cos_alpha
    def _rad_period(iz: int, it: int) -> np.ndarray:
        return cv.period_at_peak[iz][it] / np.maximum(cv.cos_alpha[iz][it], 0.4)

    mt_fwd = [[np.full(cv.r_cross[iz][it].size, -1, dtype=np.int32) for it in range(Nt)] for iz in range(Nz)]
    mt_bwd = [[np.full(cv.r_cross[iz][it].size, -1, dtype=np.int32) for it in range(Nt)] for iz in range(Nz)]
    mz_fwd = [[np.full(cv.r_cross[iz][it].size, -1, dtype=np.int32) for it in range(Nt)] for iz in range(Nz)]
    mz_bwd = [[np.full(cv.r_cross[iz][it].size, -1, dtype=np.int32) for it in range(Nt)] for iz in range(Nz)]

    rad_periods = [[_rad_period(iz, it) for it in range(Nt)] for iz in range(Nz)]

    # Theta-neighbor matches
    nt_pairs = Nt if slab.theta_wraps else (Nt - 1)
    for iz in range(Nz):
        for it in range(nt_pairs):
            it2 = (it + 1) % Nt
            fwd, bwd = _dp_monotone_match(
                cv.r_cross[iz][it],
                cv.r_cross[iz][it2],
                cv.peak_score[iz][it],
                cv.peak_score[iz][it2],
                cv.slope_theta[iz][it],
                cv.slope_theta[iz][it2],
                rad_periods[iz][it],
                rad_periods[iz][it2],
                cv.score[iz, it],
                cv.score[iz, it2],
                r_start,
                dr,
                slab.dtheta,
                max_match_frac=max_match_frac,
                min_bridge=min_bridge,
            )
            mt_fwd[iz][it] = fwd
            mt_bwd[iz][it2] = bwd

    # Z-neighbor matches
    for iz in range(Nz - 1):
        for it in range(Nt):
            fwd, bwd = _dp_monotone_match(
                cv.r_cross[iz][it],
                cv.r_cross[iz + 1][it],
                cv.peak_score[iz][it],
                cv.peak_score[iz + 1][it],
                cv.slope_z[iz][it],
                cv.slope_z[iz + 1][it],
                rad_periods[iz][it],
                rad_periods[iz + 1][it],
                cv.score[iz, it],
                cv.score[iz + 1, it],
                r_start,
                dr,
                slab.dz,
                max_match_frac=max_match_frac,
                min_bridge=min_bridge,
            )
            mz_fwd[iz][it] = fwd
            mz_bwd[iz + 1][it] = bwd

    return mt_fwd, mt_bwd, mz_fwd, mz_bwd


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -20.0, 20.0))
    return 1.0 / (1.0 + np.exp(-x))


def compute_burgers_field(
    cv: CrossingVolume,
    *,
    w_theta: int = 3,
    w_z: int = 2,
    max_match_frac: float = 0.38,
    min_bridge: Optional[float] = None,
    spacing_sigma: float = 0.38,
    matches: Optional[Tuple] = None,
    enable_ct_ghost_guard: bool = True,
    ct_ghost_z_thr: float = 1.05,
    ct_ghost_ct_frac: float = 0.90,
    ct_ghost_prim_max: float = 0.25,
) -> BurgersField:
    """Compute 1-step & multi-step Burgers vectors, 3D corner defects, CT ghost-sheet guard, and edge confidences."""
    slab = cv.slab
    Nz, Nt, Nr = slab.shape
    if matches is None:
        mt_fwd, mt_bwd, mz_fwd, mz_bwd = match_adjacent_rays(
            cv, max_match_frac=max_match_frac, min_bridge=min_bridge
        )
    else:
        mt_fwd, mt_bwd, mz_fwd, mz_bwd = matches

    # Precompute peak-referenced CT fields for interior ghost-sheet detection
    ct_z = None
    ct_s = None
    ct_floor = 0.0
    use_ghost = enable_ct_ghost_guard and cv.modality in ("ct+m7", "ct+lasagna")
    if use_ghost:
        ct_z = _local_radial_zscore(slab.ct, window_vx=18.0, dr=slab.dr)
        ct_s = gaussian_filter1d(slab.ct.astype(np.float32), sigma=1.2, axis=2, mode="nearest")
        rs0 = float(slab.rs[0])
        dr_v = float(slab.dr)
        peak_cts = []
        for iz_p in range(Nz):
            for it_p in range(Nt):
                rp_p = cv.r_cross[iz_p][it_p]
                if rp_p.size:
                    idxs = np.clip(np.rint((rp_p - rs0) / dr_v).astype(np.int32), 0, Nr - 1)
                    peak_cts.append(ct_s[iz_p, it_p, idxs])
        if peak_cts:
            sheet_ct_med = float(np.median(np.concatenate(peak_cts)))
        else:
            sheet_ct_med = 90.0
        ct_floor = float(ct_ghost_ct_frac) * max(sheet_ct_med, 25.0)

    has_b1 = []
    has_bm = []
    has_corner = []
    has_ghost_l = []
    max_abs_b = []
    closed_frac_l = []
    open_frac_l = []
    multi_steps_l = []
    conf_l = []
    topo_l = []
    spac_l = []

    def _walk_theta(iz: int, it: int, k: int, step_dir: int, max_steps: int) -> List[int]:
        """Follow matched crossings along theta; return list of indices (len <= max_steps)."""
        out = []
        cur_t = it
        cur_k = k
        for _ in range(max_steps):
            if step_dir > 0:
                if not slab.theta_wraps and cur_t + 1 >= Nt:
                    break
                nxt_k = int(mt_fwd[iz][cur_t][cur_k])
                cur_t = (cur_t + 1) % Nt
            else:
                if not slab.theta_wraps and cur_t - 1 < 0:
                    break
                nxt_k = int(mt_bwd[iz][cur_t][cur_k])
                cur_t = (cur_t - 1) % Nt
            if nxt_k < 0:
                break
            out.append(nxt_k)
            cur_k = nxt_k
        return out

    def _walk_z(iz: int, it: int, k: int, step_dir: int, max_steps: int) -> List[int]:
        out = []
        cur_z = iz
        cur_k = k
        for _ in range(max_steps):
            if step_dir > 0:
                if cur_z + 1 >= Nz:
                    break
                nxt_k = int(mz_fwd[cur_z][it][cur_k])
                cur_z += 1
            else:
                if cur_z - 1 < 0:
                    break
                nxt_k = int(mz_bwd[cur_z][it][cur_k])
                cur_z -= 1
            if nxt_k < 0:
                break
            out.append(nxt_k)
            cur_k = nxt_k
        return out

    # Modality-aware normalization baselines for ridge peak and valley depth
    valley_scale = 0.22 if cv.modality == "ct+m7" else (0.16 if cv.modality == "ct+lasagna" else 0.14)
    peak_lo = 0.35 if cv.modality == "ct+m7" else 0.56

    for iz in range(Nz):
        hb1_z, hbm_z, hcn_z, hgh_z, mb_z, cf_z, of_z, ms_z, co_z, tp_z, sp_z = (
            [], [], [], [], [], [], [], [], [], [], []
        )
        for it in range(Nt):
            m = cv.r_cross[iz][it].size
            ne = max(m - 1, 0)
            hb1 = np.zeros(ne, dtype=bool)
            hbm = np.zeros(ne, dtype=bool)
            hcn = np.zeros(ne, dtype=bool)
            hgh = np.zeros(ne, dtype=bool)
            mb = np.zeros(ne, dtype=np.int16)
            cf = np.zeros(ne, dtype=np.float32)
            of = np.zeros(ne, dtype=np.float32)
            ms = np.zeros(ne, dtype=np.int16)
            co = np.zeros(ne, dtype=np.float32)
            tp = np.zeros(ne, dtype=np.float32)
            sp = np.zeros(ne, dtype=np.float32)

            p_arr = cv.peak_score[iz][it]
            v_arr = cv.valley_depth[iz][it]
            r_arr = cv.spacing_ratio[iz][it]

            for k in range(ne):
                # 1-step and multi-step plaquettes along ±theta and ±z
                n_avail = 0
                n_closed_1 = 0
                n_open_1 = 0
                n_multi_ok = 0
                defect_1 = False
                defect_m = False
                worst_b = 0

                chains_a: List[Tuple[str, int, List[int]]] = []
                chains_b: List[Tuple[str, int, List[int]]] = []

                if slab.theta_wraps or it + 1 < Nt:
                    n_avail += 1
                    ca = _walk_theta(iz, it, k, +1, w_theta)
                    cb = _walk_theta(iz, it, k + 1, +1, w_theta)
                    chains_a.append(("t", +1, ca))
                    chains_b.append(("t", +1, cb))
                if slab.theta_wraps or it - 1 >= 0:
                    n_avail += 1
                    ca = _walk_theta(iz, it, k, -1, w_theta)
                    cb = _walk_theta(iz, it, k + 1, -1, w_theta)
                    chains_a.append(("t", -1, ca))
                    chains_b.append(("t", -1, cb))
                if iz + 1 < Nz:
                    n_avail += 1
                    ca = _walk_z(iz, it, k, +1, w_z)
                    cb = _walk_z(iz, it, k + 1, +1, w_z)
                    chains_a.append(("z", +1, ca))
                    chains_b.append(("z", +1, cb))
                if iz - 1 >= 0:
                    n_avail += 1
                    ca = _walk_z(iz, it, k, -1, w_z)
                    cb = _walk_z(iz, it, k + 1, -1, w_z)
                    chains_a.append(("z", -1, ca))
                    chains_b.append(("z", -1, cb))

                for (_, _, ca), (_, _, cb) in zip(chains_a, chains_b):
                    if ca and cb:
                        b1 = (cb[0] - ca[0]) - 1
                        if b1 == 0:
                            n_closed_1 += 1
                        else:
                            defect_1 = True
                            worst_b = max(worst_b, abs(b1))
                        # Multi-step check for m >= 2
                        for step_idx in range(1, min(len(ca), len(cb))):
                            bm = (cb[step_idx] - ca[step_idx]) - 1
                            if bm == 0:
                                n_multi_ok += 1
                            else:
                                defect_m = True
                                worst_b = max(worst_b, abs(bm))
                    else:
                        n_open_1 += 1

                # 3D (theta, z) corner commutativity on all 4 squares touching (iz, it)
                # Verify BOTH endpoints k and k+1 commute across adjacent squares
                corner_bad = False
                for dt in (-1, +1):
                    if not slab.theta_wraps and not (0 <= it + dt < Nt):
                        continue
                    it_n = (it + dt) % Nt
                    for dz_s in (-1, +1):
                        if not (0 <= iz + dz_s < Nz):
                            continue
                        iz_n = iz + dz_s
                        for node in (k, k + 1):
                            # Path 1: theta then z
                            kt = int(mt_fwd[iz][it][node] if dt > 0 else mt_bwd[iz][it][node])
                            ktz = (
                                int(mz_fwd[iz][it_n][kt] if dz_s > 0 else mz_bwd[iz][it_n][kt])
                                if kt >= 0
                                else -1
                            )
                            # Path 2: z then theta
                            kz = int(mz_fwd[iz][it][node] if dz_s > 0 else mz_bwd[iz][it][node])
                            kzt = (
                                int(mt_fwd[iz_n][it][kz] if dt > 0 else mt_bwd[iz_n][it][kz])
                                if kz >= 0
                                else -1
                            )
                            if ktz >= 0 and kzt >= 0 and ktz != kzt:
                                corner_bad = True
                                break
                        if corner_bad:
                            break
                    if corner_bad:
                        break

                hb1[k] = defect_1
                hbm[k] = defect_m
                hcn[k] = corner_bad
                mb[k] = worst_b
                cfrac = float(n_closed_1 / max(n_avail, 1))
                ofrac = float(n_open_1 / max(n_avail, 1))
                cf[k] = cfrac
                of[k] = ofrac
                ms[k] = n_multi_ok

                # Pure 1D physical spacing + trough quality score
                rho = float(r_arr[k])
                if rho > 1e-4:
                    log_err = np.log(rho)
                    s_spacing = float(np.exp(-0.5 * (log_err / spacing_sigma) ** 2))
                else:
                    s_spacing = 0.0
                s_valley = float(np.clip(v_arr[k] / valley_scale, 0.0, 1.0))
                s_peak = float(np.clip((min(p_arr[k], p_arr[k + 1]) - peak_lo) / (1.0 - peak_lo + 1e-4), 0.0, 1.0))
                # Hard-penalize extreme spacing ratios (< 0.58 or > 1.55)
                spac_score = s_spacing * (0.55 + 0.30 * s_valley + 0.15 * s_peak)
                if rho < 0.58 or rho > 1.55:
                    spac_score *= 0.25
                sp[k] = float(np.clip(spac_score, 0.0, 1.0))

                # Pure topological loop-closure score (zero spacing prior)
                multi_bonus = min(n_multi_ok / max(float(w_theta + w_z), 1.0), 1.0)
                if defect_1 or defect_m or corner_bad:
                    topo_score = 0.05
                else:
                    topo_score = 0.72 * cfrac + 0.28 * multi_bonus
                tp[k] = float(np.clip(topo_score, 0.0, 1.0))

                # Combined curlwind calibrated confidence (scale-invariant Burgers-first):
                # Never chop a 100%-closed zero-curl air gap; apply spacing guard only
                # when loop closure is incomplete and spacing ratio is extreme.
                ghost_bad = False
                if use_ghost and ct_z is not None and ct_s is not None:
                    r0_g = float(cv.r_cross[iz][it][k])
                    r1_g = float(cv.r_cross[iz][it][k + 1])
                    gap_g = r1_g - r0_g
                    d_rad_g = float(
                        0.5 * (cv.period_at_peak[iz][it][k] + cv.period_at_peak[iz][it][k + 1])
                        / max(0.5 * (cv.cos_alpha[iz][it][k] + cv.cos_alpha[iz][it][k + 1]), 0.4)
                    )
                    if gap_g >= 1.15 * d_rad_g:
                        margin_g = max(3.5, 0.25 * gap_g)
                        rs0 = float(slab.rs[0])
                        dr_v = float(slab.dr)
                        i0_g = int(np.ceil((r0_g + margin_g - rs0) / dr_v))
                        i1_g = int(np.floor((r1_g - margin_g - rs0) / dr_v))
                        if i1_g > i0_g + 1 and i0_g >= 0 and i1_g < Nr:
                            seg_z = ct_z[iz, it, i0_g : i1_g + 1]
                            j_rel = int(np.argmax(seg_z))
                            z_max = float(seg_z[j_rel])
                            idx_pk = i0_g + j_rel
                            raw_pk = float(ct_s[iz, it, idx_pk])
                            if cv.modality == "ct+m7" and slab.m7 is not None:
                                prim_val = float(slab.m7[iz, it, idx_pk])
                            elif cv.modality == "ct+lasagna" and slab.las_cos is not None:
                                prim_val = float(0.5 + 0.5 * slab.las_cos[iz, it, idx_pk])
                            else:
                                prim_val = 1.0
                            if z_max >= ct_ghost_z_thr and raw_pk >= ct_floor and prim_val <= ct_ghost_prim_max:
                                nb_ok = False
                                hw_n = int(round(2.5 / dr_v))
                                lo_n = max(0, idx_pk - hw_n)
                                hi_n = min(Nr, idx_pk + hw_n + 1)
                                for dt_n in (-1, 1):
                                    if not slab.theta_wraps and not (0 <= it + dt_n < Nt):
                                        continue
                                    it_n = (it + dt_n) % Nt
                                    if (
                                        float(ct_z[iz, it_n, lo_n:hi_n].max()) >= 0.75 * ct_ghost_z_thr
                                        and float(ct_s[iz, it_n, lo_n:hi_n].max()) >= 0.90 * ct_floor
                                    ):
                                        nb_ok = True
                                        break
                                if nb_ok:
                                    ghost_bad = True
                hgh[k] = ghost_bad

                if defect_1 or defect_m or corner_bad:
                    conf = 0.05
                else:
                    trough_peak = 0.65 * s_valley + 0.35 * s_peak
                    conf = topo_score * (0.85 + 0.15 * trough_peak)
                    if cfrac < 0.99 and (rho < 0.45 or rho > 2.4):
                        conf *= 0.60
                    if ghost_bad:
                        conf = min(conf, 0.15)
                co[k] = float(np.clip(conf, 0.0, 1.0))

            hb1_z.append(hb1)
            hbm_z.append(hbm)
            hcn_z.append(hcn)
            hgh_z.append(hgh)
            mb_z.append(mb)
            cf_z.append(cf)
            of_z.append(of)
            ms_z.append(ms)
            co_z.append(co)
            tp_z.append(tp)
            sp_z.append(sp)

        has_b1.append(hb1_z)
        has_bm.append(hbm_z)
        has_corner.append(hcn_z)
        has_ghost_l.append(hgh_z)
        max_abs_b.append(mb_z)
        closed_frac_l.append(cf_z)
        open_frac_l.append(of_z)
        multi_steps_l.append(ms_z)
        conf_l.append(co_z)
        topo_l.append(tp_z)
        spac_l.append(sp_z)

    return BurgersField(
        match_t_fwd=mt_fwd,
        match_t_bwd=mt_bwd,
        match_z_fwd=mz_fwd,
        match_z_bwd=mz_bwd,
        has_burgers_1step=has_b1,
        has_burgers_multi=has_bm,
        has_corner_defect=has_corner,
        has_ct_ghost=has_ghost_l,
        max_abs_burgers=max_abs_b,
        closed_frac=closed_frac_l,
        open_frac=open_frac_l,
        multi_closed_steps=multi_steps_l,
        edge_confidence=conf_l,
        edge_topology_only=topo_l,
        edge_spacing_only=spac_l,
    )


def certify_and_split_rays(
    cv: CrossingVolume,
    burgers: BurgersField,
    *,
    mode: str = "curlwind",
    threshold: float = 0.75,
    min_crossings: int = 2,
    spacing_threshold: float = 0.48,
) -> List[CertifiedRay]:
    """Emit certified sub-rays according to mode:

    - 'raw_1d_peaks': keep every detected ray intact (baseline 1).
    - 'spacing_gate_1d': split using only 1D spacing + valley score (ablation 2).
    - 'drop_whole_ray': reject any entire ray containing a Burgers defect (ablation 3).
    - 'topology_only': split using pure Burgers closure without spacing prior (ablation 4).
    - 'curlwind': full 2D/3D Burgers loop closure + spacing/valley + defect-guided splitting.
    """
    slab = cv.slab
    Nz, Nt, _ = slab.shape
    rays: List[CertifiedRay] = []

    for iz in range(Nz):
        z = float(slab.zs[iz])
        y0 = float(slab.cy[iz])
        x0 = float(slab.cx[iz])
        for it in range(Nt):
            rp = cv.r_cross[iz][it]
            m = rp.size
            if m < min_crossings:
                continue
            theta = float(slab.thetas[it])
            ec = burgers.edge_confidence[iz][it]
            et = burgers.edge_topology_only[iz][it]
            es = burgers.edge_spacing_only[iz][it]
            has_def = (
                burgers.has_burgers_1step[iz][it]
                | burgers.has_burgers_multi[iz][it]
                | burgers.has_corner_defect[iz][it]
            )
            has_gh = burgers.has_ct_ghost[iz][it]

            if mode == "raw_1d_peaks":
                keep_edge = np.ones(m - 1, dtype=bool)
                used_score = ec
            elif mode == "spacing_gate_1d":
                keep_edge = es >= spacing_threshold
                used_score = es
            elif mode == "topology_only":
                keep_edge = (~has_def) & (et >= threshold)
                used_score = et
            elif mode == "drop_whole_ray":
                if bool(has_def.any()) or bool(has_gh.any()) or bool((ec < threshold).any()):
                    continue
                keep_edge = np.ones(m - 1, dtype=bool)
                used_score = ec
            elif mode == "curlwind":
                keep_edge = (~has_def) & (~has_gh) & (ec >= threshold)
                used_score = ec
            else:
                raise ValueError(f"Unknown mode: {mode!r}")

            # Split into maximal contiguous runs of kept edges
            start = 0
            while start < m - 1:
                if not keep_edge[start]:
                    start += 1
                    continue
                end = start
                while end < m - 1 and keep_edge[end]:
                    end += 1
                # Run covers crossings [start .. end] inclusive
                length = end - start + 1
                if length >= min_crossings:
                    rays.append(
                        CertifiedRay(
                            iz=iz,
                            it=it,
                            z=z,
                            y0=y0,
                            x0=x0,
                            theta=theta,
                            r_crossings=rp[start : end + 1].astype(np.float32),
                            levels=np.arange(length, dtype=np.int16),
                            orig_indices=np.arange(start, end + 1, dtype=np.int32),
                            edge_confidences=used_score[start:end].astype(np.float32),
                        )
                    )
                start = end + 1
    return rays


def extract_same_winding_tracks(
    cv: CrossingVolume,
    burgers: BurgersField,
    *,
    threshold: float = 0.75,
    min_points: int = 5,
    max_tracks: int = 200,
) -> List[SameWindingTrack]:
    """Extract zero-curl same-winding tangential chains along theta (delta_w = 0)."""
    slab = cv.slab
    Nz, Nt, _ = slab.shape
    visited = [[np.zeros(cv.r_cross[iz][it].size, dtype=bool) for it in range(Nt)] for iz in range(Nz)]
    tracks: List[SameWindingTrack] = []

    def _node_clean(iz: int, it: int, k: int) -> Tuple[bool, float]:
        # Tangential Δw=0 chains depend only on topological loop closure (not radial CT-ghost gap flags).
        et = burgers.edge_topology_only[iz][it]
        if et.size == 0:
            return False, 0.0
        scores = []
        if k > 0:
            if (
                burgers.has_burgers_1step[iz][it][k - 1]
                or burgers.has_burgers_multi[iz][it][k - 1]
                or burgers.has_corner_defect[iz][it][k - 1]
            ):
                return False, 0.0
            scores.append(float(et[k - 1]))
        if k < et.size:
            if (
                burgers.has_burgers_1step[iz][it][k]
                or burgers.has_burgers_multi[iz][it][k]
                or burgers.has_corner_defect[iz][it][k]
            ):
                return False, 0.0
            scores.append(float(et[k]))
        c_min = min(scores)
        return (c_min >= threshold), c_min

    # Collect longest clean theta-chains per z slice
    raw_chains: List[SameWindingTrack] = []
    for iz in range(Nz):
        z = float(slab.zs[iz])
        y0 = float(slab.cy[iz])
        x0 = float(slab.cx[iz])
        for it in range(Nt):
            m = cv.r_cross[iz][it].size
            for k in range(m):
                if visited[iz][it][k]:
                    continue
                ok, c0 = _node_clean(iz, it, k)
                if not ok:
                    continue
                chain = [(it, k, c0)]
                visited[iz][it][k] = True
                # Walk forward along theta (no wrap duplication)
                cur_t, cur_k = it, k
                steps = 0
                while steps < Nt - 1:
                    if not slab.theta_wraps and cur_t + 1 >= Nt:
                        break
                    nxt_k = int(burgers.match_t_fwd[iz][cur_t][cur_k])
                    nxt_t = (cur_t + 1) % Nt
                    if nxt_k < 0 or visited[iz][nxt_t][nxt_k]:
                        break
                    ok_n, cn = _node_clean(iz, nxt_t, nxt_k)
                    if not ok_n:
                        break
                    visited[iz][nxt_t][nxt_k] = True
                    chain.append((nxt_t, nxt_k, cn))
                    cur_t, cur_k = nxt_t, nxt_k
                    steps += 1
                if len(chain) >= min_points:
                    pts = np.empty((len(chain), 3), dtype=np.float32)
                    its = np.empty(len(chain), dtype=np.int32)
                    c_min = 1.0
                    for idx_c, (t_i, k_i, c_i) in enumerate(chain):
                        r_v = float(cv.r_cross[iz][t_i][k_i])
                        th = float(slab.thetas[t_i])
                        pts[idx_c, 0] = z
                        pts[idx_c, 1] = y0 + r_v * np.sin(th)
                        pts[idx_c, 2] = x0 + r_v * np.cos(th)
                        its[idx_c] = t_i
                        if c_i < c_min:
                            c_min = c_i
                    raw_chains.append(
                        SameWindingTrack(
                            track_id=0,
                            points_zyx=pts,
                            iz_indices=np.full(len(chain), iz, dtype=np.int32),
                            it_indices=its,
                            min_confidence=float(c_min),
                        )
                    )

    raw_chains.sort(key=lambda tr: (-tr.points_zyx.shape[0], -tr.min_confidence))
    for i, tr in enumerate(raw_chains[:max_tracks]):
        tr.track_id = i
        tracks.append(tr)
    return tracks


def build_same_winding_pairs(
    cv: CrossingVolume,
    burgers: BurgersField,
    *,
    threshold: float = 0.75,
    certified: bool = True,
    theta_strides: Tuple[int, ...] = (1, 3, 6, 12),
    z_strides: Tuple[int, ...] = (1, 2, 4),
    z_core_range: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build multi-step same-winding pairs (delta_w = 0) along theta and z chains.

    Mirrors villa/spiral-fitting PCL strip supervision so global winding-field
    solvers eliminate the radial-only f(z, theta) phase nullspace. When
    ``z_core_range=(core0, core1)`` is passed (for streaming tiles), theta pairs
    are emitted only for ``core0 <= iz < core1`` and z pairs ``(z1 < z2)`` only
    when ``core0 <= z1 < core1`` (walking ``z2`` into the overlap so seams link
    with zero duplicate pairs).
    """
    slab = cv.slab
    Nz, Nt, _ = slab.shape
    c0, c1 = (0, Nz) if z_core_range is None else (int(z_core_range[0]), int(z_core_range[1]))
    pa: List[List[float]] = []
    pb: List[List[float]] = []

    def _pt(iz: int, it: int, rv: float) -> List[float]:
        a = float(slab.thetas[it])
        return [
            float(slab.zs[iz]),
            float(slab.cy[iz] + rv * np.sin(a)),
            float(slab.cx[iz] + rv * np.cos(a)),
        ]

    def _ok(iz: int, it: int, k: int) -> bool:
        if not certified:
            return True
        # Decouple tangential Δw=0 same-winding chains from inter-wrap radial CT ghost flags
        et = burgers.edge_topology_only[iz][it]
        if et.size == 0:
            return False
        cs = []
        if k > 0:
            if (
                burgers.has_burgers_1step[iz][it][k - 1]
                or burgers.has_burgers_multi[iz][it][k - 1]
                or burgers.has_corner_defect[iz][it][k - 1]
            ):
                return False
            cs.append(float(et[k - 1]))
        if k < et.size:
            if (
                burgers.has_burgers_1step[iz][it][k]
                or burgers.has_burgers_multi[iz][it][k]
                or burgers.has_corner_defect[iz][it][k]
            ):
                return False
            cs.append(float(et[k]))
        return min(cs) >= threshold

    # Walk maximal theta chains (with full-circle wrap when slab.theta_wraps is True)
    vis_t = [[np.zeros(cv.r_cross[iz][it].size, dtype=bool) for it in range(Nt)] for iz in range(Nz)]
    for iz in range(max(0, c0), min(Nz, c1)):
        for it in range(Nt):
            for k in range(cv.r_cross[iz][it].size):
                if vis_t[iz][it][k] or not _ok(iz, it, k):
                    continue
                chain = [(it, k)]
                vis_t[iz][it][k] = True
                # On full-circle rings, walk backward first so a chain starting at it=0
                # merges seamlessly across the Nt-1 -> 0 seam into one maximal contiguous arc.
                if slab.theta_wraps:
                    bt, bk = it, k
                    while len(chain) < Nt:
                        pk = int(burgers.match_t_bwd[iz][bt][bk])
                        prev_t = (bt - 1) % Nt
                        if pk < 0 or vis_t[iz][prev_t][pk] or not _ok(iz, prev_t, pk):
                            break
                        vis_t[iz][prev_t][pk] = True
                        chain.append((prev_t, pk))
                        bt, bk = prev_t, pk
                    chain.reverse()
                ct, ck = it, k
                while len(chain) < Nt:
                    if not slab.theta_wraps and ct + 1 >= Nt:
                        break
                    nk = int(burgers.match_t_fwd[iz][ct][ck])
                    nxt_t = (ct + 1) % Nt
                    if nk < 0 or vis_t[iz][nxt_t][nk] or not _ok(iz, nxt_t, nk):
                        break
                    vis_t[iz][nxt_t][nk] = True
                    chain.append((nxt_t, nk))
                    ct, ck = nxt_t, nk
                L = len(chain)
                if L >= 2:
                    for step in theta_strides:
                        stride_start = max(1, step // 2)
                        for a in range(0, L - step, stride_start):
                            t1, k1 = chain[a]
                            t2, k2 = chain[a + step]
                            pa.append(_pt(iz, t1, float(cv.r_cross[iz][t1][k1])))
                            pb.append(_pt(iz, t2, float(cv.r_cross[iz][t2][k2])))

    # Walk maximal z chains (emit pair only when z1 belongs to [c0, c1))
    vis_z = [[np.zeros(cv.r_cross[iz][it].size, dtype=bool) for it in range(Nt)] for iz in range(Nz)]
    for it in range(Nt):
        for iz in range(Nz):
            for k in range(cv.r_cross[iz][it].size):
                if vis_z[iz][it][k] or not _ok(iz, it, k):
                    continue
                chain = [(iz, k)]
                vis_z[iz][it][k] = True
                cz, ck = iz, k
                while cz + 1 < Nz:
                    nk = int(burgers.match_z_fwd[cz][it][ck])
                    if nk < 0 or vis_z[cz + 1][it][nk] or not _ok(cz + 1, it, nk):
                        break
                    vis_z[cz + 1][it][nk] = True
                    chain.append((cz + 1, nk))
                    cz += 1
                    ck = nk
                L = len(chain)
                if L >= 2:
                    for step in z_strides:
                        for a in range(0, L - step):
                            z1, k1 = chain[a]
                            if not (c0 <= z1 < c1):
                                continue
                            z2, k2 = chain[a + step]
                            pa.append(_pt(z1, it, float(cv.r_cross[z1][it][k1])))
                            pb.append(_pt(z2, it, float(cv.r_cross[z2][it][k2])))

    if not pa:
        return np.empty((0, 2, 3), dtype=np.float32), np.empty(0, dtype=np.float32)
    return (
        np.stack([np.asarray(pa, dtype=np.float32), np.asarray(pb, dtype=np.float32)], axis=1),
        np.zeros(len(pa), dtype=np.float32),
    )


def run_curlwind(
    cv: CrossingVolume,
    *,
    w_theta: int = 3,
    w_z: int = 2,
    max_match_frac: float = 0.38,
    min_bridge: Optional[float] = None,
    spacing_sigma: float = 0.38,
    threshold: float = 0.75,
    min_crossings: int = 2,
    include_same_winding: bool = True,
) -> TopologyResult:
    """Run full curlwind pipeline on a CrossingVolume."""
    burgers = compute_burgers_field(
        cv,
        w_theta=w_theta,
        w_z=w_z,
        max_match_frac=max_match_frac,
        min_bridge=min_bridge,
        spacing_sigma=spacing_sigma,
    )
    rays = certify_and_split_rays(
        cv, burgers, mode="curlwind", threshold=threshold, min_crossings=min_crossings
    )
    tracks = (
        extract_same_winding_tracks(cv, burgers, threshold=threshold)
        if include_same_winding
        else []
    )
    return TopologyResult(
        crossings=cv,
        burgers=burgers,
        certified_rays=rays,
        same_winding_tracks=tracks,
        params={
            "w_theta": float(w_theta),
            "w_z": float(w_z),
            "max_match_frac": float(max_match_frac),
            "spacing_sigma": float(spacing_sigma),
            "threshold": float(threshold),
            "min_crossings": float(min_crossings),
        },
    )
