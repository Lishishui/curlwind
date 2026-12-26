"""Multi-cue sheet-ridge score, local period estimation, and sub-voxel crossing extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .polar import PolarSlab, estimate_local_slopes


@dataclass
class CrossingVolume:
    """Extracted sub-voxel sheet crossings on every polar ray (iz, it)."""

    slab: PolarSlab
    modality: str                          # 'ct+m7', 'ct+lasagna', or 'ct-only'
    score: np.ndarray                      # float32 (Nz, Ntheta, Nr) normalized ridge score
    period_vx: np.ndarray                  # float32 (Nz, Ntheta, Nr) local sheet spacing (vx)
    # Ragged lists indexed by [iz][it]
    r_cross: List[List[np.ndarray]]        # float32 (M,) radial voxel coords (sub-voxel)
    peak_score: List[List[np.ndarray]]     # float32 (M,) ridge score at peak
    slope_theta: List[List[np.ndarray]]    # float32 (M,) dr/dtheta (vx / rad) at peak
    slope_z: List[List[np.ndarray]]        # float32 (M,) dr/dz (vx / vx) at peak
    cos_alpha: List[List[np.ndarray]]      # float32 (M,) tilt cosine at peak
    period_at_peak: List[List[np.ndarray]] # float32 (M,) expected radial period (vx)
    valley_depth: List[List[np.ndarray]]   # float32 (max(M-1,0),) min(p_k,p_{k+1}) - trough
    spacing_ratio: List[List[np.ndarray]]  # float32 (max(M-1,0),) (dr*cos_alpha)/d_local


def _local_radial_zscore(arr: np.ndarray, window_vx: float, dr: float) -> np.ndarray:
    """Band-pass radial z-score removing low-frequency CT shading/haze."""
    s_hi = gaussian_filter1d(arr.astype(np.float32), sigma=max(0.6, 0.8 / dr), axis=2, mode="nearest")
    w = max(7, int(round(window_vx / dr)) | 1)
    mu = uniform_filter1d(s_hi, size=w, axis=2, mode="nearest")
    mu2 = uniform_filter1d(s_hi * s_hi, size=w, axis=2, mode="nearest")
    var = np.maximum(mu2 - mu * mu, 0.0)
    std = np.sqrt(var) + 1e-3
    # Suppress empty air regions with tiny variance
    bg_floor = np.percentile(std, 20) * 0.5 + 1e-3
    z = (s_hi - mu) / np.maximum(std, bg_floor)
    return np.clip(z, -2.5, 2.5).astype(np.float32)


def _smooth_along_tangent(
    arr: np.ndarray,
    slope_theta_rad: np.ndarray,
    dtheta: float,
    dr: float,
    weight_side: float = 0.2,
    wrap_theta: bool = False,
) -> np.ndarray:
    """Gentle 3-tap tangential smoothing along the local sheet slope."""
    Nz, Nt, Nr = arr.shape
    if Nt < 3 or weight_side <= 0.0:
        return arr
    r_idx = np.arange(Nr, dtype=np.float32)[None, None, :]
    step_r = (slope_theta_rad * dtheta) / dr

    out = arr.copy()
    acc_w = np.ones_like(arr)
    for shift in (-1, 1):
        # Value at neighbor it+shift evaluated at r + shift*step_r
        shifted_arr = np.roll(arr, -shift, axis=1)
        if not wrap_theta:
            valid_t = np.ones((1, Nt, 1), dtype=np.float32)
            if shift == -1:
                valid_t[:, 0, :] = 0.0
            else:
                valid_t[:, -1, :] = 0.0
        else:
            valid_t = 1.0
        r_src = np.clip(r_idx + shift * step_r, 0.0, Nr - 1.001)
        i0 = r_src.astype(np.int32)
        frac = r_src - i0
        v0 = np.take_along_axis(shifted_arr, i0, axis=2)
        v1 = np.take_along_axis(shifted_arr, np.minimum(i0 + 1, Nr - 1), axis=2)
        interp = v0 * (1.0 - frac) + v1 * frac
        w = weight_side * valid_t
        out += w * interp
        acc_w += w
    return (out / acc_w).astype(np.float32)


def build_sheet_score(
    slab: PolarSlab,
    modality: str = "auto",
    *,
    lasagna_cos_sign: float = 1.0,
    ct_window_vx: float = 18.0,
) -> Tuple[np.ndarray, str]:
    """Build normalized sheet-ridge score S(z, theta, r) roughly in [-1, 1] (peaks > 0.3)."""
    if modality == "auto":
        if slab.m7 is not None:
            modality = "ct+m7"
        elif slab.las_cos is not None:
            modality = "ct+lasagna"
        else:
            modality = "ct-only"

    ct_z = _local_radial_zscore(slab.ct, window_vx=ct_window_vx, dr=slab.dr)
    # Map CT z-score to roughly [0, 1] with smooth tanh compression
    ct_pos = 0.5 + 0.5 * np.tanh(ct_z * 0.9)

    # Ensure slopes exist using the strongest clean guide field
    if slab.slope_theta_rad is None:
        guide = slab.m7 if (modality == "ct+m7" and slab.m7 is not None) else (
            lasagna_cos_sign * slab.las_cos if (modality == "ct+lasagna" and slab.las_cos is not None) else slab.ct
        )
        estimate_local_slopes(slab, source_field=guide)

    assert slab.slope_theta_rad is not None

    if modality == "ct+m7":
        if slab.m7 is None:
            raise ValueError("modality='ct+m7' requires slab.m7")
        m7_s = gaussian_filter1d(slab.m7, sigma=max(0.5, 0.7 / slab.dr), axis=2, mode="nearest")
        m7_s = _smooth_along_tangent(
            m7_s, slab.slope_theta_rad, slab.dtheta, slab.dr, weight_side=0.18, wrap_theta=slab.theta_wraps
        )
        # Primarily m7 (recto-localized), lightly sharpened by CT ridge where m7 is weak
        raw = 0.82 * m7_s + 0.18 * (ct_pos * np.clip(0.35 + m7_s, 0.0, 1.0))
        score = np.clip(raw, 0.0, 1.0).astype(np.float32)
    elif modality == "ct+lasagna":
        if slab.las_cos is None or slab.las_cos_valid is None:
            raise ValueError("modality='ct+lasagna' requires slab.lasagna")
        c_raw = (lasagna_cos_sign * slab.las_cos).astype(np.float32)
        c_pos = np.clip(0.5 + 0.5 * c_raw, 0.0, 1.0)
        c_s = gaussian_filter1d(c_pos, sigma=max(0.5, 0.7 / slab.dr), axis=2, mode="nearest")
        # Wait: keep full cos range where valid, fallback gently to CT where invalid
        ct_s = _smooth_along_tangent(
            ct_pos, slab.slope_theta_rad, slab.dtheta, slab.dr, weight_side=0.22, wrap_theta=slab.theta_wraps
        )
        score = np.where(
            slab.las_cos_valid,
            0.78 * c_s + 0.22 * ct_s,
            0.0,
        ).astype(np.float32)
    elif modality == "ct-only":
        ct_s = _smooth_along_tangent(
            ct_z, slab.slope_theta_rad, slab.dtheta, slab.dr, weight_side=0.28, wrap_theta=slab.theta_wraps
        )
        ct_s = gaussian_filter1d(ct_s, sigma=max(0.6, 0.9 / slab.dr), axis=2, mode="nearest")
        # Mask empty background regions where raw CT is very low
        ct_bg = gaussian_filter1d(slab.ct, sigma=max(2.0, 8.0 / slab.dr), axis=2, mode="nearest")
        valid_tissue = np.clip((ct_bg - 25.0) / 35.0, 0.0, 1.0)
        score = (np.clip(0.5 + 0.5 * np.tanh(ct_s * 1.1), 0.0, 1.0) * valid_tissue).astype(np.float32)
    else:
        raise ValueError(f"Unknown modality: {modality!r}")

    return score, modality


def estimate_local_period(
    slab: PolarSlab,
    score: np.ndarray,
    *,
    modality: str,
    min_period_vx: float = 5.0,
    max_period_vx: float = 28.0,
) -> np.ndarray:
    """Estimate expected perpendicular sheet spacing d_local (in voxels) everywhere."""
    Nz, Nt, Nr = slab.shape
    dr = slab.dr

    # Estimate a robust global median spacing via radial autocorrelation of score
    lag_lo = max(2, int(round(min_period_vx / dr)))
    lag_hi = min(Nr // 2 - 1, int(round(max_period_vx / dr)))
    sig = score - score.mean(axis=2, keepdims=True)
    # Pool autocorrelation across all rays for stable global period fallback
    fft_len = 1 << int(np.ceil(np.log2(2 * Nr)))
    F = np.fft.rfft(sig, n=fft_len, axis=2)
    ac = np.fft.irfft(F * np.conj(F), n=fft_len, axis=2)[:, :, : lag_hi + 1]
    ac_global = ac.mean(axis=(0, 1))
    if lag_hi > lag_lo:
        best_lag = lag_lo + int(np.argmax(ac_global[lag_lo : lag_hi + 1]))
        global_period = float(best_lag * dr)
    else:
        global_period = 12.0

    period = np.full((Nz, Nt, Nr), global_period, dtype=np.float32)

    if modality == "ct+lasagna" and slab.las_grad_mag is not None and slab.las_grad_valid is not None:
        # grad_mag is windings/voxel along normal; expected normal period = 1 / grad_mag
        # We store PERPENDICULAR period (already tilt-free), so compare against dr * cos_alpha
        gm = slab.las_grad_mag
        ok = slab.las_grad_valid & (gm > (1.0 / max_period_vx)) & (gm < (1.0 / min_period_vx))
        p_las = np.where(ok, 1.0 / np.maximum(gm, 1e-4), global_period).astype(np.float32)
        p_las = np.clip(p_las, min_period_vx, max_period_vx)
        # Mild radial smoothing to avoid voxel noise in 1/grad_mag
        period = uniform_filter1d(p_las, size=max(5, int(round(10.0 / dr)) | 1), axis=2, mode="nearest")
    else:
        # Coarse block autocorrelation over (iz, it) windows handles varying spacing gently
        if slab.cos_alpha is not None:
            # Estimate coarse median perpendicular spacing from peaks in each sector
            step_t = max(1, Nt // 6)
            for t0 in range(0, Nt, step_t):
                t1 = min(Nt, t0 + step_t)
                ac_sec = ac[:, t0:t1, :].mean(axis=(0, 1))
                if lag_hi > lag_lo and ac_sec[0] > 1e-6:
                    best = lag_lo + int(np.argmax(ac_sec[lag_lo : lag_hi + 1]))
                    if ac_sec[best] > 0.10 * ac_sec[0]:
                        p_sec = float(best * dr)
                        c_med = float(np.median(slab.cos_alpha[:, t0:t1, :]))
                        p_perp = float(np.clip(p_sec * max(c_med, 0.5), min_period_vx, max_period_vx))
                        period[:, t0:t1, :] = p_perp
        else:
            period[:] = global_period

    return period.astype(np.float32)


def _find_peaks_1d_subvoxel(
    y: np.ndarray,
    rs: np.ndarray,
    dr: float,
    period_local: np.ndarray,
    cos_alpha_1d: np.ndarray,
    *,
    min_height: float,
    min_sep_frac: float = 0.55,
    min_prominence: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find local maxima with adaptive radial separation and parabolic sub-voxel refinement."""
    n = y.size
    if n < 3:
        return np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.int32)

    # Strict-or-plateau local maxima
    is_max = (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] >= min_height)
    cand = np.nonzero(is_max)[0] + 1
    if cand.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.int32)

    # Quick local prominence filter against surrounding ~0.6*period window
    kept_idx = []
    for idx in cand:
        d_rad = float(period_local[idx] / max(float(cos_alpha_1d[idx]), 0.4))
        hw = max(2, int(round(0.55 * d_rad / dr)))
        lo = max(0, idx - hw)
        hi = min(n, idx + hw + 1)
        left_min = float(y[lo:idx].min()) if idx > lo else float(y[idx])
        right_min = float(y[idx + 1 : hi].min()) if idx + 1 < hi else float(y[idx])
        prom = float(y[idx]) - max(left_min, right_min)
        if prom >= min_prominence:
            kept_idx.append(int(idx))

    if not kept_idx:
        return np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.int32)

    # Greedy non-maximum suppression by descending peak height with adaptive separation
    order = sorted(kept_idx, key=lambda i: float(y[i]), reverse=True)
    selected: List[int] = []
    for i in order:
        d_rad_i = float(period_local[i] / max(float(cos_alpha_1d[i]), 0.4))
        too_close = False
        for j in selected:
            d_rad_j = float(period_local[j] / max(float(cos_alpha_1d[j]), 0.4))
            min_sep = min_sep_frac * 0.5 * (d_rad_i + d_rad_j)
            if abs(i - j) * dr < min_sep:
                too_close = True
                break
        if not too_close:
            selected.append(i)

    selected.sort()
    idx_arr = np.asarray(selected, dtype=np.int32)
    r_peaks = np.empty(idx_arr.size, dtype=np.float32)
    p_vals = y[idx_arr].astype(np.float32)
    for k, i in enumerate(selected):
        ym, y0, yp = float(y[i - 1]), float(y[i]), float(y[i + 1])
        denom = ym - 2.0 * y0 + yp
        if abs(denom) > 1e-6:
            offset = np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5)
        else:
            offset = 0.0
        r_peaks[k] = float(rs[i] + offset * dr)
    return r_peaks, p_vals, idx_arr


def extract_ray_crossings(
    slab: PolarSlab,
    *,
    modality: str = "auto",
    lasagna_cos_sign: float = 1.0,
    min_height: Optional[float] = None,
    min_prominence: Optional[float] = None,
    min_sep_frac: Optional[float] = None,
    min_period_vx: float = 5.0,
    max_period_vx: float = 28.0,
    ct_window_vx: float = 18.0,
) -> CrossingVolume:
    """Build score + period field and extract sub-voxel crossings along every polar ray."""
    score, mod = build_sheet_score(
        slab, modality=modality, lasagna_cos_sign=lasagna_cos_sign, ct_window_vx=ct_window_vx
    )
    assert slab.slope_theta_rad is not None
    assert slab.slope_z is not None
    assert slab.cos_alpha is not None

    period = estimate_local_period(
        slab, score, modality=mod, min_period_vx=min_period_vx, max_period_vx=max_period_vx
    )

    if min_height is None:
        min_height = 0.28 if mod == "ct+m7" else (0.58 if mod == "ct+lasagna" else 0.56)
    if min_prominence is None:
        min_prominence = 0.08 if mod == "ct+m7" else (0.12 if mod == "ct+lasagna" else 0.14)
    if min_sep_frac is None:
        # ct+m7 resolves tightly compressed wraps (e.g. PHerc0139 R1) at 0.40 * d;
        # keep 0.55 * d on ct+lasagna / ct-only to prevent double-counting thick ridges.
        min_sep_frac = 0.40 if mod == "ct+m7" else 0.55

    Nz, Nt, Nr = slab.shape
    r_cross: List[List[np.ndarray]] = []
    peak_score: List[List[np.ndarray]] = []
    slope_theta: List[List[np.ndarray]] = []
    slope_z: List[List[np.ndarray]] = []
    cos_alpha_l: List[List[np.ndarray]] = []
    period_l: List[List[np.ndarray]] = []
    valley_l: List[List[np.ndarray]] = []
    ratio_l: List[List[np.ndarray]] = []

    rs = slab.rs
    dr = slab.dr
    for iz in range(Nz):
        rz_c, rz_p, rz_st, rz_sz, rz_ca, rz_pd, rz_vl, rz_rt = [], [], [], [], [], [], [], []
        for it in range(Nt):
            y = score[iz, it]
            pd = period[iz, it]
            ca = slab.cos_alpha[iz, it]
            rp, pv, idx = _find_peaks_1d_subvoxel(
                y,
                rs,
                dr,
                pd,
                ca,
                min_height=min_height,
                min_sep_frac=min_sep_frac,
                min_prominence=min_prominence,
            )
            rz_c.append(rp)
            rz_p.append(pv)
            rz_st.append(slab.slope_theta_rad[iz, it, idx].astype(np.float32))
            rz_sz.append(slab.slope_z[iz, it, idx].astype(np.float32))
            rz_ca.append(ca[idx].astype(np.float32))
            rz_pd.append(pd[idx].astype(np.float32))

            m = idx.size
            if m >= 2:
                valleys = np.empty(m - 1, dtype=np.float32)
                ratios = np.empty(m - 1, dtype=np.float32)
                for k in range(m - 1):
                    i0, i1 = int(idx[k]), int(idx[k + 1])
                    trough = float(y[i0 : i1 + 1].min())
                    valleys[k] = float(min(pv[k], pv[k + 1]) - trough)
                    mid_ca = 0.5 * (float(ca[i0]) + float(ca[i1]))
                    mid_pd = max(0.5 * (float(pd[i0]) + float(pd[i1])), 1e-3)
                    ratios[k] = float((rp[k + 1] - rp[k]) * mid_ca / mid_pd)
                rz_vl.append(valleys)
                rz_rt.append(ratios)
            else:
                rz_vl.append(np.empty(0, np.float32))
                rz_rt.append(np.empty(0, np.float32))
        r_cross.append(rz_c)
        peak_score.append(rz_p)
        slope_theta.append(rz_st)
        slope_z.append(rz_sz)
        cos_alpha_l.append(rz_ca)
        period_l.append(rz_pd)
        valley_l.append(rz_vl)
        ratio_l.append(rz_rt)

    return CrossingVolume(
        slab=slab,
        modality=mod,
        score=score,
        period_vx=period,
        r_cross=r_cross,
        peak_score=peak_score,
        slope_theta=slope_theta,
        slope_z=slope_z,
        cos_alpha=cos_alpha_l,
        period_at_peak=period_l,
        valley_depth=valley_l,
        spacing_ratio=ratio_l,
    )
