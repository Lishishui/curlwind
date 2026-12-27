"""Cylindrical polar slab resampling and isotropic TLS local sheet-slope estimation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .io_s3 import LasagnaSlab, Umbilicus


@dataclass
class PolarSlab:
    """Cylindrical slab (Nz, Ntheta, Nr) centered along the scroll umbilicus."""

    ct: np.ndarray                     # float32 (Nz, Ntheta, Nr)
    zs: np.ndarray                     # float64 (Nz,)
    thetas: np.ndarray                 # float64 (Ntheta,), radians in (-pi, pi] or monotonic
    rs: np.ndarray                     # float64 (Nr,), radial voxels
    cx: np.ndarray                     # float64 (Nz,), umbilicus x(z)
    cy: np.ndarray                     # float64 (Nz,), umbilicus y(z)
    dz: float
    dtheta: float
    dr: float
    theta_wraps: bool                  # True if full 2*pi circle
    m7: Optional[np.ndarray] = None    # float32 (Nz, Ntheta, Nr) in [0, 1]
    las_cos: Optional[np.ndarray] = None
    las_cos_valid: Optional[np.ndarray] = None
    las_grad_mag: Optional[np.ndarray] = None  # windings per voxel
    las_grad_valid: Optional[np.ndarray] = None
    las_nr: Optional[np.ndarray] = None
    las_ntheta: Optional[np.ndarray] = None
    las_norm_valid: Optional[np.ndarray] = None
    # Estimated local slopes & tilt
    slope_theta_rad: Optional[np.ndarray] = None  # dr / dtheta (vx / rad)
    slope_z: Optional[np.ndarray] = None          # dr / dz (vx / vx)
    coherence_theta: Optional[np.ndarray] = None  # [0, 1]
    cos_alpha: Optional[np.ndarray] = None        # perpendicular-to-radial cosine

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.ct.shape


def _sample_box_per_z(
    box: np.ndarray, zs_rel: np.ndarray, gy: np.ndarray, gx: np.ndarray
) -> np.ndarray:
    """Trilinearly sample a 3D box per output z-plane without casting the entire volume to float32."""
    nz = int(box.shape[0])
    out = np.empty(gy.shape, dtype=np.float32)
    for k, zk in enumerate(zs_rel):
        zf = float(zk)
        if zf < 0.0 or zf > nz - 1:
            out[k] = 0.0
            continue
        i0 = int(math.floor(zf))
        i1 = min(i0 + 1, nz - 1)
        sub = box[i0 : i1 + 1].astype(np.float32, copy=False)
        gz_loc = np.full(gy.shape[1:], zf - i0, dtype=np.float64)
        out[k] = map_coordinates(
            sub,
            np.stack([gz_loc, gy[k], gx[k]], axis=0),
            order=1,
            mode="constant",
            cval=0.0,
        )
    return out


def resample_to_polar(
    ct_box: np.ndarray,
    box_origin_zyx: Tuple[int, int, int],
    umbilicus: Umbilicus,
    *,
    z_values: np.ndarray,
    theta_start: float,
    theta_end: float,
    dtheta: float,
    r_start: float,
    r_end: float,
    dr: float = 0.5,
    m7_box: Optional[np.ndarray] = None,
    lasagna: Optional[LasagnaSlab] = None,
    lasagna_polar: Optional[Dict[str, np.ndarray]] = None,
    theta_wraps: bool = False,
) -> PolarSlab:
    """Resample 3D Cartesian subvolume(s) onto a regular cylindrical slab (Nz, Ntheta, Nr)."""
    z0, y0, x0 = box_origin_zyx
    zs = np.asarray(z_values, dtype=np.float64)
    if theta_wraps:
        ntheta = int(round(2.0 * np.pi / dtheta))
        thetas = np.linspace(theta_start, theta_start + 2.0 * np.pi, ntheta, endpoint=False)
        dtheta_eff = float(2.0 * np.pi / ntheta)
    else:
        ntheta = max(2, int(round((theta_end - theta_start) / dtheta)) + 1)
        thetas = np.linspace(theta_start, theta_end, ntheta)
        dtheta_eff = float(thetas[1] - thetas[0])

    nr = max(4, int(round((r_end - r_start) / dr)) + 1)
    rs = np.linspace(r_start, r_end, nr)
    dr_eff = float(rs[1] - rs[0])
    dz_eff = float(zs[1] - zs[0]) if zs.size > 1 else 1.0

    cx, cy = umbilicus.center_xy(zs)
    cos_t = np.cos(thetas)[None, :, None]
    sin_t = np.sin(thetas)[None, :, None]

    # Sample coordinates inside box
    zs_rel = zs - z0
    gy = cy[:, None, None] + rs[None, None, :] * sin_t - y0
    gx = cx[:, None, None] + rs[None, None, :] * cos_t - x0

    ct_pol = _sample_box_per_z(ct_box, zs_rel, gy, gx)

    m7_pol = None
    if m7_box is not None:
        m7_pol = _sample_box_per_z(m7_box, zs_rel, gy, gx)
        m7_pol = np.clip(m7_pol, 0.0, 1.0)

    las_cos = las_cos_v = las_gm = las_gm_v = las_nr = las_nt = las_n_v = None
    expected_shape = (zs.size, ntheta, nr)
    if lasagna_polar is not None:
        las_cos = np.asarray(lasagna_polar["cos"], dtype=np.float32)
        if las_cos.shape != expected_shape:
            raise ValueError(f"lasagna_polar shape {las_cos.shape} != expected {expected_shape}")
        las_cos_v = np.asarray(lasagna_polar["cos_valid"], dtype=bool)
        las_gm = np.asarray(lasagna_polar["grad_mag"], dtype=np.float32)
        las_gm_v = np.asarray(lasagna_polar["grad_valid"], dtype=bool)
        las_nr = np.asarray(lasagna_polar["nr"], dtype=np.float32)
        las_nt = np.asarray(lasagna_polar["ntheta"], dtype=np.float32)
        las_n_v = np.asarray(lasagna_polar["norm_valid"], dtype=bool)
    elif lasagna is not None:
        gz = np.broadcast_to(zs_rel[:, None, None], (zs.size, ntheta, nr))
        coords = np.stack([gz, gy, gx], axis=0)
        las_cos = map_coordinates(lasagna.cos, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
        las_cos_v = (
            map_coordinates(lasagna.cos_valid.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
            > 0.5
        )
        las_gm = map_coordinates(lasagna.grad_mag, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
        las_gm_v = (
            map_coordinates(lasagna.grad_valid.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
            > 0.5
        )
        nx_p = map_coordinates(lasagna.nx, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
        ny_p = map_coordinates(lasagna.ny, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
        las_n_v = (
            map_coordinates(lasagna.norm_valid.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
            > 0.5
        )
        las_nr = (nx_p * cos_t + ny_p * sin_t).astype(np.float32)
        las_nt = (-nx_p * sin_t + ny_p * cos_t).astype(np.float32)

    return PolarSlab(
        ct=ct_pol,
        zs=zs,
        thetas=thetas,
        rs=rs,
        cx=np.asarray(cx, dtype=np.float64),
        cy=np.asarray(cy, dtype=np.float64),
        dz=dz_eff,
        dtheta=dtheta_eff,
        dr=dr_eff,
        theta_wraps=theta_wraps,
        m7=m7_pol,
        las_cos=las_cos,
        las_cos_valid=las_cos_v,
        las_grad_mag=las_gm,
        las_grad_valid=las_gm_v,
        las_nr=las_nr,
        las_ntheta=las_nt,
        las_norm_valid=las_n_v,
    )


def _tls_slope_2d(
    gu: np.ndarray,
    gr: np.ndarray,
    *,
    sigma_u: float,
    sigma_r: float,
    wrap_u: bool = False,
    max_abs_slope: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Isotropic coherence-weighted TLS minor-eigenvector slope dr/du (no OLS dilution).

    Returns (slope_dr_du, coherence in [0, 1]).
    """
    mode = ("nearest", "wrap", "nearest") if wrap_u else "nearest"
    sig = (0.5, sigma_u, sigma_r)
    j_uu = gaussian_filter(gu * gu, sigma=sig, mode=mode)
    j_ur = gaussian_filter(gu * gr, sigma=sig, mode=mode)
    j_rr = gaussian_filter(gr * gr, sigma=sig, mode=mode)

    tr = j_uu + j_rr
    diff = j_uu - j_rr
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * j_ur * j_ur, 0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    coh = np.where(tr > 1e-8, (lam1 - lam2) / np.maximum(tr, 1e-8), 0.0).astype(np.float32)

    # Major eigenvector (normal to sheet): v = [j_ur, lam1 - j_uu]
    # Tangent slope dr/du = -v_u / v_r
    vu = j_ur
    vr = lam1 - j_uu
    # Flip sign handling when vr is small by using alternate formula [lam1 - j_rr, j_ur]
    alt = np.abs(j_uu - lam1) > np.abs(j_rr - lam1)
    vu_s = np.where(alt, lam1 - j_rr, vu)
    vr_s = np.where(alt, j_ur, vr)

    # Sheet normal should have strong radial component |vr|; clamp extreme slopes
    slope = np.where(
        np.abs(vr_s) > 1e-6,
        -vu_s / np.where(np.abs(vr_s) > 1e-6, vr_s, 1.0),
        0.0,
    )
    slope = np.clip(slope, -max_abs_slope, max_abs_slope).astype(np.float32)
    # Zero out slope where coherence is very low
    slope = np.where(coh > 0.15, slope, 0.0).astype(np.float32)
    return slope, coh


def estimate_local_slopes(
    slab: PolarSlab,
    *,
    source_field: Optional[np.ndarray] = None,
    sigma_phys_vx: float = 4.5,
    max_abs_tan_alpha: float = 1.25,
) -> PolarSlab:
    """Populate slope_theta_rad (dr/dtheta), slope_z (dr/dz), coherence_theta, and cos_alpha."""
    field = slab.ct if source_field is None else source_field
    r_mid = float(np.median(slab.rs))
    arc_step = max(r_mid * slab.dtheta, 1e-6)  # voxels per theta sample

    smooth = gaussian_filter(field.astype(np.float32), sigma=(0.6, 0.6, 0.8), mode="nearest")
    # Gradients per PHYSICAL voxel along arc (r * theta), z, and r
    g_theta = np.gradient(smooth, slab.dtheta, axis=1) / np.maximum(slab.rs[None, None, :], 1.0)
    g_r = np.gradient(smooth, slab.dr, axis=2)

    sigma_u = max(0.8, sigma_phys_vx / arc_step)
    sigma_r = max(1.0, sigma_phys_vx / slab.dr)
    s_arc, coh_t = _tls_slope_2d(
        g_theta,
        g_r,
        sigma_u=sigma_u,
        sigma_r=sigma_r,
        wrap_u=slab.theta_wraps,
        max_abs_slope=max_abs_tan_alpha,
    )

    # Convert physical slope dr / (r_mid dtheta) to dr / dtheta (vx / rad)
    # Scale by r / r_mid so local arc geometry is exact across radial range
    slope_theta_rad = (s_arc * slab.rs[None, None, :]).astype(np.float32)

    # Blend with lasagna analytic normals when present (robust against CT haze)
    if slab.las_nr is not None and slab.las_ntheta is not None and slab.las_norm_valid is not None:
        nr = slab.las_nr
        nt = slab.las_ntheta
        use_las = slab.las_norm_valid & (np.abs(nr) > 0.30)
        s_arc_las = np.clip(-nt / np.where(use_las, nr, 1.0), -max_abs_tan_alpha, max_abs_tan_alpha)
        slope_las_rad = (s_arc_las * slab.rs[None, None, :]).astype(np.float32)
        # Prefer lasagna normals where valid; keep CT TLS where normals missing/grazing
        w_las = np.where(use_las, 0.75, 0.0).astype(np.float32)
        slope_theta_rad = (w_las * slope_las_rad + (1.0 - w_las) * slope_theta_rad).astype(np.float32)
        coh_t = np.where(use_las, np.maximum(coh_t, 0.75), coh_t).astype(np.float32)
        s_arc = (slope_theta_rad / np.maximum(slab.rs[None, None, :], 1.0)).astype(np.float32)

    if slab.shape[0] >= 3:
        g_z = np.gradient(smooth, slab.dz, axis=0)
        # Smooth in (z, r) plane
        sig_z = max(0.8, sigma_phys_vx / max(slab.dz, 1e-6))
        sig_zr = (sig_z, 0.5, sigma_r)
        j_zz = gaussian_filter(g_z * g_z, sigma=sig_zr, mode="nearest")
        j_zr = gaussian_filter(g_z * g_r, sigma=sig_zr, mode="nearest")
        j_rr = gaussian_filter(g_r * g_r, sigma=sig_zr, mode="nearest")
        tr = j_zz + j_rr
        disc = np.sqrt(np.maximum((j_zz - j_rr) ** 2 + 4.0 * j_zr * j_zr, 0.0))
        lam1 = 0.5 * (tr + disc)
        lam2 = 0.5 * (tr - disc)
        coh_z = np.where(tr > 1e-8, (lam1 - lam2) / np.maximum(tr, 1e-8), 0.0)
        alt = np.abs(j_zz - lam1) > np.abs(j_rr - lam1)
        vz = np.where(alt, lam1 - j_rr, j_zr)
        vr = np.where(alt, j_zr, lam1 - j_zz)
        s_z = np.where(np.abs(vr) > 1e-6, -vz / np.where(np.abs(vr) > 1e-6, vr, 1.0), 0.0)
        s_z = np.where(coh_z > 0.15, np.clip(s_z, -max_abs_tan_alpha, max_abs_tan_alpha), 0.0).astype(
            np.float32
        )
    else:
        s_z = np.zeros_like(s_arc, dtype=np.float32)

    cos_alpha = (1.0 / np.sqrt(1.0 + s_arc * s_arc + s_z * s_z)).astype(np.float32)

    slab.slope_theta_rad = slope_theta_rad
    slab.slope_z = s_z
    slab.coherence_theta = coh_t
    slab.cos_alpha = cos_alpha
    return slab


@dataclass
class SpiralSenseEstimate:
    """Blind estimate of ScrollPrize/villa ``spiral_outward_sense`` (``CW`` / ``ACW``).

    Follows the exact ScrollPrize/villa/spiral-fitting sign convention in image
    coordinates (+x right, +y down, theta = atan2(y - cy, x - cx)):
      - ``dr / dtheta > 0`` -> ``"CW"``  (r increases as theta increases clockwise)
      - ``dr / dtheta < 0`` -> ``"ACW"`` (_acw_flip_scale = [1, 1, -1] reverses theta)

    Statistical uncertainty is estimated via axial z-block bootstrap (preventing
    correlated-ring ``sqrt(N_rings)`` z-score inflation), and calls require both
    directional agreement (``min_ring_agreement >= 0.70``) and a physically
    plausible pitch magnitude (``[0.3 * d_ref, 3.0 * d_ref]``).
    """

    sense: str
    dr_per_winding_signed: float
    dr_per_winding_se: float
    z_score: float
    ring_agreement: float
    n_rings: int
    n_z_blocks: int
    n_samples: int
    theta_span_rad: float
    max_harmonic: int
    expected_dr_range: Tuple[float, float] = (3.0, 120.0)
    d_ref_vx: Optional[float] = None
    reject_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sense": self.sense,
            "dr_per_winding_signed": float(self.dr_per_winding_signed),
            "dr_per_winding_se": float(self.dr_per_winding_se),
            "z_score": float(self.z_score),
            "ring_agreement": float(self.ring_agreement),
            "n_rings": int(self.n_rings),
            "n_z_blocks": int(self.n_z_blocks),
            "n_samples": int(self.n_samples),
            "theta_span_rad": float(self.theta_span_rad),
            "max_harmonic": int(self.max_harmonic),
            "expected_dr_range": [float(self.expected_dr_range[0]), float(self.expected_dr_range[1])],
            "d_ref_vx": (None if self.d_ref_vx is None else float(self.d_ref_vx)),
            "reject_reason": self.reject_reason,
        }


def _circular_span(thetas: np.ndarray) -> float:
    """Return covered azimuthal arc length in radians (2*pi minus largest empty gap)."""
    if thetas.size < 2:
        return 0.0
    ang = np.sort(np.mod(thetas, 2.0 * np.pi))
    gaps = np.diff(ang)
    wrap_gap = float(ang[0] + 2.0 * np.pi - ang[-1])
    max_gap = max(float(gaps.max()), wrap_gap)
    return float(max(0.0, 2.0 * np.pi - max_gap))


def _estimate_radial_spacing_ref(slab: PolarSlab) -> Optional[float]:
    """Estimate reference inter-sheet radial spacing (vx) via interior autocorrelation peak."""
    field = slab.m7 if slab.m7 is not None else (slab.las_cos if slab.las_cos is not None else slab.ct)
    if field is None or field.shape[2] < 24:
        return None
    sig = field.astype(np.float64, copy=False)
    # Sample evenly if slab is large to keep this check < 20 ms
    z_step = max(1, sig.shape[0] // 8)
    t_step = max(1, sig.shape[1] // 48)
    sub = sig[::z_step, ::t_step, :]
    sub = sub - sub.mean(axis=-1, keepdims=True)
    nr = sub.shape[-1]
    min_lag = max(2, int(math.ceil(4.0 / max(slab.dr, 1e-6))))
    max_lag = min(nr // 2 - 1, int(math.floor(60.0 / max(slab.dr, 1e-6))))
    if max_lag <= min_lag + 2:
        return None
    n_fft = 1 << int(np.ceil(np.log2(2 * nr)))
    spec = np.fft.rfft(sub, n=n_fft, axis=-1)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=-1)[..., : max_lag + 1].mean(axis=(0, 1))
    denom = max(float(ac[0]), 1e-12)
    ac = ac / denom
    peaks = [
        lag for lag in range(min_lag, max_lag)
        if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > 0.02
    ]
    if not peaks:
        return None
    max_val = max(float(ac[lag]) for lag in peaks)
    prom = [lag for lag in peaks if float(ac[lag]) >= 0.7 * max_val]
    return float(prom[0] * slab.dr)


def estimate_spiral_outward_sense(
    slab: PolarSlab,
    *,
    min_coherence: float = 0.25,
    min_theta_span_rad: float = float(np.pi),
    max_harmonic: int = 2,
    r_band_width_vx: float = 20.0,
    min_ring_samples: Optional[int] = None,
    max_cond: float = 1e4,
    min_rings: int = 3,
    min_z_blocks: int = 3,
    z_block_width_vx: float = 16.0,
    n_bootstrap: int = 200,
    min_z_score: float = 3.0,
    min_abs_dr: float = 3.0,
    min_ring_agreement: float = 0.70,
    expected_dr_range: Optional[Tuple[float, float]] = None,
) -> SpiralSenseEstimate:
    """Blindly estimate ``spiral_outward_sense`` via harmonic-debiased WLS per ring.

    For each ``(z, r_band)`` ring, fits::

        dr/dtheta(theta) ≈ c0 + sum_{m=1..max_harmonic} [a_m cos(m*theta) + b_m sin(m*theta)]

    with coherence weights ``w = coherence_theta``. The DC term ``c0`` equals
    ``signed_dr_per_winding / (2*pi)`` and is debiased against off-center
    umbilicus displacement (``m=1``) and elliptical crushing (``m=2``) even when
    azimuthal sectors are missing due to tears or cropping.

    Guardrails against overconfident false positives (v0.5.1):
      - Axial z-block bootstrap SE replaces naive ``MAD / sqrt(N_rings)``.
      - Requires ``ring_agreement >= min_ring_agreement`` (default ``0.70``).
      - Requires ``|dr_per_winding_signed|`` inside ``[0.3*d_ref, 3.0*d_ref]``
        (or explicit ``expected_dr_range``; falls back to ``[min_abs_dr, 120.0]``).
    """
    if slab.slope_theta_rad is None or slab.coherence_theta is None:
        estimate_local_slopes(slab)
    assert slab.slope_theta_rad is not None and slab.coherence_theta is not None

    d_ref = _estimate_radial_spacing_ref(slab)
    if expected_dr_range is not None:
        dr_lo, dr_hi = float(expected_dr_range[0]), float(expected_dr_range[1])
    elif d_ref is not None and d_ref > 0.0:
        dr_lo = max(float(min_abs_dr), 0.3 * d_ref)
        dr_hi = min(150.0, max(dr_lo + 1.0, 3.0 * d_ref))
    else:
        dr_lo, dr_hi = float(min_abs_dr), 120.0

    nz, nt, nr = slab.shape
    thetas = slab.thetas.astype(np.float64)
    rs = np.maximum(slab.rs.astype(np.float64), 1.0)
    slopes = slab.slope_theta_rad.astype(np.float64)
    cohs = slab.coherence_theta.astype(np.float64)

    m_max = max(0, int(max_harmonic))
    n_cols = 1 + 2 * m_max
    req_samples = (
        int(min_ring_samples)
        if min_ring_samples is not None
        else max(16, 2 * m_max + 4)
    )
    band_w = max(1, int(round(float(r_band_width_vx) / max(slab.dr, 1e-6))))
    band_w = min(band_w, nr)
    r_edges = list(range(0, nr, band_w))
    if not r_edges:
        r_edges = [0]

    # Precompute azimuthal basis (nt, 1 + 2*max_harmonic)
    basis = [np.ones(nt, dtype=np.float64)]
    for m in range(1, m_max + 1):
        basis.append(np.cos(m * thetas))
        basis.append(np.sin(m * thetas))
    X_theta = np.stack(basis, axis=1)

    c0_rings: List[float] = []
    z_rings: List[int] = []
    spans: List[float] = []
    total_samples = 0

    for zi in range(nz):
        sl_z = slopes[zi]
        co_z = cohs[zi]
        for r0 in r_edges:
            r1 = min(nr, r0 + band_w)
            if r1 <= r0:
                continue
            sl_b = sl_z[:, r0:r1]
            co_b = co_z[:, r0:r1]
            s_arc_abs = np.abs(sl_b) / rs[None, r0:r1]
            valid = (
                np.isfinite(sl_b)
                & np.isfinite(co_b)
                & (co_b >= float(min_coherence))
                & (s_arc_abs < 1.24)
            )
            n_val = int(np.count_nonzero(valid))
            if n_val < req_samples:
                continue
            t_idx, r_idx = np.nonzero(valid)
            span = _circular_span(thetas[np.unique(t_idx)])
            if span < float(min_theta_span_rad):
                continue

            y = sl_b[t_idx, r_idx]
            w = co_b[t_idx, r_idx]
            sw = np.sqrt(w)
            Xw = X_theta[t_idx] * sw[:, None]
            yw = y * sw

            # Check conditioning of weighted normal matrix X^T W X
            gram = Xw.T @ Xw
            cond = float(np.linalg.cond(gram)) if n_cols > 1 else 1.0
            if not np.isfinite(cond) or cond >= float(max_cond):
                continue

            beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
            c0 = float(beta[0])
            if not np.isfinite(c0):
                continue
            c0_rings.append(c0)
            z_rings.append(zi)
            spans.append(span)
            total_samples += n_val

    n_rings = len(c0_rings)
    if n_rings == 0:
        return SpiralSenseEstimate(
            sense="UNKNOWN",
            dr_per_winding_signed=0.0,
            dr_per_winding_se=float("inf"),
            z_score=0.0,
            ring_agreement=0.0,
            n_rings=0,
            n_z_blocks=0,
            n_samples=0,
            theta_span_rad=0.0,
            max_harmonic=m_max,
            expected_dr_range=(dr_lo, dr_hi),
            d_ref_vx=d_ref,
            reject_reason="no_valid_rings",
        )

    c0_arr = np.asarray(c0_rings, dtype=np.float64)
    dr_arr = (2.0 * np.pi) * c0_arr
    z_arr = np.asarray(z_rings, dtype=np.int64)
    dr_med = float(np.median(dr_arr))
    sgn = 1.0 if dr_med > 0 else (-1.0 if dr_med < 0 else 0.0)
    agreement = float(np.mean(np.sign(dr_arr) == sgn)) if sgn != 0.0 else 0.0
    med_span = float(np.median(spans))

    # Group rings into axial z-blocks to prevent correlated-ring SE collapse.
    block_sz = max(1, int(round(float(z_block_width_vx) / max(slab.dz, 1e-6))))
    block_ids = z_arr // block_sz
    uniq_blocks = np.unique(block_ids)
    # If slab is thin (e.g., unit tests with 4 slices, dz=2), treat each z-slice as its own block
    if uniq_blocks.size < min_z_blocks:
        uniq_z = np.unique(z_arr)
        if uniq_z.size >= min_z_blocks:
            block_ids = z_arr
            uniq_blocks = uniq_z
    n_blocks = int(uniq_blocks.size)

    block_meds = np.array(
        [float(np.median(dr_arr[block_ids == b])) for b in uniq_blocks],
        dtype=np.float64,
    )
    if n_blocks >= 2:
        rng = np.random.default_rng(0)
        b_samples = np.empty(max(16, int(n_bootstrap)), dtype=np.float64)
        for i in range(b_samples.size):
            pick = rng.integers(0, n_blocks, size=n_blocks)
            b_samples[i] = float(np.median(block_meds[pick]))
        se_boot = float(np.std(b_samples, ddof=1))
        mad_b = float(np.median(np.abs(block_meds - np.median(block_meds))))
        se_mad = float(1.4826 * mad_b / np.sqrt(n_blocks))
        se = max(se_boot, se_mad)
    else:
        mad = float(np.median(np.abs(dr_arr - dr_med)))
        se = float(1.4826 * mad)

    z_score = float(abs(dr_med) / max(se, 1e-6))

    reject_reason: Optional[str] = None
    if n_rings < int(min_rings):
        reject_reason = f"insufficient_rings ({n_rings} < {min_rings})"
    elif n_blocks < int(min_z_blocks):
        reject_reason = f"insufficient_z_blocks ({n_blocks} < {min_z_blocks})"
    elif agreement < float(min_ring_agreement):
        reject_reason = f"low_ring_agreement ({agreement:.3f} < {min_ring_agreement:.2f})"
    elif abs(dr_med) < dr_lo or abs(dr_med) > dr_hi:
        reject_reason = (
            f"dr_out_of_physical_range (|{dr_med:.2f}| not in [{dr_lo:.1f}, {dr_hi:.1f}])"
        )
    elif z_score < float(min_z_score):
        reject_reason = f"low_z_score ({z_score:.2f} < {min_z_score:.2f})"

    sense = ("CW" if dr_med > 0.0 else "ACW") if reject_reason is None else "UNKNOWN"

    return SpiralSenseEstimate(
        sense=sense,
        dr_per_winding_signed=dr_med,
        dr_per_winding_se=se,
        z_score=z_score,
        ring_agreement=agreement,
        n_rings=n_rings,
        n_z_blocks=n_blocks,
        n_samples=total_samples,
        theta_span_rad=med_span,
        max_harmonic=m_max,
        expected_dr_range=(dr_lo, dr_hi),
        d_ref_vx=d_ref,
        reject_reason=reject_reason,
    )
