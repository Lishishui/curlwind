"""Cylindrical polar slab resampling and isotropic TLS local sheet-slope estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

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
    gz = np.broadcast_to(zs[:, None, None], (zs.size, ntheta, nr)) - z0
    gy = cy[:, None, None] + rs[None, None, :] * sin_t - y0
    gx = cx[:, None, None] + rs[None, None, :] * cos_t - x0
    coords = np.stack([gz, gy, gx], axis=0)

    ct_pol = map_coordinates(
        ct_box.astype(np.float32, copy=False), coords, order=1, mode="constant", cval=0.0
    ).astype(np.float32)

    m7_pol = None
    if m7_box is not None:
        m7_pol = map_coordinates(
            m7_box.astype(np.float32, copy=False), coords, order=1, mode="constant", cval=0.0
        ).astype(np.float32)
        m7_pol = np.clip(m7_pol, 0.0, 1.0)

    las_cos = las_cos_v = las_gm = las_gm_v = las_nr = las_nt = las_n_v = None
    if lasagna is not None:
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
