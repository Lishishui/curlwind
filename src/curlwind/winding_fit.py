"""Downstream global cylindrical winding-field fitter using spiral-fitting's Huber loss.

Fits a smooth 3D winding field W(z, theta, r) purely from relative-winding pairs
(delta_w = W(p1) - W(p0)) with Huber loss (delta = 0.25, matching
villa/spiral-fitting/winding_supervision.py), second-derivative smoothness, and
radial monotonicity regularization. Evaluates held-out wrap accuracy against GT
meshes after subtracting a single global additive offset W0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .io_s3 import Umbilicus


@dataclass
class WindingFieldModel:
    """Trilinearly interpolated cylindrical winding field W(z, theta, r)."""

    z_grid: np.ndarray
    theta_grid: np.ndarray
    r_grid: np.ndarray
    values: np.ndarray          # float64 (Gz, Gt, Gr)
    umbilicus: Umbilicus
    theta_wraps: bool

    def predict_zyx(self, pts_zyx: np.ndarray) -> np.ndarray:
        """Evaluate W at arbitrary (N, 3) (z, y, x) coordinates."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        z = pts[:, 0]
        cx, cy = self.umbilicus.center_xy(z)
        dy = pts[:, 1] - cy
        dx = pts[:, 2] - cx
        r = np.hypot(dy, dx)
        th = np.arctan2(dy, dx)
        return _eval_trilinear_grid(
            self.values, z, th, r, self.z_grid, self.theta_grid, self.r_grid, self.theta_wraps
        )


def _trilinear_weights(
    z: np.ndarray,
    th: np.ndarray,
    r: np.ndarray,
    z_grid: np.ndarray,
    theta_grid: np.ndarray,
    r_grid: np.ndarray,
    theta_wraps: bool,
) -> csr_matrix:
    """Build sparse interpolation matrix A (N x Gz*Gt*Gr) such that A @ w.ravel() == W(p)."""
    n = z.size
    gz, gt, gr = z_grid.size, theta_grid.size, r_grid.size

    # Continuous grid indices
    dz = (z_grid[-1] - z_grid[0]) / max(gz - 1, 1) if gz > 1 else 1.0
    dr = (r_grid[-1] - r_grid[0]) / max(gr - 1, 1) if gr > 1 else 1.0
    fz = np.clip((z - z_grid[0]) / dz, 0.0, max(gz - 1, 0) - 1e-9) if gz > 1 else np.zeros(n)
    fr = np.clip((r - r_grid[0]) / dr, 0.0, max(gr - 1, 0) - 1e-9) if gr > 1 else np.zeros(n)

    iz0 = np.floor(fz).astype(np.int64)
    ir0 = np.floor(fr).astype(np.int64)
    iz1 = np.minimum(iz0 + 1, gz - 1)
    ir1 = np.minimum(ir0 + 1, gr - 1)
    tz = fz - iz0
    tr = fr - ir0

    if theta_wraps:
        dt = 2.0 * np.pi / gt
        ft = ((th - theta_grid[0]) % (2.0 * np.pi)) / dt
        it0 = np.floor(ft).astype(np.int64) % gt
        it1 = (it0 + 1) % gt
        tt = ft - np.floor(ft)
    else:
        dt = (theta_grid[-1] - theta_grid[0]) / max(gt - 1, 1) if gt > 1 else 1.0
        # Unwrap theta near grid center
        mid = 0.5 * (theta_grid[0] + theta_grid[-1])
        th_u = mid + ((th - mid + np.pi) % (2.0 * np.pi) - np.pi)
        ft = np.clip((th_u - theta_grid[0]) / dt, 0.0, max(gt - 1, 0) - 1e-9) if gt > 1 else np.zeros(n)
        it0 = np.floor(ft).astype(np.int64)
        it1 = np.minimum(it0 + 1, gt - 1)
        tt = ft - it0

    rows = np.empty(n * 8, dtype=np.int64)
    cols = np.empty(n * 8, dtype=np.int64)
    data = np.empty(n * 8, dtype=np.float64)
    base_row = np.arange(n, dtype=np.int64)

    stride_z = gt * gr
    stride_t = gr
    idx = 0
    for az, wz, iz in ((0, 1.0 - tz, iz0), (1, tz, iz1)):
        for at, wt, it in ((0, 1.0 - tt, it0), (1, tt, it1)):
            for ar, wr, ir in ((0, 1.0 - tr, ir0), (1, tr, ir1)):
                rows[idx : idx + n] = base_row
                cols[idx : idx + n] = iz * stride_z + it * stride_t + ir
                data[idx : idx + n] = wz * wt * wr
                idx += n
    return csr_matrix((data, (rows, cols)), shape=(n, gz * gt * gr))


def _eval_trilinear_grid(
    values: np.ndarray,
    z: np.ndarray,
    th: np.ndarray,
    r: np.ndarray,
    z_grid: np.ndarray,
    theta_grid: np.ndarray,
    r_grid: np.ndarray,
    theta_wraps: bool,
) -> np.ndarray:
    A = _trilinear_weights(z, th, r, z_grid, theta_grid, r_grid, theta_wraps)
    return A @ values.ravel()


def fit_winding_field(
    pair_pts_zyx: np.ndarray,
    pair_targets: np.ndarray,
    umbilicus: Umbilicus,
    *,
    z_range: Tuple[float, float],
    theta_range: Tuple[float, float],
    r_range: Tuple[float, float],
    theta_wraps: bool = False,
    gz: int = 5,
    gt: int = 16,
    gr: int = 12,
    huber_delta: float = 0.25,
    lam_smooth_t: float = 2.0,
    lam_smooth_z: float = 2.0,
    lam_smooth_r: float = 4.0,
    lam_mono_r: float = 20.0,
    max_iter: int = 150,
    pair_weights: Optional[np.ndarray] = None,
) -> WindingFieldModel:
    """Minimize spiral-fitting Huber relative-winding pair loss over smooth cylindrical grid."""
    z_grid = np.linspace(z_range[0], z_range[1], max(2, gz))
    r_grid = np.linspace(r_range[0], r_range[1], max(2, gr))
    if theta_wraps:
        theta_grid = np.linspace(theta_range[0], theta_range[0] + 2.0 * np.pi, gt, endpoint=False)
    else:
        theta_grid = np.linspace(theta_range[0], theta_range[1], max(2, gt))

    P = pair_pts_zyx.shape[0]
    if P == 0:
        # Degenerate zero-pair fallback: unit slope guess
        vals = np.broadcast_to((r_grid - r_grid[0])[None, None, :] / 12.0, (z_grid.size, theta_grid.size, r_grid.size)).copy()
        return WindingFieldModel(z_grid, theta_grid, r_grid, vals, umbilicus, theta_wraps)

    p0 = pair_pts_zyx[:, 0, :].astype(np.float64)
    p1 = pair_pts_zyx[:, 1, :].astype(np.float64)
    tgt = np.asarray(pair_targets, dtype=np.float64)
    pw = np.ones(P, dtype=np.float64) if pair_weights is None else np.asarray(pair_weights, dtype=np.float64)
    pw = pw / max(pw.sum(), 1e-12)

    def _to_cyl(pts: np.ndarray):
        cx, cy = umbilicus.center_xy(pts[:, 0])
        dy = pts[:, 1] - cy
        dx = pts[:, 2] - cx
        return pts[:, 0], np.arctan2(dy, dx), np.hypot(dy, dx)

    z0, th0, r0 = _to_cyl(p0)
    z1, th1, r1 = _to_cyl(p1)
    A0 = _trilinear_weights(z0, th0, r0, z_grid, theta_grid, r_grid, theta_wraps)
    A1 = _trilinear_weights(z1, th1, r1, z_grid, theta_grid, r_grid, theta_wraps)
    D = (A1 - A0).tocsr()
    DT = D.T.tocsr()

    # Initialize with simple robust median dr_per_winding from pairs
    dr_pairs = np.maximum(r1 - r0, 1.0)
    slope_init = float(np.clip(np.median(tgt / dr_pairs), 0.02, 0.25))
    shape = (z_grid.size, theta_grid.size, r_grid.size)
    x0 = np.broadcast_to(
        ((r_grid - r_grid[0]) * slope_init)[None, None, :], shape
    ).copy().ravel()

    delta = float(huber_delta)
    n_grid = x0.size
    # Anchor gauge freedom (mean=0) softly so L-BFGS stays well conditioned
    lam_gauge = 1e-4

    def _loss_and_grad(x: np.ndarray) -> Tuple[float, np.ndarray]:
        res = D @ x - tgt
        abs_r = np.abs(res)
        quad = abs_r <= delta
        hub = np.where(quad, 0.5 * res * res, delta * (abs_r - 0.5 * delta))
        dhub = np.where(quad, res, delta * np.sign(res))
        loss = float(np.dot(pw, hub))
        grad = (DT @ (pw * dhub)).astype(np.float64)

        w = x.reshape(shape)
        gw = grad.reshape(shape)

        # Second-derivative smoothness along r
        if shape[2] >= 3 and lam_smooth_r > 0:
            d2r = w[:, :, 2:] - 2.0 * w[:, :, 1:-1] + w[:, :, :-2]
            c = lam_smooth_r / max(d2r.size, 1)
            loss += 0.5 * c * float(np.sum(d2r * d2r))
            cd = c * d2r
            gw[:, :, 2:] += cd
            gw[:, :, 1:-1] -= 2.0 * cd
            gw[:, :, :-2] += cd

        # Second-derivative smoothness along theta
        if shape[1] >= 3 and lam_smooth_t > 0:
            if theta_wraps:
                d2t = np.roll(w, -1, axis=1) - 2.0 * w + np.roll(w, 1, axis=1)
                c = lam_smooth_t / max(d2t.size, 1)
                loss += 0.5 * c * float(np.sum(d2t * d2t))
                cd = c * d2t
                gw += np.roll(cd, 1, axis=1) - 2.0 * cd + np.roll(cd, -1, axis=1)
            else:
                d2t = w[:, 2:, :] - 2.0 * w[:, 1:-1, :] + w[:, :-2, :]
                c = lam_smooth_t / max(d2t.size, 1)
                loss += 0.5 * c * float(np.sum(d2t * d2t))
                cd = c * d2t
                gw[:, 2:, :] += cd
                gw[:, 1:-1, :] -= 2.0 * cd
                gw[:, :-2, :] += cd

        # Second-derivative smoothness along z
        if shape[0] >= 3 and lam_smooth_z > 0:
            d2z = w[2:, :, :] - 2.0 * w[1:-1, :, :] + w[:-2, :, :]
            c = lam_smooth_z / max(d2z.size, 1)
            loss += 0.5 * c * float(np.sum(d2z * d2z))
            cd = c * d2z
            gw[2:, :, :] += cd
            gw[1:-1, :, :] -= 2.0 * cd
            gw[:-2, :, :] += cd

        # Mild radial monotonicity barrier: discourage dW/dr < 0
        if shape[2] >= 2 and lam_mono_r > 0:
            dr_w = w[:, :, 1:] - w[:, :, :-1]
            neg = np.minimum(dr_w, 0.0)
            c = lam_mono_r / max(dr_w.size, 1)
            loss += 0.5 * c * float(np.sum(neg * neg))
            cn = c * neg
            gw[:, :, 1:] += cn
            gw[:, :, :-1] -= cn

        # Gauge fix mean(w) = 0
        m = float(x.mean())
        loss += 0.5 * lam_gauge * m * m
        grad += (lam_gauge * m / n_grid)
        return loss, grad

    res_opt = minimize(_loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return WindingFieldModel(
        z_grid=z_grid,
        theta_grid=theta_grid,
        r_grid=r_grid,
        values=res_opt.x.reshape(shape).copy(),
        umbilicus=umbilicus,
        theta_wraps=theta_wraps,
    )


def evaluate_winding_field(
    model: WindingFieldModel,
    gt_pts_zyx: np.ndarray,
    gt_winding: np.ndarray,
) -> Dict[str, float]:
    """Evaluate fitted winding field against GT wrap vertices after 1 scalar offset W0."""
    pred = model.predict_zyx(gt_pts_zyx)
    gt_w = np.asarray(gt_winding, dtype=np.float64)
    offset = float(np.median(gt_w - pred))
    err = np.abs((pred + offset) - gt_w)
    return {
        "n_gt_points": int(gt_w.size),
        "global_offset": offset,
        "mae_wraps": float(err.mean()),
        "p95_wraps": float(np.percentile(err, 95)),
        "within_025_pct": float(100.0 * (err <= 0.25).mean()),
        "within_050_pct": float(100.0 * (err <= 0.50).mean()),
    }
