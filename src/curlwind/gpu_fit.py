"""PyTorch CUDA GPU spiral-fitting validator consuming native winding_inference_crossings v1 stores."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .export_villa import VerifiedCrossingStore
from .io_s3 import Umbilicus
from .winding_fit import WindingFieldModel


def _trilinear_sample_torch(
    values,
    z,
    th,
    r,
    z_min: float,
    z_max: float,
    th_min: float,
    th_max: float,
    r_min: float,
    r_max: float,
    theta_wraps: bool,
):
    """Exact trilinear interpolation of 3D grid `values` (Gz, Gt, Gr) in PyTorch."""
    import torch

    gz, gt, gr = values.shape
    dz = (z_max - z_min) / max(gz - 1, 1) if gz > 1 else 1.0
    dr = (r_max - r_min) / max(gr - 1, 1) if gr > 1 else 1.0
    fz = torch.clamp((z - z_min) / dz, 0.0, max(gz - 1, 0) - 1e-6) if gz > 1 else torch.zeros_like(z)
    fr = torch.clamp((r - r_min) / dr, 0.0, max(gr - 1, 0) - 1e-6) if gr > 1 else torch.zeros_like(r)

    iz0 = torch.floor(fz).long()
    ir0 = torch.floor(fr).long()
    iz1 = torch.clamp(iz0 + 1, max=gz - 1)
    ir1 = torch.clamp(ir0 + 1, max=gr - 1)
    tz = fz - iz0.float()
    tr = fr - ir0.float()

    if theta_wraps:
        dt = (2.0 * math.pi) / gt
        ft = torch.remainder(th - th_min, 2.0 * math.pi) / dt
        it0 = torch.floor(ft).long() % gt
        it1 = (it0 + 1) % gt
        tt = ft - torch.floor(ft)
    else:
        dt = (th_max - th_min) / max(gt - 1, 1) if gt > 1 else 1.0
        mid = 0.5 * (th_min + th_max)
        th_u = mid + (torch.remainder(th - mid + math.pi, 2.0 * math.pi) - math.pi)
        ft = torch.clamp((th_u - th_min) / dt, 0.0, max(gt - 1, 0) - 1e-6) if gt > 1 else torch.zeros_like(th)
        it0 = torch.floor(ft).long()
        it1 = torch.clamp(it0 + 1, max=gt - 1)
        tt = ft - it0.float()

    c000 = values[iz0, it0, ir0]
    c001 = values[iz0, it0, ir1]
    c010 = values[iz0, it1, ir0]
    c011 = values[iz0, it1, ir1]
    c100 = values[iz1, it0, ir0]
    c101 = values[iz1, it0, ir1]
    c110 = values[iz1, it1, ir0]
    c111 = values[iz1, it1, ir1]

    c00 = c000 * (1.0 - tr) + c001 * tr
    c01 = c010 * (1.0 - tr) + c011 * tr
    c10 = c100 * (1.0 - tr) + c101 * tr
    c11 = c110 * (1.0 - tr) + c111 * tr
    c0 = c00 * (1.0 - tt) + c01 * tt
    c1 = c10 * (1.0 - tt) + c11 * tt
    return c0 * (1.0 - tz) + c1 * tz


def fit_winding_field_gpu_from_store(
    store_dir: str | Path,
    umbilicus: Umbilicus,
    *,
    z_range: Tuple[float, float],
    theta_range: Tuple[float, float],
    r_range: Tuple[float, float],
    theta_wraps: bool = False,
    same_winding_pairs: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    same_winding_npz: Optional[str | Path] = None,
    coord_scale: float = 1.0,
    gz: int = 7,
    gt: int = 28,
    gr: int = 18,
    loss_mode: str = "all_pairs",
    huber_delta: Optional[float] = None,
    min_delta: int = 3,
    max_delta: int = 8,
    max_rel_pairs: Optional[int] = 250_000,
    lam_smooth_t: float = 0.03,
    lam_smooth_z: float = 0.03,
    lam_smooth_r: float = 0.03,
    lam_mono_r: float = 5.0,
    same_weight: float = 1.5,
    lr: float = 0.08,
    steps: int = 450,
    device: str = "auto",
    seed: int = 0,
) -> Tuple[WindingFieldModel, Dict[str, Any]]:
    """Load a native `winding_inference_crossings` v1 store and fit W(z,theta,r) on PyTorch GPU/CPU.

    Strictly verifies SHA-256 array checksums, canonical manifest fingerprint, and
    outward `ray_orientation` via `VerifiedCrossingStore`.

    Modes:
    - `"all_pairs"`: uses `store.all_pairs(min_delta=1, max_delta=max_delta)` (default `delta=0.25`).
    - `"villa_split"`: mirrors official `ScrollPrize/villa/spiral-fitting` dual-sampler
      (`sample_relative(min_delta=3, max_delta=15)` + `sample_adjacent()`, 50/50 weight,
      default `huber_delta=0.5`).
    """
    import torch
    import torch.nn.functional as F

    torch.manual_seed(int(seed))
    cs = float(coord_scale)
    store = VerifiedCrossingStore(
        store_dir,
        verify=True,
        z_to_umbilicus_yx=lambda z: umbilicus.center_yx(z / cs) * cs,
    )
    elig_d3 = int((store.length >= 4).sum())
    if loss_mode == "villa_split":
        eff_huber = 0.5 if huber_delta is None else float(huber_delta)
        n_each = max(1, (int(max_rel_pairs) if max_rel_pairs is not None else 250_000) // 2)
        eff_max_d = max(int(max_delta), 15)
        r_pts, r_tgt = store.sample_relative(n_each, min_delta=int(min_delta), max_delta=eff_max_d, seed=seed)
        d_pts, d_tgt = store.sample_adjacent(n_each, seed=seed + 1)
        rel_pts = np.concatenate([r_pts, d_pts], axis=0) if (r_pts.shape[0] and d_pts.shape[0]) else (r_pts if r_pts.shape[0] else d_pts)
        rel_tgt = np.concatenate([r_tgt, d_tgt], axis=0) if (r_tgt.shape[0] and d_tgt.shape[0]) else (r_tgt if r_tgt.shape[0] else d_tgt)
    elif loss_mode == "all_pairs":
        eff_huber = 0.25 if huber_delta is None else float(huber_delta)
        rel_pts, rel_tgt = store.all_pairs(min_delta=1, max_delta=max_delta, max_pairs=max_rel_pairs, seed=seed)
    else:
        raise ValueError(f"Unknown loss_mode={loss_mode!r}; expected 'all_pairs' or 'villa_split'")
    if rel_pts.shape[0] == 0:
        raise ValueError(f"No relative pairs found in store {store_dir}")

    # Convert stored coords back into target evaluation frame (if coord_scale != 1.0)
    p_rel = rel_pts.astype(np.float64) / cs
    t_rel = rel_tgt.astype(np.float64)
    n_rel = int(t_rel.shape[0])

    if same_winding_pairs is None and same_winding_npz is not None:
        npz_path = Path(same_winding_npz)
        if npz_path.is_file():
            with np.load(npz_path, allow_pickle=False) as data:
                npz_cs = float(data["coord_scale"]) if "coord_scale" in data else cs
                same_winding_pairs = (
                    data["points_zyx"].astype(np.float64) / max(npz_cs, 1e-12),
                    data["target_delta_w"].astype(np.float64),
                )

    n_same = 0
    if same_winding_pairs is not None and same_winding_pairs[0].shape[0] > 0:
        p_same = same_winding_pairs[0].astype(np.float64)
        t_same = same_winding_pairs[1].astype(np.float64)
        n_same = int(t_same.shape[0])
        pts_all = np.concatenate([p_rel, p_same], axis=0)
        tgt_all = np.concatenate([t_rel, t_same], axis=0)
        w_all = np.concatenate([
            np.full(n_rel, 1.0 / n_rel, dtype=np.float64),
            np.full(n_same, float(same_weight) / n_same, dtype=np.float64),
        ])
    else:
        pts_all = p_rel
        tgt_all = t_rel
        w_all = np.full(n_rel, 1.0 / n_rel, dtype=np.float64)

    def _to_cyl(pts_zyx: np.ndarray):
        cx, cy = umbilicus.center_xy(pts_zyx[:, 0])
        dy = pts_zyx[:, 1] - cy
        dx = pts_zyx[:, 2] - cx
        return pts_zyx[:, 0], np.arctan2(dy, dx), np.hypot(dy, dx)

    z0, th0, r0 = _to_cyl(pts_all[:, 0, :])
    z1, th1, r1 = _to_cyl(pts_all[:, 1, :])

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    gpu_name = torch.cuda.get_device_name(0) if (dev.type == "cuda" and torch.cuda.is_available()) else str(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    z_grid = np.linspace(float(z_range[0]), float(z_range[1]), max(2, int(gz)))
    r_grid = np.linspace(float(r_range[0]), float(r_range[1]), max(2, int(gr)))
    if theta_wraps:
        theta_grid = np.linspace(float(theta_range[0]), float(theta_range[0]) + 2.0 * math.pi, max(4, int(gt)), endpoint=False)
    else:
        theta_grid = np.linspace(float(theta_range[0]), float(theta_range[1]), max(2, int(gt)))

    dr_pairs = np.maximum(r1[:n_rel] - r0[:n_rel], 1.0)
    slope_init = float(np.clip(np.median(t_rel / dr_pairs), 0.02, 0.25))
    shape = (z_grid.size, theta_grid.size, r_grid.size)
    init_vals = np.broadcast_to(((r_grid - r_grid[0]) * slope_init)[None, None, :], shape).copy()

    W = torch.nn.Parameter(torch.tensor(init_vals, dtype=torch.float32, device=dev))
    z0_t = torch.tensor(z0, dtype=torch.float32, device=dev)
    th0_t = torch.tensor(th0, dtype=torch.float32, device=dev)
    r0_t = torch.tensor(r0, dtype=torch.float32, device=dev)
    z1_t = torch.tensor(z1, dtype=torch.float32, device=dev)
    th1_t = torch.tensor(th1, dtype=torch.float32, device=dev)
    r1_t = torch.tensor(r1, dtype=torch.float32, device=dev)
    tgt_t = torch.tensor(tgt_all, dtype=torch.float32, device=dev)
    w_t = torch.tensor(w_all / w_all.sum(), dtype=torch.float32, device=dev)

    opt = torch.optim.Adam([W], lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.05)

    z_min, z_max = float(z_grid[0]), float(z_grid[-1])
    th_min, th_max = float(theta_grid[0]), float(theta_grid[-1])
    r_min, r_max = float(r_grid[0]), float(r_grid[-1])

    t0_fit = time.perf_counter()
    final_loss = 0.0
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        w0 = _trilinear_sample_torch(W, z0_t, th0_t, r0_t, z_min, z_max, th_min, th_max, r_min, r_max, theta_wraps)
        w1 = _trilinear_sample_torch(W, z1_t, th1_t, r1_t, z_min, z_max, th_min, th_max, r_min, r_max, theta_wraps)
        pred_dw = w1 - w0
        loss = torch.sum(w_t * F.huber_loss(pred_dw, tgt_t, reduction="none", delta=eff_huber))

        if shape[2] >= 3 and lam_smooth_r > 0:
            d2r = W[:, :, 2:] - 2.0 * W[:, :, 1:-1] + W[:, :, :-2]
            loss = loss + 0.5 * float(lam_smooth_r) * torch.mean(d2r * d2r)
        if shape[1] >= 3 and lam_smooth_t > 0:
            if theta_wraps:
                d2t = torch.roll(W, -1, dims=1) - 2.0 * W + torch.roll(W, 1, dims=1)
            else:
                d2t = W[:, 2:, :] - 2.0 * W[:, 1:-1, :] + W[:, :-2, :]
            loss = loss + 0.5 * float(lam_smooth_t) * torch.mean(d2t * d2t)
        if shape[0] >= 3 and lam_smooth_z > 0:
            d2z = W[2:, :, :] - 2.0 * W[1:-1, :, :] + W[:-2, :, :]
            loss = loss + 0.5 * float(lam_smooth_z) * torch.mean(d2z * d2z)
        if shape[2] >= 2 and lam_mono_r > 0:
            neg = torch.clamp(W[:, :, 1:] - W[:, :, :-1], max=0.0)
            loss = loss + 0.5 * float(lam_mono_r) * torch.mean(neg * neg)
        loss = loss + 5e-5 * (W.mean() ** 2)

        loss.backward()
        opt.step()
        sched.step()
        final_loss = float(loss.detach().item())

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    fit_time_s = time.perf_counter() - t0_fit
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )

    model = WindingFieldModel(
        z_grid=z_grid,
        theta_grid=theta_grid,
        r_grid=r_grid,
        values=W.detach().cpu().numpy().astype(np.float64),
        umbilicus=umbilicus,
        theta_wraps=theta_wraps,
    )
    stats = {
        "device": str(dev),
        "gpu_name": gpu_name,
        "loss_mode": loss_mode,
        "huber_delta": eff_huber,
        "store_num_rays": int(len(store.origin)),
        "store_num_crossings": int(len(store.crossing_t)),
        "store_eligible_delta3_rays": elig_d3,
        "store_num_inward_rays": int(store.num_inward_rays),
        "store_num_shards": len(store.manifest["shards"]),
        "store_fingerprint": store.manifest["fingerprint"],
        "n_rel_pairs": n_rel,
        "n_same_pairs": n_same,
        "grid_shape": list(shape),
        "steps": int(steps),
        "fit_time_s": round(fit_time_s, 3),
        "peak_vram_mb": peak_vram_mb,
        "final_loss": round(final_loss, 6),
    }
    return model, stats
