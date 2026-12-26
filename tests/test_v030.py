"""Unit tests for curlwind v0.3.0 upgrades (modality min_sep_frac, decoupled same-winding, streaming, GPU fit)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from curlwind.detector import extract_ray_crossings
from curlwind.export_villa import export_winding_inference_crossings
from curlwind.io_s3 import Umbilicus
from curlwind.polar import PolarSlab, estimate_local_slopes, resample_to_polar
from curlwind.streaming import extract_streaming
from curlwind.topology import (
    build_same_winding_pairs,
    certify_and_split_rays,
    compute_burgers_field,
    extract_same_winding_tracks,
)


def _make_cartesian_scroll(
    nz: int = 24,
    ny: int = 220,
    nx: int = 220,
    spacing: float = 12.0,
    dropout: tuple[int, int, float, float] | None = None,
):
    cx, cy = 40.0, 40.0
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
    rr = np.hypot(xx - cx, yy - cy)
    th = np.arctan2(yy - cy, xx - cx)
    ct = np.full((nz, ny, nx), 35.0, dtype=np.float32)
    m7 = np.zeros((nz, ny, nx), dtype=np.float32)
    radii = [70.0 + k * spacing for k in range(7)]
    for iz in range(nz):
        warp = 2.5 * np.sin(th * 3.0) + 0.15 * iz
        for k, r0 in enumerate(radii):
            g = np.exp(-0.5 * ((rr - (r0 + warp)) / 1.6) ** 2).astype(np.float32)
            ct[iz] += 135.0 * g
            if dropout is not None and k == 3 and dropout[0] <= iz <= dropout[1]:
                mask_d = (th >= dropout[2]) & (th <= dropout[3])
                g_m7 = np.where(mask_d, 0.0, 0.95 * g)
            else:
                g_m7 = 0.95 * g
            m7[iz] = np.maximum(m7[iz], g_m7.astype(np.float32))
    umb = Umbilicus(
        zs=np.array([0.0, float(nz - 1)], dtype=np.float64),
        xs=np.array([cx, cx], dtype=np.float64),
        ys=np.array([cy, cy], dtype=np.float64),
    )
    return ct, m7, umb


def test_modality_aware_min_sep_frac():
    nz, nt, nr = 6, 16, 120
    zs = np.arange(nz, dtype=np.float64) * 2.0
    thetas = np.linspace(0.2, 0.5, nt)
    rs = 100.0 + np.arange(nr, dtype=np.float64)
    # Normal period 12 vx with one tightly compressed sheet gap of 5.5 vx (0.46 * d)
    ct = np.full((nz, nt, nr), 40.0, dtype=np.float32)
    m7 = np.zeros((nz, nt, nr), dtype=np.float32)
    las_cos = np.full((nz, nt, nr), -0.8, dtype=np.float32)
    las_ok = np.ones((nz, nt, nr), dtype=bool)
    pos = [120.0, 132.0, 144.0, 149.5, 161.5, 173.5, 185.5]
    for rc in pos:
        g = np.exp(-0.5 * ((rs - rc) / 1.1) ** 2).astype(np.float32)
        ct += 120.0 * g[None, None, :]
        m7 = np.maximum(m7, 0.95 * g[None, None, :])
        las_cos = np.maximum(las_cos, (2.0 * g - 1.0)[None, None, :])

    sl_m7 = PolarSlab(
        ct=ct, zs=zs, thetas=thetas, rs=rs, cx=np.zeros(nz), cy=np.zeros(nz),
        dz=2.0, dtheta=float(thetas[1] - thetas[0]), dr=1.0, theta_wraps=False, m7=m7,
    )
    estimate_local_slopes(sl_m7, source_field=m7)
    cv_m7 = extract_ray_crossings(sl_m7, modality="ct+m7")

    sl_las = PolarSlab(
        ct=ct, zs=zs, thetas=thetas, rs=rs, cx=np.zeros(nz), cy=np.zeros(nz),
        dz=2.0, dtheta=float(thetas[1] - thetas[0]), dr=1.0, theta_wraps=False,
        las_cos=las_cos, las_cos_valid=las_ok,
    )
    estimate_local_slopes(sl_las, source_field=las_cos)
    cv_las = extract_ray_crossings(sl_las, modality="ct+lasagna")

    assert cv_m7.r_cross[3][8].size == 7, f"ct+m7 (0.40) should resolve 5.5 vx gap, got {cv_m7.r_cross[3][8].size}"
    assert cv_las.r_cross[3][8].size == 6, f"ct+lasagna (0.55) should keep 0.55 NMS, got {cv_las.r_cross[3][8].size}"


def test_same_winding_pairs_decoupled_from_ct_ghost():
    nz, nt, nr = 8, 28, 180
    zs = np.arange(nz, dtype=np.float64) * 2.0
    thetas = np.linspace(0.0, 0.28, nt)
    rs = 200.0 + np.arange(nr, dtype=np.float64)
    ct = np.full((nz, nt, nr), 40.0, dtype=np.float32)
    m7 = np.zeros((nz, nt, nr), dtype=np.float32)
    # Hide wrap 3 in m7 across the entire slab -> coordinated CT-ghost gap (B=0 everywhere)
    for iz in range(nz):
        for it in range(nt):
            for k in range(8):
                rc = 220.0 + k * 12.0 + 3.0 * np.sin(2.0 * np.pi * it / nt)
                g = np.exp(-0.5 * ((rs - rc) / 1.6) ** 2).astype(np.float32)
                ct[iz, it] += 130.0 * g
                if k != 3:
                    m7[iz, it] = np.maximum(m7[iz, it], 0.95 * g)
    slab = PolarSlab(
        ct=ct, zs=zs, thetas=thetas, rs=rs, cx=np.zeros(nz), cy=np.zeros(nz),
        dz=2.0, dtheta=float(thetas[1] - thetas[0]), dr=1.0, theta_wraps=False, m7=m7,
    )
    estimate_local_slopes(slab, source_field=m7)
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2, enable_ct_ghost_guard=True)

    # Confirm radial CT ghost guard fired on the missing wrap gap
    assert sum(int(bf.has_ct_ghost[iz][it].sum()) for iz in range(nz) for it in range(nt)) > nz * (nt - 4)
    # Tangential Δw=0 chains and tracks must remain intact (all 7 visible wraps!)
    sp, st = build_same_winding_pairs(cv, bf, threshold=0.75, certified=True)
    tracks = extract_same_winding_tracks(cv, bf, threshold=0.75, min_points=10)
    assert sp.shape[0] > 1000
    assert np.all(st == 0.0)
    assert len(tracks) >= nz * 7


def test_streaming_matches_monolithic_exact(tmp_path: Path):
    ct, m7, umb = _make_cartesian_scroll(nz=24, ny=220, nx=220, dropout=(9, 14, 0.55, 0.72))
    z_vals = np.arange(2, 22, 1, dtype=np.float64)

    # Monolithic reference
    slab = resample_to_polar(
        ct, (0, 0, 0), umb, z_values=z_vals, theta_start=0.35, theta_end=0.95,
        dtheta=0.02, r_start=58.0, r_end=155.0, dr=0.5, m7_box=m7,
    )
    estimate_local_slopes(slab, source_field=slab.m7)
    cv_m = extract_ray_crossings(slab, modality="ct+m7")
    bf_m = compute_burgers_field(cv_m, w_theta=3, w_z=2)
    rays_m = certify_and_split_rays(cv_m, bf_m, mode="curlwind", threshold=0.75)
    mono_b1 = sum(int(bf_m.has_burgers_1step[iz][it].sum()) for iz in range(z_vals.size) for it in range(slab.shape[1]))
    mono_tot = sum(int(bf_m.has_burgers_1step[iz][it].size) for iz in range(z_vals.size) for it in range(slab.shape[1]))

    # Streaming with tile_z_samples=10, overlap_z_samples=4 (3 overlapping tiles)
    rays_s, stats = extract_streaming(
        ct, umb, z_values=z_vals, theta_start=0.35, theta_end=0.95,
        dtheta=0.02, r_start=58.0, r_end=155.0, dr=0.5, m7_source=m7,
        tile_z_samples=10, overlap_z_samples=4, w_theta=3, w_z=2,
        threshold=0.75, max_rays_per_shard=150, output_dir=tmp_path / "stream_out",
    )
    assert stats["num_tiles"] >= 3
    assert stats["villa_store_verification"]["valid"] is True
    assert stats["villa_store_verification"]["num_inward_rays"] == 0
    assert stats["burgers_stats"]["total_edges"] == mono_tot
    assert stats["burgers_stats"]["burgers_1step"] == mono_b1
    assert len(rays_s) == len(rays_m)
    for rm, rs in zip(rays_m, rays_s):
        assert rm.iz == rs.iz and rm.it == rs.it
        assert np.allclose(rm.r_crossings, rs.r_crossings, atol=1e-4)
        assert np.array_equal(rm.levels, rs.levels)


def test_gpu_fit_native_store_roundtrip(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from curlwind.gpu_fit import fit_winding_field_gpu_from_store
    from curlwind.winding_fit import evaluate_winding_field

    ct, m7, umb = _make_cartesian_scroll(nz=10, ny=200, nx=200)
    z_vals = np.arange(1, 9, 1, dtype=np.float64)
    rays, _ = extract_streaming(
        ct, umb, z_values=z_vals, theta_start=0.35, theta_end=0.95,
        dtheta=0.03, r_start=58.0, r_end=155.0, dr=0.5, m7_source=m7,
        tile_z_samples=8, output_dir=tmp_path / "gpu_out",
    )
    assert len(rays) > 50
    store_dir = tmp_path / "gpu_out" / "crossings_store"
    mdl, gstats = fit_winding_field_gpu_from_store(
        store_dir, umb, z_range=(1.0, 8.0), theta_range=(0.35, 0.95), r_range=(58.0, 155.0),
        gz=3, gt=10, gr=12, steps=180, lr=0.1,
    )
    assert gstats["store_num_inward_rays"] == 0
    assert gstats["device"] == ("cuda" if torch.cuda.is_available() else "cpu")

    # Verify linear radial winding recovery across synthetic 12-vx wraps
    pts, ws = [], []
    for iz, zv in enumerate(z_vals):
        warp_base = 0.15 * zv
        for th in np.linspace(0.4, 0.9, 6):
            warp = 2.5 * np.sin(th * 3.0) + warp_base
            for k in range(7):
                r = 70.0 + k * 12.0 + warp
                pts.append([zv, 40.0 + r * np.sin(th), 40.0 + r * np.cos(th)])
                ws.append(float(k))
    ev = evaluate_winding_field(mdl, np.asarray(pts), np.asarray(ws))
    assert ev["mae_wraps"] < 0.25, f"expected GPU fit MAE < 0.25 wraps, got {ev['mae_wraps']}"
