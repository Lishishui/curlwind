"""v0.4.0 regression tests: VC3D v1 schema, exact arc slope, wrap pairs, streaming tracks/pairs & villa_split GPU."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from curlwind.detector import extract_ray_crossings
from curlwind.export_villa import (
    export_vc3d_point_collections,
    export_winding_inference_crossings,
    validate_vc3d_point_collections,
    verify_winding_inference_store,
)
from curlwind.io_s3 import Umbilicus
from curlwind.polar import PolarSlab, estimate_local_slopes
from curlwind.streaming import extract_streaming
from curlwind.topology import (
    CertifiedRay,
    SameWindingTrack,
    build_same_winding_pairs,
    compute_burgers_field,
)


def _make_spiral_slab_wide(nz: int = 10, nt: int = 64, nr: int = 801, c_slope: float = 120.0, d_rad: float = 18.0):
    """Wide radial span (r=200..600) tilted spiral r(theta) = r0 + c*theta to expose r/r_mid bug."""
    zs = np.arange(nz, dtype=np.float64)
    thetas = np.linspace(-0.25, 0.25, nt)
    rs = np.linspace(200.0, 600.0, nr)
    dr = float(rs[1] - rs[0])
    dtheta = float(thetas[1] - thetas[0])
    ct = np.full((nz, nt, nr), 25.0, dtype=np.float32)
    m7 = np.zeros((nz, nt, nr), dtype=np.float32)
    centers = np.arange(220.0, 580.0, d_rad)
    for r0 in centers:
        rc = r0 + c_slope * thetas[None, :, None]
        dist = np.abs(rs[None, None, :] - rc)
        bump = np.exp(-0.5 * (dist / 1.8) ** 2).astype(np.float32)
        m7 = np.maximum(m7, bump)
        ct += 140.0 * bump
    return PolarSlab(
        ct=ct,
        zs=zs,
        thetas=thetas,
        rs=rs,
        cx=np.zeros(nz, dtype=np.float64),
        cy=np.zeros(nz, dtype=np.float64),
        dz=1.0,
        dtheta=dtheta,
        dr=dr,
        theta_wraps=False,
        m7=m7,
    )


def test_vc3d_pcls_schema_strict(tmp_path: Path):
    ray = CertifiedRay(
        iz=0,
        it=0,
        z=10.0,
        y0=100.0,
        x0=200.0,
        theta=0.0,
        r_crossings=np.array([50.0, 62.0, 74.0, 86.0], dtype=np.float32),
        levels=np.array([0, 1, 2, 3], dtype=np.int16),
        orig_indices=np.array([0, 1, 2, 3], dtype=np.int32),
        edge_confidences=np.array([0.95, 0.95, 0.95], dtype=np.float32),
    )
    track = SameWindingTrack(
        track_id=0,
        points_zyx=np.array([[10.0, 100.0, 250.0], [10.0, 101.0, 250.0], [10.0, 102.0, 250.0]], dtype=np.float32),
        iz_indices=np.array([0, 0, 0], dtype=np.int32),
        it_indices=np.array([0, 1, 2], dtype=np.int32),
        min_confidence=0.95,
    )
    out_json = tmp_path / "pcls.json"
    info = export_vc3d_point_collections([ray], [track], out_json)
    assert info["version"] == "1"
    val = validate_vc3d_point_collections(out_json)
    assert val["valid"] is True, val["errors"]
    assert val["num_relative_collections"] == 1
    assert val["num_same_winding_collections"] == 1

    # Missing version must fail validation
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    bad_ver = dict(doc)
    bad_ver.pop("vc_pointcollections_json_version")
    p_bad1 = tmp_path / "bad_ver.json"
    p_bad1.write_text(json.dumps(bad_ver), encoding="utf-8")
    assert validate_vc3d_point_collections(p_bad1)["valid"] is False

    # Bad UUID must fail validation
    bad_uuid = json.loads(json.dumps(doc))
    bad_uuid["collections"]["1"]["uuid"] = "not-a-uuid"
    p_bad2 = tmp_path / "bad_uuid.json"
    p_bad2.write_text(json.dumps(bad_uuid), encoding="utf-8")
    assert validate_vc3d_point_collections(p_bad2)["valid"] is False

    # Mixed wind_a must fail validation
    bad_mix = json.loads(json.dumps(doc))
    first_pid = next(iter(bad_mix["collections"]["1"]["points"]))
    bad_mix["collections"]["1"]["points"][first_pid]["wind_a"] = None
    p_bad3 = tmp_path / "bad_mix.json"
    p_bad3.write_text(json.dumps(bad_mix), encoding="utf-8")
    assert validate_vc3d_point_collections(p_bad3)["valid"] is False


def test_polar_slope_radial_accuracy():
    true_slope = 120.0
    slab = _make_spiral_slab_wide(c_slope=true_slope)
    estimate_local_slopes(slab, source_field=slab.m7)
    assert slab.slope_theta_rad is not None
    # Inner (r=260, idx=120) and outer (r=540, idx=680) must both match true_slope closely
    mid_z, mid_t = 5, 32
    s_in = float(np.median(slab.slope_theta_rad[mid_z, mid_t, 110:130]))
    s_out = float(np.median(slab.slope_theta_rad[mid_z, mid_t, 670:690]))
    assert abs(s_in - true_slope) / true_slope < 0.15, f"inner slope={s_in:.2f} vs {true_slope}"
    assert abs(s_out - true_slope) / true_slope < 0.15, f"outer slope={s_out:.2f} vs {true_slope}"


def test_build_same_winding_pairs_full_circle_wrap():
    nz, nt, nr = 6, 36, 120
    zs = np.arange(nz, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)
    rs = np.linspace(40.0, 100.0, nr)
    ct = np.full((nz, nt, nr), 25.0, dtype=np.float32)
    m7 = np.zeros((nz, nt, nr), dtype=np.float32)
    for r0 in (52.0, 64.0, 76.0, 88.0):
        bump = np.exp(-0.5 * ((rs[None, None, :] - r0) / 1.4) ** 2).astype(np.float32)
        m7 = np.maximum(m7, bump)
        ct += 130.0 * bump
    # Break the ring at it=5 so chain starts at it=6 and must wrap across Nt-1 -> 0
    m7[:, 5, :] = 0.0
    ct[:, 5, :] = 25.0
    slab = PolarSlab(
        ct=ct, zs=zs, thetas=thetas, rs=rs,
        cx=np.zeros(nz), cy=np.zeros(nz),
        dz=1.0, dtheta=float(thetas[1] - thetas[0]), dr=float(rs[1] - rs[0]),
        theta_wraps=True, m7=m7,
    )
    estimate_local_slopes(slab, source_field=slab.m7)
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)
    pairs, tgt = build_same_winding_pairs(cv, bf, threshold=0.75, certified=True, theta_strides=(1,))
    assert pairs.shape[0] > 0
    assert np.all(tgt == 0.0)
    # Check that at least one pair wraps across theta=2*pi -> 0 (dy small, x>0, opposite sign of y)
    a0 = np.arctan2(pairs[:, 0, 1], pairs[:, 0, 2]) % (2.0 * math.pi)
    a1 = np.arctan2(pairs[:, 1, 1], pairs[:, 1, 2]) % (2.0 * math.pi)
    wrapped = np.abs(a1 - a0) > math.pi
    assert np.any(wrapped), "Expected full-circle Δw=0 pairs wrapping across Nt-1 -> 0"


def test_streaming_tracks_span_all_tiles_and_dense_pairs(tmp_path: Path):
    nz, ny, nx = 44, 160, 160
    cy, cx = 80.0, 80.0
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    rr = np.hypot(yy - cy, xx - cx)
    ct_base = np.full((ny, nx), 25.0, dtype=np.float32)
    m7_base = np.zeros((ny, nx), dtype=np.float32)
    for r0 in (32.0, 44.0, 56.0, 68.0):
        b = np.exp(-0.5 * ((rr - r0) / 1.5) ** 2).astype(np.float32)
        m7_base = np.maximum(m7_base, b)
        ct_base += 140.0 * b
    ct_vol = np.repeat(ct_base[None, :, :], nz, axis=0)
    m7_vol = np.repeat(m7_base[None, :, :], nz, axis=0)
    umb = Umbilicus(zs=np.array([0.0, float(nz - 1)]), xs=np.array([cx, cx]), ys=np.array([cy, cy]))

    out_dir = tmp_path / "stream_out"
    rays, stats = extract_streaming(
        ct_vol, umb,
        z_values=np.arange(4, nz - 4, 2, dtype=np.float64),  # 18 z-samples
        theta_start=-0.6, theta_end=0.6, dtheta=0.04,
        r_start=24.0, r_end=76.0, dr=0.5,
        m7_source=m7_vol, modality="ct+m7",
        tile_z_samples=10, overlap_z_samples=3,
        max_tracks=24, output_dir=out_dir,
        export_same_winding_pairs=True,
    )
    assert stats["num_tiles"] >= 3
    assert stats["vc3d_pcls_validation"]["valid"] is True
    assert stats["villa_store_verification"]["num_eligible_delta3_rays"] > 0
    assert stats["n_same_winding_pairs"] > 0
    npz_path = Path(stats["same_winding_pairs_path"])
    assert npz_path.is_file()
    with np.load(npz_path, allow_pickle=False) as d:
        pts = d["points_zyx"]
        assert pts.shape == (stats["n_same_winding_pairs"], 2, 3)
        # Ensure zero exact duplicate pairs across streaming tile seams
        rounded = np.round(pts.reshape(pts.shape[0], 6), 3)
        assert np.unique(rounded, axis=0).shape[0] == rounded.shape[0]

    # Check same-winding collections span multiple z regions (NOT starved on Tile 0)
    pcls = json.loads((out_dir / "pcls.json").read_text(encoding="utf-8"))
    same_zs = [
        next(iter(col["points"].values()))["p"][2]
        for col in pcls["collections"].values()
        if col["metadata"]["constraint_type"] == "same_winding"
    ]
    assert len(same_zs) >= 6
    assert max(same_zs) - min(same_zs) >= 16.0, f"Tracks starved near Tile 0: z range {min(same_zs)}..{max(same_zs)}"


def test_gpu_fit_villa_split_mode(tmp_path: Path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from curlwind.gpu_fit import fit_winding_field_gpu_from_store

    umb = Umbilicus(zs=np.array([0.0, 20.0]), xs=np.array([100.0, 100.0]), ys=np.array([100.0, 100.0]))
    rays = []
    for iz, zv in enumerate((2.0, 6.0, 10.0, 14.0)):
        for it, th in enumerate(np.linspace(-0.3, 0.3, 12)):
            rs = np.array([40.0, 52.0, 64.0, 76.0, 88.0], dtype=np.float32)
            rays.append(
                CertifiedRay(
                    iz=iz, it=it, z=zv, y0=100.0, x0=100.0, theta=float(th),
                    r_crossings=rs, levels=np.arange(5, dtype=np.int16),
                    orig_indices=np.arange(5, dtype=np.int32),
                    edge_confidences=np.full(4, 0.95, dtype=np.float32),
                )
            )
    sd = tmp_path / "store"
    export_winding_inference_crossings(rays, sd)
    ver = verify_winding_inference_store(sd, z_to_umbilicus_yx=umb.center_yx)
    assert ver["num_eligible_delta3_rays"] == len(rays)
    npz = tmp_path / "same.npz"
    pa = np.array([[2.0, 100.0 + 52.0 * math.sin(-0.3), 100.0 + 52.0 * math.cos(-0.3)]], dtype=np.float32)
    pb = np.array([[2.0, 100.0 + 52.0 * math.sin(0.3), 100.0 + 52.0 * math.cos(0.3)]], dtype=np.float32)
    np.savez(npz, points_zyx=np.stack([pa, pb], axis=1), target_delta_w=np.zeros(1, dtype=np.float32), coord_scale=np.asarray(1.0))

    mdl, st = fit_winding_field_gpu_from_store(
        sd, umb,
        z_range=(2.0, 14.0), theta_range=(-0.3, 0.3), r_range=(40.0, 88.0),
        same_winding_npz=npz, loss_mode="villa_split", max_rel_pairs=2000, steps=80,
    )
    assert st["loss_mode"] == "villa_split"
    assert st["huber_delta"] == 0.5
    assert st["store_eligible_delta3_rays"] == len(rays)
    assert st["device"] == "cuda"
    assert math.isfinite(st["final_loss"])
