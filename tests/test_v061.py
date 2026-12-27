"""Regression tests for curlwind v0.6.1 (version sync, direct polar lasagna, store merge API/CLI)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import curlwind
from curlwind.export_villa import (
    VerifiedCrossingStore,
    export_winding_inference_crossings,
    merge_winding_inference_stores,
    verify_winding_inference_store,
)
from curlwind.io_s3 import LasagnaSlab, Umbilicus
from curlwind.polar import resample_to_polar
from curlwind.streaming import extract_streaming
from curlwind.topology import CertifiedRay


def _make_rays(n: int, *, z_base: float, theta_base: float, n_cross: int = 5) -> list[CertifiedRay]:
    rays = []
    for i in range(n):
        rs = np.linspace(100.0, 100.0 + 18.0 * (n_cross - 1), n_cross, dtype=np.float32) + float(i % 3) * 0.25
        rays.append(
            CertifiedRay(
                iz=i,
                it=i % 8,
                z=z_base + float(i),
                y0=500.0,
                x0=500.0,
                theta=theta_base + 0.05 * float(i),
                r_crossings=rs,
                levels=np.arange(n_cross, dtype=np.int16),
                orig_indices=np.arange(n_cross, dtype=np.int32),
                edge_confidences=np.full(n_cross - 1, 0.95, dtype=np.float32),
            )
        )
    return rays


def test_curlwind_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert m is not None
    assert curlwind.__version__ == m.group(1)


def test_resample_to_polar_direct_lasagna_polar_matches_dense_slab():
    ct = np.full((6, 40, 40), 100.0, dtype=np.float32)
    zs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    thetas = np.linspace(0.0, 0.8, 5)
    rs = np.linspace(4.0, 12.0, 9)
    umb = Umbilicus(zs=np.array([0.0, 5.0]), xs=np.array([20.0, 20.0]), ys=np.array([20.0, 20.0]))

    # Construct constant Cartesian lasagna slab so dense interpolation == direct polar values.
    cos_v = np.full(ct.shape, 0.7, dtype=np.float32)
    gm_v = np.full(ct.shape, 0.05, dtype=np.float32)
    nx_v = np.full(ct.shape, 0.6, dtype=np.float32)
    ny_v = np.full(ct.shape, 0.8, dtype=np.float32)
    ok = np.ones(ct.shape, dtype=bool)
    las_dense = LasagnaSlab(cos=cos_v, cos_valid=ok, grad_mag=gm_v, grad_valid=ok, nx=nx_v, ny=ny_v, norm_valid=ok)

    slab_dense = resample_to_polar(
        ct, (0, 0, 0), umb,
        z_values=zs, theta_start=0.0, theta_end=0.8, dtheta=0.2, r_start=4.0, r_end=12.0, dr=1.0,
        lasagna=las_dense,
    )
    cos_t = np.cos(thetas)[None, :, None]
    sin_t = np.sin(thetas)[None, :, None]
    sh = (zs.size, thetas.size, rs.size)
    las_polar = {
        "cos": np.full(sh, 0.7, dtype=np.float32),
        "cos_valid": np.ones(sh, dtype=bool),
        "grad_mag": np.full(sh, 0.05, dtype=np.float32),
        "grad_valid": np.ones(sh, dtype=bool),
        "nr": np.broadcast_to(0.6 * cos_t + 0.8 * sin_t, sh).astype(np.float32).copy(),
        "ntheta": np.broadcast_to(-0.6 * sin_t + 0.8 * cos_t, sh).astype(np.float32).copy(),
        "norm_valid": np.ones(sh, dtype=bool),
    }
    slab_direct = resample_to_polar(
        ct, (0, 0, 0), umb,
        z_values=zs, theta_start=0.0, theta_end=0.8, dtheta=0.2, r_start=4.0, r_end=12.0, dr=1.0,
        lasagna_polar=las_polar,
    )
    assert np.allclose(slab_direct.las_cos, slab_dense.las_cos, atol=1e-5)
    assert np.allclose(slab_direct.las_grad_mag, slab_dense.las_grad_mag, atol=1e-5)
    assert np.allclose(slab_direct.las_nr, slab_dense.las_nr, atol=1e-5)
    assert np.allclose(slab_direct.las_ntheta, slab_dense.las_ntheta, atol=1e-5)
    assert np.array_equal(slab_direct.las_norm_valid, slab_dense.las_norm_valid)


def test_extract_streaming_uses_sample_lasagna_to_polar_not_dense_slab(monkeypatch):
    import curlwind.streaming as st_mod

    called = {"polar": 0}

    class _FakeVol:
        shape = (32, 128, 128)

        def read_box(self, z0, z1, y0, y1, x0, x1):
            # Synthetic concentric papyrus rings in CT
            zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
            r = np.hypot(xx - 64.0, yy - 64.0)
            return (120.0 + 60.0 * np.cos(2.0 * np.pi * r / 10.0)).astype(np.float32)

    def _forbid_dense(*_a, **_kw):
        raise AssertionError("load_lasagna_slab must not be called by extract_streaming")

    def _mock_polar(_manifest, _shape, z_vals, _cy, _cx, thetas, rs):
        called["polar"] += 1
        r = rs[None, None, :]
        sh = (z_vals.size, thetas.size, rs.size)
        return {
            "cos": np.broadcast_to(np.cos(2.0 * np.pi * r / 10.0), sh).astype(np.float32).copy(),
            "cos_valid": np.ones(sh, dtype=bool),
            "grad_mag": np.full(sh, 0.1, dtype=np.float32),
            "grad_valid": np.ones(sh, dtype=bool),
            "nr": np.ones(sh, dtype=np.float32),
            "ntheta": np.zeros(sh, dtype=np.float32),
            "norm_valid": np.ones(sh, dtype=bool),
        }

    monkeypatch.setattr(st_mod, "sample_lasagna_to_polar", _mock_polar)
    if hasattr(st_mod, "load_lasagna_slab"):
        monkeypatch.setattr(st_mod, "load_lasagna_slab", _forbid_dense)

    umb = Umbilicus(zs=np.array([0.0, 32.0]), xs=np.array([64.0, 64.0]), ys=np.array([64.0, 64.0]))
    _rays, stats = extract_streaming(
        _FakeVol(),
        umb,
        z_values=np.arange(8.0, 16.0, 2.0),
        theta_start=0.0,
        theta_end=0.4,
        dtheta=0.1,
        r_start=15.0,
        r_end=45.0,
        dr=0.5,
        lasagna_manifest="dummy.lasagna.json",
        modality="ct+lasagna",
        tile_z_samples=4,
    )
    assert called["polar"] >= 1
    assert stats["modality"] == "ct+lasagna"


def test_merge_winding_inference_stores_balanced_weighted_and_cli(tmp_path: Path):
    s_a = tmp_path / "store_a"
    s_b = tmp_path / "store_b"
    export_winding_inference_crossings(_make_rays(10, z_base=10.0, theta_base=0.0), s_a)
    export_winding_inference_crossings(_make_rays(30, z_base=100.0, theta_base=1.0), s_b)

    # 1. Balanced merge -> 10 + 10 = 20 rays across 2 source shards
    out_bal = tmp_path / "merged_bal"
    rep_bal = merge_winding_inference_stores([s_a, s_b], out_bal, balance=True, seed=0)
    assert rep_bal["valid"] is True
    assert rep_bal["num_rays"] == 20
    assert rep_bal["num_crossings"] == 100
    assert rep_bal["num_shards"] == 2
    assert [s["retained_rays"] for s in rep_bal["sources"]] == [10, 10]

    # Verify seed_winding is preserved and readable
    st = VerifiedCrossingStore(out_bal, verify=True)
    assert st.seed_winding.shape == (20,)
    assert st.seed_winding.dtype == np.int16

    # 2. Weighted merge [0.25, 0.75] without upsampling -> 10 + 30 = 40 rays; re-sharded to 15/shard -> 3 shards
    out_w = tmp_path / "merged_weighted"
    rep_w = merge_winding_inference_stores([s_a, s_b], out_w, weights=[0.25, 0.75], max_rays_per_shard=15, seed=1)
    assert rep_w["valid"] is True
    assert rep_w["num_rays"] == 40
    assert rep_w["num_shards"] == 3
    assert [s["retained_rays"] for s in rep_w["sources"]] == [10, 30]

    # 3. CLI `curlwind merge`
    out_cli = tmp_path / "merged_cli"
    res = subprocess.run(
        [sys.executable, "-m", "curlwind.cli", "merge", "--stores", str(s_a), str(s_b), "--balance", "--seed", "7", "--out", str(out_cli)],
        check=True,
        text=True,
        capture_output=True,
    )
    cli_rep = json.loads(res.stdout)
    assert cli_rep["valid"] is True
    assert cli_rep["num_rays"] == 20
    assert verify_winding_inference_store(out_cli)["valid"] is True


def test_merged_store_loads_in_official_villa_store(tmp_path: Path):
    villa_dir = Path(__file__).resolve().parents[1] / "_scratch" / "villa_official"
    if not (villa_dir / "winding_supervision.py").is_file():
        pytest.skip("villa_official modules not fetched")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    s_a = tmp_path / "a"
    s_b = tmp_path / "b"
    out_m = tmp_path / "merged"
    export_winding_inference_crossings(_make_rays(8, z_base=10.0, theta_base=0.0), s_a)
    export_winding_inference_crossings(_make_rays(16, z_base=50.0, theta_base=0.5), s_b)
    merge_winding_inference_stores([s_a, s_b], out_m, balance=True, seed=0)

    sys.path.insert(0, str(villa_dir))
    from winding_supervision import WindingInferenceStore

    ws = WindingInferenceStore(str(out_m), device="cuda", verify=True)
    assert len(ws.origin) == 16
    assert len(ws.crossing_t) == 80
