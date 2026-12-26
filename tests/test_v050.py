"""Tests for curlwind v0.5.0: blind spiral_outward_sense (CW/ACW) and metadata export."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from curlwind import (
    CertifiedRay,
    estimate_local_slopes,
    estimate_spiral_outward_sense,
    export_winding_inference_crossings,
    resample_to_polar,
    verify_winding_inference_store,
)
from curlwind.io_s3 import Umbilicus


def _make_synthetic_scroll(
    *,
    sense: str,
    dr_per_winding: float = 20.0,
    offcenter_xy: tuple[float, float] = (0.0, 0.0),
    ellipse_ratio: float = 1.0,
    theta_start: float = -math.pi,
    theta_end: float = math.pi,
    full_circle: bool = True,
    tear_sector: tuple[float, float] | None = None,
    noise_std: float = 0.03,
    seed: int = 0,
):
    """Generate synthetic Cartesian CT volume with exact villa CW/ACW convention.

    In image coords (+x right, +y down, theta = atan2(y-cy, x-cx)):
      - CW:  r increases with +theta => w = (r - dr * theta / (2*pi)) / dr
      - ACW: r decreases with +theta => w = (r + dr * theta / (2*pi)) / dr
    """
    rng = np.random.default_rng(seed)
    Z, Y, X = 12, 240, 240
    cx0, cy0 = 120.0, 120.0
    dx, dy = offcenter_xy
    zz, yy, xx = np.meshgrid(
        np.arange(Z, dtype=np.float32),
        np.arange(Y, dtype=np.float32),
        np.arange(X, dtype=np.float32),
        indexing="ij",
    )
    rx = (xx - (cx0 + dx)) * ellipse_ratio
    ry = yy - (cy0 + dy)
    r = np.hypot(rx, ry)
    theta = np.arctan2(ry, rx)
    sgn = 1.0 if sense == "CW" else -1.0
    # Sheet ridge occurs where r(theta) = r0 + sgn * (dr / 2pi) * theta (mod dr)
    # => phase = 2*pi * r / dr - sgn * theta
    phase = 2.0 * np.pi * r / dr_per_winding - sgn * theta
    ct = (0.5 + 0.5 * np.cos(phase)).astype(np.float32)
    if noise_std > 0:
        ct = np.clip(ct + noise_std * rng.standard_normal(ct.shape).astype(np.float32), 0.0, 1.0)

    umb = Umbilicus(zs=np.array([0.0, float(Z - 1)]), xs=np.array([cx0, cx0]), ys=np.array([cy0, cy0]))
    slab = resample_to_polar(
        ct,
        (0, 0, 0),
        umb,
        z_values=np.arange(2, Z - 2, 2, dtype=np.float64),
        theta_start=theta_start,
        theta_end=theta_end,
        dtheta=2.0 * math.pi / 180.0,
        r_start=45.0,
        r_end=100.0,
        dr=0.5,
        theta_wraps=full_circle,
    )
    estimate_local_slopes(slab, source_field=slab.ct)
    if tear_sector is not None:
        t0, t1 = tear_sector
        mask = (slab.thetas >= t0) & (slab.thetas <= t1)
        slab.coherence_theta[:, mask, :] = 0.0
        slab.slope_theta_rad[:, mask, :] = 0.0
    return slab


@pytest.mark.parametrize("sense", ["CW", "ACW"])
def test_spiral_sense_circular(sense: str):
    slab = _make_synthetic_scroll(sense=sense, dr_per_winding=20.0, seed=1)
    est = estimate_spiral_outward_sense(slab)
    assert est.sense == sense
    assert est.z_score > 10.0
    assert est.ring_agreement >= 0.95
    expected_sign = 1.0 if sense == "CW" else -1.0
    assert est.dr_per_winding_signed * expected_sign > 0
    assert abs(abs(est.dr_per_winding_signed) - 20.0) < 3.0


@pytest.mark.parametrize("sense", ["CW", "ACW"])
def test_spiral_sense_offcenter_elliptical_with_90deg_tear(sense: str):
    """Harmonic-debiased WLS must cancel m=1 off-center + m=2 ellipse even with a 90° tear."""
    slab = _make_synthetic_scroll(
        sense=sense,
        dr_per_winding=22.0,
        offcenter_xy=(6.0, -5.0),
        ellipse_ratio=1.12,
        tear_sector=(0.2, 0.2 + 0.5 * math.pi),
        seed=42,
    )
    est = estimate_spiral_outward_sense(slab, max_harmonic=2)
    assert est.sense == sense
    assert est.z_score > 3.0
    assert est.ring_agreement >= 0.85


def test_spiral_sense_unknown_on_noise_and_narrow_sector():
    rng = np.random.default_rng(123)
    ct_noise = rng.random((10, 128, 128), dtype=np.float32)
    umb = Umbilicus(zs=np.array([0.0, 9.0]), xs=np.array([64.0, 64.0]), ys=np.array([64.0, 64.0]))
    slab_noise = resample_to_polar(
        ct_noise, (0, 0, 0), umb,
        z_values=np.arange(2, 8, 2, dtype=np.float64),
        theta_start=-math.pi, theta_end=math.pi, dtheta=2.0 * math.pi / 90.0,
        r_start=20.0, r_end=50.0, dr=0.5, theta_wraps=True,
    )
    estimate_local_slopes(slab_noise, source_field=slab_noise.ct)
    assert estimate_spiral_outward_sense(slab_noise).sense == "UNKNOWN"

    slab_narrow = _make_synthetic_scroll(
        sense="CW", theta_start=0.0, theta_end=1.2, full_circle=False, seed=3
    )
    assert estimate_spiral_outward_sense(slab_narrow, min_theta_span_rad=math.pi).sense == "UNKNOWN"


def test_spiral_sense_rejects_coinflip_correlated_rings():
    """Regression: 1,000+ correlated rings with ~52% positive sign must return UNKNOWN."""
    from curlwind.polar import PolarSlab

    rng = np.random.default_rng(7)
    nz, nt, nr = 64, 180, 120
    thetas = np.linspace(-math.pi, math.pi, nt, endpoint=False)
    rs = np.linspace(150.0, 388.0, nr)
    # Alternate slightly biased positive/negative slopes across z-slices (mimics crushed Scroll 1)
    # so overall agreement is ~52% while naive sqrt(N_rings) z-score would be > 3.
    sign_z = np.where(rng.random(nz) < 0.52, 1.0, -1.0).astype(np.float32)
    slopes = (sign_z[:, None, None] * (5.0 / (2.0 * math.pi)) * np.ones((1, nt, nr), dtype=np.float32))
    slab = PolarSlab(
        ct=np.zeros((nz, nt, nr), dtype=np.float32),
        zs=np.arange(nz, dtype=np.float64) * 4.0,
        thetas=thetas,
        rs=rs,
        cx=np.zeros(nz),
        cy=np.zeros(nz),
        dz=4.0,
        dtheta=2.0 * math.pi / nt,
        dr=2.0,
        theta_wraps=True,
        slope_theta_rad=slopes,
        coherence_theta=np.full((nz, nt, nr), 0.9, dtype=np.float32),
    )
    est = estimate_spiral_outward_sense(slab)
    assert est.sense == "UNKNOWN"
    assert est.reject_reason is not None and "agreement" in est.reject_reason


def test_spiral_sense_rejects_unphysical_huge_dr_pherc1667_regression():
    """Regression: unphysical dr=-451.9 vx (PHerc1667 off-center artifact) must return UNKNOWN."""
    from curlwind.polar import PolarSlab

    nz, nt, nr = 12, 180, 200
    thetas = np.linspace(-math.pi, math.pi, nt, endpoint=False)
    rs = np.linspace(350.0, 549.0, nr)
    # Periodic radial sheets with spacing d_ref=18 vx
    ct = (0.5 + 0.5 * np.cos(2.0 * math.pi * rs[None, None, :] / 18.0)).astype(np.float32)
    ct = np.broadcast_to(ct, (nz, nt, nr)).copy()
    # Constant unphysical slope corresponding to dr_per_winding = -451.9 vx
    bad_slope = np.full((nz, nt, nr), -451.9 / (2.0 * math.pi), dtype=np.float32)
    slab = PolarSlab(
        ct=ct,
        zs=np.arange(nz, dtype=np.float64) * 4.0,
        thetas=thetas,
        rs=rs,
        cx=np.zeros(nz),
        cy=np.zeros(nz),
        dz=4.0,
        dtheta=2.0 * math.pi / nt,
        dr=1.0,
        theta_wraps=True,
        slope_theta_rad=bad_slope,
        coherence_theta=np.full((nz, nt, nr), 0.95, dtype=np.float32),
    )
    est = estimate_spiral_outward_sense(slab)
    assert est.sense == "UNKNOWN"
    assert est.reject_reason is not None and "physical_range" in est.reject_reason


def test_export_includes_spiral_outward_sense_metadata(tmp_path: Path):
    ray = CertifiedRay(
        iz=0, it=0, z=10.0, y0=50.0, x0=50.0, theta=0.0,
        r_crossings=np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
        levels=np.array([0, 1, 2, 3], dtype=np.int16),
        orig_indices=np.array([0, 1, 2, 3], dtype=np.int32),
        edge_confidences=np.array([0.9, 0.9, 0.9], dtype=np.float32),
    )
    sense_meta = {
        "sense": "CW",
        "dr_per_winding_signed": 20.4,
        "z_score": 42.0,
        "ring_agreement": 1.0,
        "n_rings": 12,
    }
    store_dir = tmp_path / "store"
    export_winding_inference_crossings(
        [ray], store_dir, spiral_outward_sense=sense_meta
    )
    ver = verify_winding_inference_store(store_dir)
    assert ver["num_rays"] == 1
    man = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["source_attributes"]["spiral_outward_sense"] == sense_meta


def test_official_villa_spiral_and_transform_sign_agreement():
    villa_dir = Path(__file__).resolve().parents[1] / "_scratch" / "villa_official"
    if not villa_dir.is_dir():
        pytest.skip("villa_official not present in _scratch")
    torch = pytest.importorskip("torch")
    pytest.importorskip("einops")
    pytest.importorskip("pyro")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    os.environ["FIT_SPIRAL_TRITON"] = "0"
    if str(villa_dir) not in sys.path:
        sys.path.insert(0, str(villa_dir))
    import sample_spiral
    from transforms import SpiralAndTransform

    Z, Y, X = 16, 256, 256
    cx, cy, dr_true = 128.0, 128.0, 20.0
    cfg = {
        "model_flow_voxel_resolution": 16,
        "model_flow_field_type": "cartesian",
        "model_linear_z_resolution": 48,
        "model_gap_expander_logit_resolution": 24,
        "model_gap_expander_num_windings": 12,
        "model_initial_dr_per_winding": dr_true,
        "model_gap_expander_lr_scale": 0.3,
    }
    umb_zyx = torch.tensor([[float(z), cy, cx] for z in range(-128, 144)], dtype=torch.float32, device="cuda")
    flow_min = torch.tensor([-128.0, -128.0, -128.0], dtype=torch.float32, device="cuda")
    flow_max = torch.tensor([144.0, 128.0, 128.0], dtype=torch.float32, device="cuda")
    zz, yy, xx = np.meshgrid(
        np.arange(Z, dtype=np.float32),
        np.arange(Y, dtype=np.float32),
        np.arange(X, dtype=np.float32),
        indexing="ij",
    )
    pts_zyx = torch.from_numpy(np.stack([zz, yy, xx], axis=-1)).cuda()
    umb = Umbilicus(zs=np.array([0.0, float(Z - 1)]), xs=np.array([cx, cx]), ys=np.array([cy, cy]))

    for sense in ("CW", "ACW"):
        model = SpiralAndTransform(
            flow_integration_steps=3,
            flow_integration_solver="rk4",
            flow_min_corner_zyx=flow_min,
            flow_max_corner_zyx=flow_max,
            umbilicus_zyx=umb_zyx,
            config=cfg,
            spiral_outward_sense=sense,
        ).cuda()
        with torch.no_grad():
            s2sp = model.get_slice_to_spiral_transform()
            sp = s2sp(pts_zyx.reshape(-1, 3))
            _th, _r, r_shifted = sample_spiral.get_theta_and_radii(sp[..., 1:], dr_true)
            w = (r_shifted / dr_true).reshape(Z, Y, X).cpu().numpy()
        ct_synth = (0.5 + 0.5 * np.cos(2.0 * np.pi * w)).astype(np.float32)
        slab = resample_to_polar(
            ct_synth, (0, 0, 0), umb,
            z_values=np.arange(2, Z - 2, 2, dtype=np.float64),
            theta_start=-math.pi, theta_end=math.pi, dtheta=2.0 * math.pi / 180.0,
            r_start=45.0, r_end=105.0, dr=0.5, theta_wraps=True,
        )
        estimate_local_slopes(slab, source_field=slab.ct)
        est = estimate_spiral_outward_sense(slab)
        assert est.sense == sense
        assert est.ring_agreement >= 0.95


def test_sample_lasagna_to_polar_matches_dense_resample(tmp_path: Path, monkeypatch):
    """Direct-to-polar coarse sampler must match load_lasagna_slab + resample_to_polar."""
    import curlwind.io_s3 as io_s3

    rng = np.random.default_rng(7)
    target_shape = (32, 128, 128)
    coarse_shape = (8, 32, 32)
    # Smooth field verifies exact cell-center coordinate alignment & decoding
    # without artificial double-trilinear smoothing error from white noise.
    cz_g, cy_g, cx_g = np.meshgrid(
        np.arange(coarse_shape[0], dtype=np.float32),
        np.arange(coarse_shape[1], dtype=np.float32),
        np.arange(coarse_shape[2], dtype=np.float32),
        indexing="ij",
    )
    raw = {
        "cos": np.clip(128 + 100 * np.sin(0.25 * cx_g + 0.15 * cy_g + 0.2 * cz_g), 1, 255).astype(np.uint8),
        "grad_mag": np.clip(40 + 4 * cx_g + 2 * cy_g + cz_g, 1, 255).astype(np.uint8),
        "nx": np.clip(128 + 80 * np.cos(0.1 * cx_g), 1, 255).astype(np.uint8),
        "ny": np.clip(128 + 80 * np.sin(0.1 * cy_g), 1, 255).astype(np.uint8),
    }
    manifest_doc = {
        "version": 2,
        "source_to_base": 1.0,
        "grad_mag_encode_scale": 1000.0,
        "grad_mag_factor": 0.25,
        "base_shape_zyx": list(target_shape),
        "groups": {k: {"zarr": f"{k}.zarr/0", "scaledown": 2, "channels": [k]} for k in raw},
    }

    class FakeVol:
        def __init__(self, url, **_kw):
            key = url.rsplit("/", 2)[-2].split(".")[0]
            self._arr = raw[key]
            self.shape = self._arr.shape

        def read_box(self, z0, z1, y0, y1, x0, x1):
            out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
            vz0, vz1 = max(0, z0), min(self.shape[0], z1)
            vy0, vy1 = max(0, y0), min(self.shape[1], y1)
            vx0, vx1 = max(0, x0), min(self.shape[2], x1)
            if vz0 < vz1 and vy0 < vy1 and vx0 < vx1:
                out[vz0 - z0 : vz1 - z0, vy0 - y0 : vy1 - y0, vx0 - x0 : vx1 - x0] = self._arr[vz0:vz1, vy0:vy1, vx0:vx1]
            return out

    monkeypatch.setattr(io_s3, "S3ZarrVolume", FakeVol)
    monkeypatch.setattr(
        io_s3,
        "fetch_url_bytes",
        lambda *_a, **_kw: json.dumps(manifest_doc).encode("utf-8"),
    )

    zs = np.array([10.0, 14.0, 18.0], dtype=np.float64)
    cx = np.full_like(zs, 64.0)
    cy = np.full_like(zs, 64.0)
    thetas = np.linspace(-math.pi, math.pi, 36, endpoint=False)
    rs = np.linspace(16.0, 44.0, 29)
    umb = Umbilicus(zs=np.array([0.0, 31.0]), xs=np.array([64.0, 64.0]), ys=np.array([64.0, 64.0]))

    # Direct-to-polar
    pol_direct = io_s3.sample_lasagna_to_polar(
        "https://example.invalid/test.lasagna.json",
        target_shape, zs, cy, cx, thetas, rs, cache_dir=tmp_path,
    )
    # Reference: dense Cartesian slab then polar resample
    z0, z1, y0, y1, x0, x1 = 8, 22, 16, 112, 16, 112
    las_dense = io_s3.load_lasagna_slab(
        "https://example.invalid/test.lasagna.json",
        target_shape, z0, z1, y0, y1, x0, x1, cache_dir=tmp_path,
    )
    ct_dummy = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.float32)
    slab_ref = resample_to_polar(
        ct_dummy, (z0, y0, x0), umb,
        z_values=zs, theta_start=-math.pi, theta_end=math.pi,
        dtheta=2.0 * math.pi / 36.0, r_start=16.0, r_end=44.0, dr=1.0,
        lasagna=las_dense, theta_wraps=True,
    )

    assert np.allclose(pol_direct["cos"], slab_ref.las_cos, atol=0.02)
    assert np.allclose(pol_direct["grad_mag"], slab_ref.las_grad_mag, atol=1e-3)
    assert float(np.max(np.abs(pol_direct["nr"] - slab_ref.las_nr))) < 0.02
    assert float(np.max(np.abs(pol_direct["ntheta"] - slab_ref.las_ntheta))) < 0.02
