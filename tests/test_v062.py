"""Regression tests for curlwind v0.6.2 (merge --z-range ROI filtering)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from curlwind.export_villa import (
    VerifiedCrossingStore,
    export_winding_inference_crossings,
    merge_winding_inference_stores,
    verify_winding_inference_store,
)
from curlwind.topology import CertifiedRay


def _make_rays(zs: list[float], *, theta_base: float = 0.0, n_cross: int = 4) -> list[CertifiedRay]:
    rays = []
    for i, z in enumerate(zs):
        rs = np.linspace(200.0, 200.0 + 20.0 * (n_cross - 1), n_cross, dtype=np.float32)
        rays.append(
            CertifiedRay(
                iz=i,
                it=i % 8,
                z=float(z),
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


def test_merge_z_range_balanced_and_cli(tmp_path: Path):
    s_wide = tmp_path / "wide_z"
    s_slab = tmp_path / "slab_z"
    # Wide store: 40 rays across z=[0, 400): 10 inside [100, 200), 30 outside
    wide_zs = (
        [float(z) for z in np.linspace(0.0, 90.0, 15)]
        + [float(z) for z in np.linspace(100.0, 195.0, 10)]
        + [float(z) for z in np.linspace(205.0, 395.0, 15)]
    )
    slab_zs = [float(z) for z in np.linspace(105.0, 190.0, 25)]

    export_winding_inference_crossings(_make_rays(wide_zs, theta_base=0.0), s_wide)
    export_winding_inference_crossings(_make_rays(slab_zs, theta_base=0.8), s_slab)

    out = tmp_path / "merged_roi"
    rep = merge_winding_inference_stores(
        [s_wide, s_slab],
        out,
        balance=True,
        z_range=(100.0, 200.0),
        seed=0,
    )
    assert rep["valid"] is True
    assert rep["num_rays"] == 20
    assert rep["num_crossings"] == 80
    assert [s["available_rays"] for s in rep["sources"]] == [10, 25]
    assert [s["retained_rays"] for s in rep["sources"]] == [10, 10]

    st = VerifiedCrossingStore(out, verify=True)
    assert st.manifest["source_attributes"]["z_range"] == [100.0, 200.0]
    first_idx = st.offset[:-1]
    last_idx = st.offset[1:] - 1
    z_f = st.origin[:, 0] + st.crossing_t[first_idx] * st.step[:, 0]
    z_l = st.origin[:, 0] + st.crossing_t[last_idx] * st.step[:, 0]
    assert np.all(np.maximum(z_f, z_l) >= 100.0)
    assert np.all(np.minimum(z_f, z_l) < 200.0)

    # CLI check
    out_cli = tmp_path / "merged_roi_cli"
    res = subprocess.run(
        [
            sys.executable, "-m", "curlwind.cli", "merge",
            "--stores", str(s_wide), str(s_slab),
            "--balance", "--z-range", "100", "200", "--seed", "3",
            "--out", str(out_cli),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    cli_rep = json.loads(res.stdout)
    assert cli_rep["valid"] is True
    assert cli_rep["num_rays"] == 20
    assert verify_winding_inference_store(out_cli)["valid"] is True


def test_merge_z_range_validation_and_empty_error(tmp_path: Path):
    s_a = tmp_path / "a"
    s_b = tmp_path / "b"
    export_winding_inference_crossings(_make_rays([10.0, 20.0, 30.0]), s_a)
    export_winding_inference_crossings(_make_rays([100.0, 110.0]), s_b)

    with pytest.raises(ValueError, match="z_lo < z_hi"):
        merge_winding_inference_stores([s_a, s_b], tmp_path / "bad", z_range=(50.0, 50.0))

    with pytest.raises(ValueError, match="0 rays"):
        merge_winding_inference_stores([s_a, s_b], tmp_path / "empty", balance=True, z_range=(90.0, 120.0))


def test_resample_to_polar_per_z_matches_full_3d_map_coordinates():
    from scipy.ndimage import map_coordinates

    from curlwind.io_s3 import Umbilicus
    from curlwind.polar import resample_to_polar

    rng = np.random.default_rng(123)
    ct_box = rng.integers(0, 255, size=(12, 48, 48), dtype=np.uint8)
    origin = (100, 0, 0)
    # Include below-range, exact boundary, interior fractional, exact top, and above-range z planes
    zs = np.array([99.5, 100.0, 102.3, 107.8, 111.0, 111.4], dtype=np.float64)
    umb = Umbilicus(zs=np.array([90.0, 120.0]), xs=np.array([24.0, 24.5]), ys=np.array([24.0, 23.5]))
    slab = resample_to_polar(
        ct_box,
        origin,
        umb,
        z_values=zs,
        theta_start=-0.5,
        theta_end=0.5,
        dtheta=0.25,
        r_start=4.0,
        r_end=14.0,
        dr=1.0,
    )

    cx, cy = umb.center_xy(zs)
    gz = np.broadcast_to((zs - origin[0])[:, None, None], slab.shape)
    gy = cy[:, None, None] + slab.rs[None, None, :] * np.sin(slab.thetas)[None, :, None] - origin[1]
    gx = cx[:, None, None] + slab.rs[None, None, :] * np.cos(slab.thetas)[None, :, None] - origin[2]
    ref = map_coordinates(
        ct_box.astype(np.float32),
        np.stack([gz, gy, gx], axis=0),
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.float32)

    assert np.allclose(slab.ct, ref, atol=1e-5)
    assert np.all(slab.ct[0] == 0.0)
    assert np.all(slab.ct[-1] == 0.0)


def test_local_zarr_volume_and_sample_lasagna_to_polar(tmp_path: Path, monkeypatch):
    from curlwind.io_s3 import S3ZarrVolume, sample_lasagna_to_polar

    # Ensure zero network calls occur when reading local Zarr v2 lasagna stores.
    import curlwind.io_s3 as io_mod

    def _no_network(*_a, **_kw):
        raise AssertionError("fetch_url_bytes must not be called for local Zarr v2 dirs")

    monkeypatch.setattr(io_mod, "fetch_url_bytes", _no_network)

    def _write_local_zarr(zdir: Path, arr_u8: np.ndarray) -> None:
        zdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "shape": list(arr_u8.shape),
            "chunks": list(arr_u8.shape),
            "dtype": "|u1",
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": "/",
            "compressor": None,
            "zarr_format": 2,
        }
        (zdir / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
        cp = zdir / "0" / "0" / "0"
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_bytes(np.ascontiguousarray(arr_u8).tobytes())

    shape = (8, 16, 16)
    _write_local_zarr(tmp_path / "cos.ome.zarr" / "0", np.full(shape, 255, dtype=np.uint8))      # decoded = +1.0
    _write_local_zarr(tmp_path / "grad_mag.ome.zarr" / "0", np.full(shape, 100, dtype=np.uint8)) # 100 * 0.25/1000 * 1.0 = 0.025
    _write_local_zarr(tmp_path / "nx.ome.zarr" / "0", np.full(shape, 255, dtype=np.uint8))       # +1.0
    _write_local_zarr(tmp_path / "ny.ome.zarr" / "0", np.full(shape, 128, dtype=np.uint8))       # 0.0

    manifest = {
        "version": 2,
        "source_to_base": 1.0,
        "grad_mag_encode_scale": 1000.0,
        "grad_mag_factor": 0.25,
        "base_shape_zyx": list(shape),
        "groups": {
            "cos": {"zarr": "cos.ome.zarr/0", "scaledown": 0, "channels": ["cos"]},
            "grad_mag": {"zarr": "grad_mag.ome.zarr/0", "scaledown": 0, "channels": ["grad_mag"]},
            "nx": {"zarr": "nx.ome.zarr/0", "scaledown": 0, "channels": ["nx"]},
            "ny": {"zarr": "ny.ome.zarr/0", "scaledown": 0, "channels": ["ny"]},
        },
    }
    mp = tmp_path / "local.lasagna.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")

    vol = S3ZarrVolume(str(tmp_path / "cos.ome.zarr" / "0"))
    box = vol.read_box(0, 4, 0, 4, 0, 4)
    assert box.shape == (4, 4, 4)
    assert np.all(box == 255)

    res = sample_lasagna_to_polar(
        str(mp),
        shape,
        zs=np.array([2.0, 4.0]),
        cy=np.array([8.0, 8.0]),
        cx=np.array([8.0, 8.0]),
        thetas=np.array([0.0]),
        rs=np.array([2.0, 4.0]),
    )
    assert np.all(res["cos_valid"])
    assert np.allclose(res["cos"], 1.0, atol=1e-5)
    assert np.allclose(res["grad_mag"], 0.025, atol=1e-5)
    assert np.all(res["norm_valid"])
    assert np.allclose(res["nr"], 1.0, atol=1e-5)
    assert np.allclose(res["ntheta"], 0.0, atol=1e-5)
