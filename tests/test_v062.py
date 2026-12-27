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
