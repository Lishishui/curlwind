"""Tests for exact lasagna uint8 decoding matching villa/spiral-fitting/losses.py."""

from __future__ import annotations

import numpy as np
import pytest

from curlwind.io_s3 import (
    decode_lasagna_grad_mag,
    decode_lasagna_unit,
    transform_umbilicus_points,
)


def test_decode_lasagna_unit_exact() -> None:
    raw = np.array([0, 1, 128, 255], dtype=np.uint8)
    val, valid = decode_lasagna_unit(raw)
    assert valid.tolist() == [False, True, True, True]
    assert val[0] == 0.0
    assert val[1] == pytest.approx(-1.0)
    assert val[2] == pytest.approx(0.0)
    assert val[3] == pytest.approx(1.0)


def test_decode_lasagna_grad_mag_pherc1667_scale() -> None:
    # PHerc1667 lasagna.json: factor=0.25, encode_scale=1000.0; L2 target scale=4.0
    raw = np.array([0, 50, 100, 200], dtype=np.uint8)
    dens, valid = decode_lasagna_grad_mag(
        raw, grad_mag_factor=0.25, grad_mag_encode_scale=1000.0, target_voxel_to_base_scale=4.0
    )
    assert valid.tolist() == [False, True, True, True]
    assert dens[0] == 0.0
    assert dens[1] == pytest.approx(0.05)   # period = 20 L2 vx
    assert dens[2] == pytest.approx(0.10)   # period = 10 L2 vx
    assert dens[3] == pytest.approx(0.20)   # period = 5 L2 vx


def test_affine_umbilicus_transform() -> None:
    pts = [
        {"x": 100.0, "y": 200.0, "z": 1000.0},
        {"x": 100.0, "y": 200.0, "z": 200.0},
    ]
    mat = [
        [0.25, 0.0, 0.0, 10.0],
        [0.0, 0.25, 0.0, 20.0],
        [0.0, 0.0, 0.5, 5.0],
    ]
    umb = transform_umbilicus_points(pts, mat)
    assert umb.zs.tolist() == pytest.approx([105.0, 505.0])
    assert umb.center_xy(105.0) == pytest.approx((35.0, 70.0))
    assert umb.center_xy(505.0) == pytest.approx((35.0, 70.0))
