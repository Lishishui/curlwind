"""Contract tests matching villa/spiral-fitting/winding_supervision.py byte-for-byte."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from curlwind.export_villa import (
    ARTIFACT_TYPE,
    FORMAT_VERSION,
    VerifiedCrossingStore,
    export_vc3d_point_collections,
    export_winding_inference_crossings,
    verify_winding_inference_store,
)
from curlwind.topology import CertifiedRay, SameWindingTrack


def _sample_rays() -> list[CertifiedRay]:
    return [
        CertifiedRay(
            iz=0,
            it=0,
            z=100.0,
            y0=500.0,
            x0=600.0,
            theta=0.25,
            r_crossings=np.array([120.5, 132.2, 144.8, 156.1], dtype=np.float32),
            levels=np.array([0, 1, 2, 3], dtype=np.int16),
            orig_indices=np.array([0, 1, 2, 3], dtype=np.int32),
            edge_confidences=np.array([0.92, 0.89, 0.94], dtype=np.float32),
        ),
        CertifiedRay(
            iz=1,
            it=5,
            z=102.0,
            y0=501.0,
            x0=599.0,
            theta=1.10,
            r_crossings=np.array([110.0, 121.5, 133.0], dtype=np.float32),
            levels=np.array([0, 1, 2], dtype=np.int16),
            orig_indices=np.array([2, 3, 4], dtype=np.int32),
            edge_confidences=np.array([0.85, 0.88], dtype=np.float32),
        ),
    ]


def test_export_and_verify_native_villa_store(tmp_path: Path) -> None:
    store_dir = tmp_path / "crossings_store"
    rays = _sample_rays()
    manifest = export_winding_inference_crossings(
        rays,
        store_dir,
        coord_scale=4.0,
        extra_metadata={"scroll": "PHercTest"},
    )
    assert manifest["artifact_type"] == ARTIFACT_TYPE
    assert manifest["format_version"] == FORMAT_VERSION
    assert manifest["coordinate_order"] == "zyx"
    assert manifest["num_rays"] == 2
    assert manifest["num_crossings"] == 7

    def z_to_umb_yx(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return np.stack([np.full_like(z, 2000.0), np.full_like(z, 2400.0)], axis=-1)

    report = verify_winding_inference_store(store_dir, z_to_umbilicus_yx=z_to_umb_yx)
    assert report["valid"] is True
    assert report["num_inward_rays"] == 0
    assert report["sample_adjacent_min_target"] == pytest.approx(1.0)
    assert report["sample_adjacent_max_target"] == pytest.approx(1.0)

    store = VerifiedCrossingStore(store_dir, verify=True, z_to_umbilicus_yx=z_to_umb_yx)
    pts, tgt = store.sample_relative(32, min_delta=2, max_delta=3, seed=7)
    assert pts.shape == (32, 2, 3)
    assert np.all((tgt == 2.0) | (tgt == 3.0))


def test_checksum_and_fingerprint_tamper_detection(tmp_path: Path) -> None:
    store_dir = tmp_path / "store"
    export_winding_inference_crossings(_sample_rays(), store_dir)

    # Corrupt crossing_t.npy
    ct_path = store_dir / "shard_0000" / "crossing_t.npy"
    raw = bytearray(ct_path.read_bytes())
    raw[-1] ^= 0xFF
    ct_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="checksum mismatch"):
        VerifiedCrossingStore(store_dir, verify=True)

    # Fresh store: tamper manifest field -> fingerprint mismatch
    store_dir2 = tmp_path / "store2"
    export_winding_inference_crossings(_sample_rays(), store_dir2)
    mp = store_dir2 / "manifest.json"
    doc = json.loads(mp.read_text(encoding="utf-8"))
    doc["num_rays"] = 999
    mp.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        VerifiedCrossingStore(store_dir2, verify=True)


def test_vc3d_point_collections_export(tmp_path: Path) -> None:
    tracks = [
        SameWindingTrack(
            track_id=0,
            points_zyx=np.array(
                [[100.0, 500.0, 720.0], [100.0, 502.0, 720.0], [100.0, 504.0, 719.8]],
                dtype=np.float32,
            ),
            iz_indices=np.array([0, 0, 0], dtype=np.int32),
            it_indices=np.array([0, 1, 2], dtype=np.int32),
            min_confidence=0.91,
        )
    ]
    out_json = tmp_path / "pcls.json"
    stats = export_vc3d_point_collections(_sample_rays(), tracks, out_json, coord_scale=2.0)
    assert stats["num_relative_collections"] == 2
    assert stats["num_same_winding_collections"] == 1
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(doc["collections"]) == 3
    rel_col = doc["collections"]["1"]
    assert rel_col["metadata"]["constraint_type"] == "relative_winding"
    assert rel_col["metadata"]["winding_is_absolute"] is False
    assert all("wind_a" in p for p in rel_col["points"].values())
    same_col = doc["collections"]["3"]
    assert same_col["metadata"]["constraint_type"] == "same_winding"
    assert all(p.get("wind_a") is None for p in same_col["points"].values())


def test_multi_shard_export_and_verify(tmp_path: Path) -> None:
    store_dir = tmp_path / "sharded_store"
    manifest = export_winding_inference_crossings(
        _sample_rays(), store_dir, max_rays_per_shard=1
    )
    assert len(manifest["shards"]) == 2
    assert [s["name"] for s in manifest["shards"]] == ["shard_0000", "shard_0001"]
    assert manifest["num_rays"] == 2
    assert manifest["num_crossings"] == 7

    report = verify_winding_inference_store(store_dir)
    assert report["valid"] is True
    assert report["num_rays"] == 2
    assert report["num_crossings"] == 7

    store = VerifiedCrossingStore(store_dir, verify=True)
    pts, tgt = store.sample_relative(24, min_delta=2, max_delta=2, seed=3)
    assert pts.shape == (24, 2, 3)
    assert np.all(tgt == 2.0)
