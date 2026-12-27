"""Byte-for-byte native exporter & verifier for villa/spiral-fitting winding_inference_crossings v1.

Matches ScrollPrize/villa/spiral-fitting/winding_supervision.py and
export_spiral_supervision.py exactly:
  - artifact_type = "winding_inference_crossings"
  - format_version = 1
  - coordinate_order = "zyx"
  - canonical JSON SHA-256 fingerprint (sort_keys=True, separators=(",", ":"))
  - per-array SHA-256, shape, dtype descriptors inside shard manifest
  - outward ray_orientation check matching spiral-fitting's INWARD_RAY_TREND = -0.5

Also exports VC3D / spiral-fitting point-collection JSON (relative and same-winding).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .topology import CertifiedRay, SameWindingTrack

ARTIFACT_TYPE = "winding_inference_crossings"
FORMAT_VERSION = 1
INWARD_RAY_TREND = -0.5


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_fingerprint(manifest: Dict[str, Any]) -> str:
    identity_view = copy.deepcopy(manifest)
    identity_view.pop("fingerprint", None)
    identity_view.pop("elapsed_seconds", None)
    identity_view.pop("export_workers", None)
    identity_view.pop("rays_per_task", None)
    for shard in identity_view.get("shards", []):
        shard.pop("elapsed_seconds", None)
    return _canonical_digest(identity_view)


def _save_array(shard_dir: Path, name: str, arr: np.ndarray) -> Dict[str, Any]:
    fname = f"{name}.npy"
    fpath = shard_dir / fname
    np.save(fpath, arr, allow_pickle=False)
    return {
        "file": fname,
        "shape": [int(d) for d in arr.shape],
        "dtype": np.dtype(arr.dtype).str,
        "sha256": _sha256(fpath),
    }


def _load_array(shard_dir: Path, description: Dict[str, Any], *, verify: bool = True) -> np.ndarray:
    path = shard_dir / description["file"]
    if verify and _sha256(path) != description["sha256"]:
        raise ValueError(f"winding-inference array checksum mismatch: {path}")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(arr.shape) != list(description["shape"]):
        raise ValueError(f"winding-inference array shape mismatch: {path}")
    if np.dtype(arr.dtype).str != str(description["dtype"]):
        raise ValueError(f"winding-inference array dtype mismatch: {path}")
    return np.asarray(arr)


def ray_orientation(
    origin: np.ndarray,
    step: np.ndarray,
    crossing_t: np.ndarray,
    offset: np.ndarray,
    z_to_umbilicus_yx: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Exact port of spiral-fitting/winding_supervision.py ray_orientation()."""
    origin = np.asarray(origin, dtype=np.float64)
    step = np.asarray(step, dtype=np.float64)
    crossing_t = np.asarray(crossing_t, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.int64)
    sign = np.ones(len(origin), dtype=np.float32)
    first = offset[:-1]
    last = offset[1:] - 1
    rays = np.flatnonzero(last > first)
    if not len(rays):
        return sign

    def radius(t: np.ndarray) -> np.ndarray:
        points = origin[rays] + t[:, None] * step[rays]
        centre = np.asarray(z_to_umbilicus_yx(points[:, 0]), dtype=np.float64)
        return np.linalg.norm(points[:, 1:] - centre, axis=-1)

    t_first = crossing_t[first[rays]]
    t_last = crossing_t[last[rays]]
    span = (t_last - t_first) * np.linalg.norm(step[rays], axis=-1)
    trend = (radius(t_last) - radius(t_first)) / np.maximum(span, 1e-9)
    sign[rays[trend < INWARD_RAY_TREND]] = -1.0
    return sign


def export_winding_inference_crossings(
    rays: Sequence[CertifiedRay],
    output_dir: str | Path,
    *,
    shard_name: str = "shard_0000",
    max_rays_per_shard: Optional[int] = None,
    coordinate_space: str = "reference zarr scale-0 voxels",
    coord_scale: float = 1.0,
    source_cache: str = "curlwind",
    spiral_outward_sense: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """Export certified rays as a villa-native winding_inference_crossings v1 store.

    When ``max_rays_per_shard`` is set, rays are split across ``shard_0000``,
    ``shard_0001``, ... matching ScrollPrize/villa multi-shard concatenation.
    """
    t0 = time.monotonic()
    out = Path(output_dir).resolve()
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Output store already exists: {out}")
        shutil.rmtree(out)

    tmp = out.parent / f".{out.name}.tmp.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    valid_rays = [r for r in rays if r.r_crossings.size >= 2]
    if max_rays_per_shard is not None and max_rays_per_shard > 0 and len(valid_rays) > max_rays_per_shard:
        groups = [
            (f"shard_{idx:04d}", valid_rays[i : i + max_rays_per_shard])
            for idx, i in enumerate(range(0, len(valid_rays), max_rays_per_shard))
        ]
    else:
        groups = [(shard_name, valid_rays)]

    shard_manifests: List[Dict[str, Any]] = []
    all_conf_list: List[np.ndarray] = []
    total_rays = 0
    total_crossings = 0
    cs = float(coord_scale)

    for s_name, s_rays in groups:
        t_s = time.monotonic()
        shard_dir = tmp / s_name
        shard_dir.mkdir(parents=True, exist_ok=True)
        n_rays = len(s_rays)
        origins = np.empty((n_rays, 3), dtype=np.float32)
        steps = np.empty((n_rays, 3), dtype=np.float32)
        offsets = np.zeros(n_rays + 1, dtype=np.int64)
        seed_w = np.zeros(n_rays, dtype=np.int16)

        t_list: List[np.ndarray] = []
        lv_list: List[np.ndarray] = []
        cursor = 0
        for i, r in enumerate(s_rays):
            origins[i, 0] = r.z * cs
            origins[i, 1] = r.y0 * cs
            origins[i, 2] = r.x0 * cs
            steps[i, 0] = 0.0
            steps[i, 1] = float(np.sin(r.theta))
            steps[i, 2] = float(np.cos(r.theta))
            t_vals = (r.r_crossings.astype(np.float64) * cs).astype(np.float32)
            if np.any(np.diff(t_vals) <= 0.0):
                raise ValueError(f"Ray {i} in {s_name} has non-ascending crossing_t values")
            lv_vals = r.levels.astype(np.int16)
            if np.any(np.diff(lv_vals) <= 0):
                raise ValueError(f"Ray {i} in {s_name} has non-ascending crossing_level values")
            t_list.append(t_vals)
            lv_list.append(lv_vals)
            all_conf_list.append(r.edge_confidences.astype(np.float32))
            cursor += int(t_vals.size)
            offsets[i + 1] = cursor

        crossing_t = np.concatenate(t_list) if t_list else np.empty(0, dtype=np.float32)
        crossing_level = np.concatenate(lv_list) if lv_list else np.empty(0, dtype=np.int16)
        arrays = {
            "ray_origin_zyx": _save_array(shard_dir, "ray_origin_zyx", origins),
            "ray_step_zyx": _save_array(shard_dir, "ray_step_zyx", steps),
            "crossing_offsets": _save_array(shard_dir, "crossing_offsets", offsets),
            "crossing_t": _save_array(shard_dir, "crossing_t", crossing_t),
            "crossing_level": _save_array(shard_dir, "crossing_level", crossing_level),
            "seed_winding": _save_array(shard_dir, "seed_winding", seed_w),
        }
        lengths = np.diff(offsets)
        sm = {
            "name": s_name,
            "source_signature": {"generator": "curlwind", "coord_scale": cs},
            "num_source_rays": int(n_rays),
            "num_available_rays": int(n_rays),
            "num_retained_rays": int(n_rays),
            "num_crossings": int(crossing_t.size),
            "crossings_per_ray": {
                "min": int(lengths.min()) if lengths.size else 0,
                "median": float(np.median(lengths)) if lengths.size else 0.0,
                "max": int(lengths.max()) if lengths.size else 0,
            },
            "elapsed_seconds": float(time.monotonic() - t_s),
            "arrays": arrays,
        }
        (shard_dir / "manifest.json").write_text(
            json.dumps(sm, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        shard_manifests.append(sm)
        total_rays += n_rays
        total_crossings += int(crossing_t.size)

    edge_conf = np.concatenate(all_conf_list) if all_conf_list else np.empty(0, dtype=np.float32)
    elapsed = time.monotonic() - t0
    source_attrs: Dict[str, Any] = {
        "generator": "curlwind",
        "coord_scale": cs,
        "method": "discrete_burgers_loop_closure_v2",
    }
    if spiral_outward_sense is not None:
        source_attrs["spiral_outward_sense"] = spiral_outward_sense
    if extra_metadata:
        source_attrs.update(extra_metadata)

    manifest: Dict[str, Any] = {
        "artifact_type": ARTIFACT_TYPE,
        "format_version": FORMAT_VERSION,
        "coordinate_order": "zyx",
        "coordinate_space": coordinate_space,
        "source_cache": source_cache,
        "source_identity": _canonical_digest(source_attrs),
        "source_attributes": source_attrs,
        "num_rays": int(total_rays),
        "num_crossings": int(total_crossings),
        "shards": shard_manifests,
        "elapsed_seconds": float(elapsed),
    }
    manifest["fingerprint"] = _manifest_fingerprint(manifest)
    (tmp / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    np.save(tmp / "curlwind_edge_confidence.npy", edge_conf, allow_pickle=False)

    os.replace(tmp, out)
    return manifest


class VerifiedCrossingStore:
    """Pure-NumPy faithful equivalent of villa/spiral-fitting WindingInferenceStore."""

    def __init__(
        self,
        path: str | Path,
        *,
        verify: bool = True,
        z_to_umbilicus_yx: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        root = Path(path).resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"winding-inference manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("artifact_type") != ARTIFACT_TYPE:
            raise ValueError(f"not a winding-inference crossing store: {root}")
        if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
            raise ValueError(f"unsupported format_version: {manifest.get('format_version')!r}")
        if manifest.get("coordinate_order") != "zyx":
            raise ValueError("winding-inference coordinates must use zyx order")
        if manifest.get("fingerprint") != _manifest_fingerprint(manifest):
            raise ValueError("winding-inference manifest fingerprint mismatch")

        origins, steps, ts, lvs, sws = [], [], [], [], []
        offsets = [np.array([0], dtype=np.int64)]
        c_base = 0
        for shard in manifest["shards"]:
            sd = root / shard["name"]
            arrs = shard["arrays"]
            o = _load_array(sd, arrs["ray_origin_zyx"], verify=verify)
            s = _load_array(sd, arrs["ray_step_zyx"], verify=verify)
            ct = _load_array(sd, arrs["crossing_t"], verify=verify)
            cl = _load_array(sd, arrs["crossing_level"], verify=verify)
            sw = _load_array(sd, arrs["seed_winding"], verify=verify)
            lo = _load_array(sd, arrs["crossing_offsets"], verify=verify)
            if len(sw) != len(o):
                raise ValueError(f"seed/ray count mismatch in {sd}")
            origins.append(o)
            steps.append(s)
            ts.append(ct)
            lvs.append(cl)
            sws.append(sw)
            offsets.append(lo[1:].astype(np.int64) + c_base)
            c_base += int(lo[-1])

        self.manifest = manifest
        self.origin = np.concatenate(origins).astype(np.float32) if origins else np.empty((0, 3), np.float32)
        self.step = np.concatenate(steps).astype(np.float32) if steps else np.empty((0, 3), np.float32)
        self.crossing_t = np.concatenate(ts).astype(np.float32) if ts else np.empty(0, np.float32)
        self.crossing_level = np.concatenate(lvs).astype(np.int32) if lvs else np.empty(0, np.int32)
        self.seed_winding = np.concatenate(sws).astype(np.int16) if sws else np.empty(0, np.int16)
        self.offset = np.concatenate(offsets)
        if len(self.offset) != len(self.origin) + 1 or int(self.offset[-1]) != len(self.crossing_t):
            raise ValueError("winding-inference crossing offsets disagree with arrays")
        if len(self.crossing_t) != len(self.crossing_level):
            raise ValueError("crossing_t and crossing_level lengths disagree")
        if int(manifest["num_rays"]) != len(self.origin):
            raise ValueError("manifest num_rays mismatch")
        if int(manifest["num_crossings"]) != len(self.crossing_t):
            raise ValueError("manifest num_crossings mismatch")

        self.length = self.offset[1:] - self.offset[:-1]
        if z_to_umbilicus_yx is not None:
            self.orientation = ray_orientation(
                self.origin, self.step, self.crossing_t, self.offset, z_to_umbilicus_yx
            )
        else:
            self.orientation = np.ones(len(self.origin), dtype=np.float32)
        self.num_inward_rays = int((self.orientation < 0).sum())

    def all_pairs(
        self,
        *,
        min_delta: int = 1,
        max_delta: Optional[int] = None,
        max_pairs: Optional[int] = None,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (points (P, 2, 3) float32 zyx, target_delta_w (P,) float32)."""
        pts_a, pts_b, tgts = [], [], []
        for r in range(len(self.origin)):
            s0, s1 = int(self.offset[r]), int(self.offset[r + 1])
            L = s1 - s0
            if L < min_delta + 1:
                continue
            o = self.origin[r]
            st = self.step[r]
            sgn = float(self.orientation[r])
            ts = self.crossing_t[s0:s1]
            lv = self.crossing_level[s0:s1]
            for i in range(L):
                j_lo = i + min_delta
                j_hi = L if max_delta is None else min(L, i + max_delta + 1)
                if j_lo >= j_hi:
                    continue
                for j in range(j_lo, j_hi):
                    pts_a.append(o + ts[i] * st)
                    pts_b.append(o + ts[j] * st)
                    tgts.append((lv[j] - lv[i]) * sgn)
        if not pts_a:
            return np.empty((0, 2, 3), np.float32), np.empty(0, np.float32)
        pa = np.asarray(pts_a, dtype=np.float32)
        pb = np.asarray(pts_b, dtype=np.float32)
        tg = np.asarray(tgts, dtype=np.float32)
        if max_pairs is not None and len(tg) > max_pairs:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(tg), size=max_pairs, replace=False)
            pa, pb, tg = pa[idx], pb[idx], tg[idx]
        return np.stack([pa, pb], axis=1), tg

    def sample_adjacent(self, count: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        elig = np.flatnonzero(self.length >= 2)
        if elig.size == 0 or count <= 0:
            return np.empty((0, 2, 3), np.float32), np.empty(0, np.float32)
        rays = elig[rng.integers(0, elig.size, size=count)]
        starts = np.floor(rng.random(count) * (self.length[rays] - 1)).astype(np.int64)
        return self._materialize(rays, starts, starts + 1)

    def sample_relative(
        self, count: int, min_delta: int, max_delta: int, seed: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        elig = np.flatnonzero(self.length >= min_delta + 1)
        if elig.size == 0 or count <= 0:
            return np.empty((0, 2, 3), np.float32), np.empty(0, np.float32)
        rays = elig[rng.integers(0, elig.size, size=count)]
        lengths = self.length[rays]
        hi = np.minimum(lengths - 1, max_delta)
        sep = min_delta + np.floor(rng.random(count) * (hi - min_delta + 1)).astype(np.int64)
        starts = np.floor(rng.random(count) * (lengths - sep)).astype(np.int64)
        return self._materialize(rays, starts, starts + sep)

    def _materialize(self, rays: np.ndarray, first: np.ndarray, second: np.ndarray):
        f_flat = self.offset[rays] + first
        s_flat = self.offset[rays] + second
        tf = self.crossing_t[f_flat][:, None]
        ts = self.crossing_t[s_flat][:, None]
        p0 = self.origin[rays] + tf * self.step[rays]
        p1 = self.origin[rays] + ts * self.step[rays]
        tg = (self.crossing_level[s_flat] - self.crossing_level[f_flat]).astype(np.float32) * self.orientation[rays]
        return np.stack([p0, p1], axis=1).astype(np.float32), tg.astype(np.float32)


def _subset_store_arrays(
    store: VerifiedCrossingStore, keep_idx: np.ndarray
) -> Dict[str, np.ndarray]:
    """Extract a ray-index subset preserving CSR crossing alignment and seed_winding."""
    keep = np.asarray(keep_idx, dtype=np.int64)
    if keep.size == 0:
        return {
            "origin": np.empty((0, 3), dtype=np.float32),
            "step": np.empty((0, 3), dtype=np.float32),
            "offset": np.array([0], dtype=np.int64),
            "crossing_t": np.empty(0, dtype=np.float32),
            "crossing_level": np.empty(0, dtype=np.int16),
            "seed_winding": np.empty(0, dtype=np.int16),
        }
    lo = store.offset
    lens = lo[keep + 1] - lo[keep]
    total_c = int(lens.sum())
    ct_out = np.empty(total_c, dtype=np.float32)
    lv_out = np.empty(total_c, dtype=np.int16)
    pos = 0
    for ri, length in zip(keep.tolist(), lens.tolist()):
        a, b = int(lo[ri]), int(lo[ri + 1])
        ct_out[pos : pos + length] = store.crossing_t[a:b]
        lv_out[pos : pos + length] = store.crossing_level[a:b].astype(np.int16, copy=False)
        pos += length
    offs_out = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(lens, dtype=np.int64)])
    return {
        "origin": store.origin[keep].astype(np.float32, copy=False),
        "step": store.step[keep].astype(np.float32, copy=False),
        "offset": offs_out,
        "crossing_t": ct_out,
        "crossing_level": lv_out,
        "seed_winding": store.seed_winding[keep].astype(np.int16, copy=False),
    }


def merge_winding_inference_stores(
    store_dirs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    weights: Optional[Sequence[float]] = None,
    balance: bool = False,
    max_rays_per_store: Optional[int] = None,
    max_total_rays: Optional[int] = None,
    max_rays_per_shard: Optional[int] = None,
    seed: int = 0,
    z_range: Optional[Tuple[float, float]] = None,
    verify_inputs: bool = True,
    overwrite: bool = True,
    z_to_umbilicus_yx: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Merge multiple native ``winding_inference_crossings`` v1 stores into one verified store.

    Preserves ray-crossing CSR alignment, ``seed_winding``, per-array SHA-256 checksums,
    and canonical manifest ``fingerprint``. Supports exact equal balancing (``balance=True``)
    or proportional subsampling (``weights=[...]``) without upsampling/duplicating rays.
    When ``z_range=(z_lo, z_hi)`` is supplied, only rays with >= 2 crossings whose crossing
    z-span overlaps ``[z_lo, z_hi)`` are eligible.
    """
    if not store_dirs:
        raise ValueError("store_dirs must contain at least one store directory")
    if balance and weights is not None:
        raise ValueError("Pass either balance=True or weights=..., not both")
    z_bounds: Optional[Tuple[float, float]] = None
    if z_range is not None:
        z_lo, z_hi = float(z_range[0]), float(z_range[1])
        if not (math.isfinite(z_lo) and math.isfinite(z_hi) and z_lo < z_hi):
            raise ValueError(f"z_range must be finite with z_lo < z_hi, got {z_range!r}")
        z_bounds = (z_lo, z_hi)

    paths = [Path(p).resolve() for p in store_dirs]
    stores = [VerifiedCrossingStore(p, verify=verify_inputs) for p in paths]
    eligible_lists: List[np.ndarray] = []
    for st in stores:
        if z_bounds is not None:
            if len(st.origin) == 0:
                eligible = np.empty(0, dtype=np.int64)
            else:
                z_lo, z_hi = z_bounds
                first_idx = st.offset[:-1]
                last_idx = np.maximum(st.offset[1:] - 1, first_idx)
                z_f = st.origin[:, 0] + st.crossing_t[first_idx] * st.step[:, 0]
                z_l = st.origin[:, 0] + st.crossing_t[last_idx] * st.step[:, 0]
                eligible = np.flatnonzero(
                    (np.maximum(z_f, z_l) >= z_lo)
                    & (np.minimum(z_f, z_l) < z_hi)
                    & (st.length >= 2)
                )
        else:
            eligible = np.arange(len(st.origin), dtype=np.int64)
        eligible_lists.append(eligible)
    counts = [int(el.size) for el in eligible_lists]

    if any(c == 0 for c in counts) and (balance or weights is not None):
        raise ValueError("Cannot balance or apply weights when an input store has 0 rays")

    if weights is not None:
        if len(weights) != len(stores):
            raise ValueError(f"Expected {len(stores)} weights, got {len(weights)}")
        w_arr = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr <= 0.0):
            raise ValueError("weights must be finite and strictly positive")
        w_norm = w_arr / w_arr.sum()
        # Largest feasible total without upsampling any input store.
        max_feasible = min(c / w for c, w in zip(counts, w_norm.tolist()))
        if max_rays_per_store is not None:
            max_feasible = min(max_feasible, float(max_rays_per_store) / float(w_norm.max()))
        if max_total_rays is not None:
            max_feasible = min(max_feasible, float(max_total_rays))
        targets = [max(0, min(c, int(math.floor(max_feasible * w)))) for c, w in zip(counts, w_norm.tolist())]
    elif balance:
        cap = min(counts)
        if max_rays_per_store is not None:
            cap = min(cap, int(max_rays_per_store))
        if max_total_rays is not None:
            cap = min(cap, int(max_total_rays) // len(stores))
        targets = [cap for _ in counts]
    else:
        targets = [
            min(c, int(max_rays_per_store)) if max_rays_per_store is not None else c
            for c in counts
        ]
        if max_total_rays is not None and sum(targets) > int(max_total_rays):
            tot = sum(targets)
            scale = float(max_total_rays) / float(tot)
            targets = [int(math.floor(t * scale)) for t in targets]

    rng = np.random.default_rng(int(seed))
    source_chunks: List[Tuple[str, Dict[str, np.ndarray]]] = []
    source_meta: List[Dict[str, Any]] = []
    for idx, (p, st, eligible, n_avail, n_keep) in enumerate(zip(paths, stores, eligible_lists, counts, targets)):
        if n_keep >= n_avail:
            keep = eligible
        else:
            keep = eligible[np.sort(rng.choice(n_avail, size=n_keep, replace=False))]
        chunk = _subset_store_arrays(st, keep)
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", p.name).strip("_") or f"src{idx}"
        source_chunks.append((f"shard_{idx:04d}_{safe_name}", chunk))
        source_meta.append(
            {
                "name": p.name,
                "path": str(p),
                "input_fingerprint": st.manifest.get("fingerprint"),
                "available_rays": int(n_avail),
                "retained_rays": int(len(keep)),
                "retained_crossings": int(len(chunk["crossing_t"])),
            }
        )

    # Optionally re-shard across max_rays_per_shard
    shard_groups: List[Tuple[str, Dict[str, np.ndarray]]] = []
    if max_rays_per_shard is not None and int(max_rays_per_shard) > 0:
        cap = int(max_rays_per_shard)
        # Concatenate once in order, then slice into uniform shards
        all_o = np.concatenate([c["origin"] for _, c in source_chunks], axis=0)
        all_s = np.concatenate([c["step"] for _, c in source_chunks], axis=0)
        all_ct = np.concatenate([c["crossing_t"] for _, c in source_chunks], axis=0)
        all_lv = np.concatenate([c["crossing_level"] for _, c in source_chunks], axis=0)
        all_sw = np.concatenate([c["seed_winding"] for _, c in source_chunks], axis=0)
        offs = [np.array([0], dtype=np.int64)]
        cb = 0
        for _, c in source_chunks:
            offs.append(c["offset"][1:] + cb)
            cb += int(c["offset"][-1])
        all_off = np.concatenate(offs)
        n_all = len(all_o)
        for s_idx, r0 in enumerate(range(0, n_all, cap)):
            r1 = min(n_all, r0 + cap)
            c0, c1 = int(all_off[r0]), int(all_off[r1])
            shard_groups.append(
                (
                    f"shard_{s_idx:04d}",
                    {
                        "origin": all_o[r0:r1],
                        "step": all_s[r0:r1],
                        "offset": all_off[r0 : r1 + 1] - c0,
                        "crossing_t": all_ct[c0:c1],
                        "crossing_level": all_lv[c0:c1],
                        "seed_winding": all_sw[r0:r1],
                    },
                )
            )
    else:
        shard_groups = source_chunks

    t0 = time.monotonic()
    out = Path(output_dir).resolve()
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Output store already exists: {out}")
        shutil.rmtree(out)
    tmp = out.parent / f".{out.name}.tmp.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    coord_space = stores[0].manifest.get("coordinate_space", "reference zarr scale-0 voxels")
    shard_manifests: List[Dict[str, Any]] = []
    total_rays = 0
    total_crossings = 0
    for s_name, chunk in shard_groups:
        sd = tmp / s_name
        sd.mkdir(parents=True, exist_ok=True)
        arrays = {
            "ray_origin_zyx": _save_array(sd, "ray_origin_zyx", chunk["origin"]),
            "ray_step_zyx": _save_array(sd, "ray_step_zyx", chunk["step"]),
            "crossing_offsets": _save_array(sd, "crossing_offsets", chunk["offset"]),
            "crossing_t": _save_array(sd, "crossing_t", chunk["crossing_t"]),
            "crossing_level": _save_array(sd, "crossing_level", chunk["crossing_level"]),
            "seed_winding": _save_array(sd, "seed_winding", chunk["seed_winding"]),
        }
        lengths = np.diff(chunk["offset"])
        nr = int(len(chunk["origin"]))
        nc = int(len(chunk["crossing_t"]))
        sm = {
            "name": s_name,
            "source_signature": {"generator": "curlwind.merge"},
            "num_source_rays": nr,
            "num_available_rays": nr,
            "num_retained_rays": nr,
            "num_crossings": nc,
            "crossings_per_ray": {
                "min": int(lengths.min()) if lengths.size else 0,
                "median": float(np.median(lengths)) if lengths.size else 0.0,
                "max": int(lengths.max()) if lengths.size else 0,
            },
            "arrays": arrays,
        }
        (sd / "manifest.json").write_text(json.dumps(sm, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        shard_manifests.append(sm)
        total_rays += nr
        total_crossings += nc

    source_attrs: Dict[str, Any] = {
        "generator": "curlwind.merge_winding_inference_stores",
        "balance": bool(balance),
        "weights": [float(w) for w in weights] if weights is not None else None,
        "seed": int(seed),
        "sources": source_meta,
    }
    if z_bounds is not None:
        source_attrs["z_range"] = [float(z_bounds[0]), float(z_bounds[1])]
    manifest: Dict[str, Any] = {
        "artifact_type": ARTIFACT_TYPE,
        "format_version": FORMAT_VERSION,
        "coordinate_order": "zyx",
        "coordinate_space": coord_space,
        "source_cache": f"merged({len(source_meta)} stores, seed={int(seed)}, balance={bool(balance)})",
        "source_identity": _canonical_digest(source_attrs),
        "source_attributes": source_attrs,
        "num_rays": int(total_rays),
        "num_crossings": int(total_crossings),
        "shards": shard_manifests,
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    manifest["fingerprint"] = _manifest_fingerprint(manifest)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out)

    ver = verify_winding_inference_store(out, z_to_umbilicus_yx=z_to_umbilicus_yx)
    ver["num_shards"] = len(shard_manifests)
    ver["sources"] = source_meta
    return ver


def verify_winding_inference_store(
    path: str | Path,
    *,
    z_to_umbilicus_yx: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Verify checksums, fingerprint, schema, and orientation on a crossings v1 store."""
    store = VerifiedCrossingStore(path, verify=True, z_to_umbilicus_yx=z_to_umbilicus_yx)
    adj_pts, adj_tgt = store.sample_adjacent(min(64, max(1, len(store.origin))), seed=42)
    return {
        "valid": True,
        "artifact_type": store.manifest["artifact_type"],
        "format_version": store.manifest["format_version"],
        "coordinate_order": store.manifest["coordinate_order"],
        "num_rays": int(len(store.origin)),
        "num_crossings": int(len(store.crossing_t)),
        "num_inward_rays": int(store.num_inward_rays),
        "num_eligible_delta3_rays": int((store.length >= 4).sum()),
        "pct_eligible_delta3_rays": (
            round(100.0 * float((store.length >= 4).mean()), 2) if len(store.length) else 0.0
        ),
        "fingerprint": store.manifest["fingerprint"],
        "sample_adjacent_min_target": float(adj_tgt.min()) if adj_tgt.size else 0.0,
        "sample_adjacent_max_target": float(adj_tgt.max()) if adj_tgt.size else 0.0,
    }


VC_POINTCOLLECTIONS_JSON_VERSION = "1"
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def validate_vc3d_point_collections(json_path: str | Path) -> Dict[str, Any]:
    """Validate a point-collections JSON against VC3D PointCollections.cpp v1 rules."""
    p = Path(json_path)
    errors: List[str] = []
    if not p.is_file():
        return {"valid": False, "path": str(p), "errors": [f"missing file: {p}"]}
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("vc_pointcollections_json_version") != VC_POINTCOLLECTIONS_JSON_VERSION:
        errors.append(
            f"vc_pointcollections_json_version must be {VC_POINTCOLLECTIONS_JSON_VERSION!r}, "
            f"got {doc.get('vc_pointcollections_json_version')!r}"
        )
    cols = doc.get("collections")
    if not isinstance(cols, dict):
        errors.append("'collections' must be a JSON object")
        return {"valid": False, "path": str(p), "errors": errors}

    n_rel = 0
    n_same = 0
    n_pts = 0
    for cid_str, col in cols.items():
        if not str(cid_str).isdigit():
            errors.append(f"non-integer collection key: {cid_str!r}")
        if not isinstance(col, dict):
            errors.append(f"collection {cid_str} is not an object")
            continue
        col_uuid = col.get("uuid")
        if not isinstance(col_uuid, str) or not _UUID_RE.match(col_uuid):
            errors.append(f"collection {cid_str} has invalid uuid: {col_uuid!r}")
        if not isinstance(col.get("name"), str) or not col["name"]:
            errors.append(f"collection {cid_str} missing non-empty name")
        color = col.get("color")
        if (
            not isinstance(color, list)
            or len(color) != 3
            or not all(isinstance(v, (int, float)) and np.isfinite(float(v)) for v in color)
        ):
            errors.append(f"collection {cid_str} has invalid color: {color!r}")
        meta = col.get("metadata")
        if not isinstance(meta, dict) or not isinstance(meta.get("winding_is_absolute"), bool):
            errors.append(f"collection {cid_str} metadata must include boolean winding_is_absolute")
        pts = col.get("points")
        if not isinstance(pts, dict):
            errors.append(f"collection {cid_str} 'points' must be an object")
            continue
        has_ann = 0
        no_ann = 0
        for pid_str, pt in pts.items():
            if not str(pid_str).isdigit():
                errors.append(f"collection {cid_str} non-integer point key: {pid_str!r}")
            pv = pt.get("p")
            if (
                not isinstance(pv, list)
                or len(pv) != 3
                or not all(isinstance(v, (int, float)) and np.isfinite(float(v)) for v in pv)
            ):
                errors.append(f"collection {cid_str} point {pid_str} invalid 'p': {pv!r}")
            wa = pt.get("wind_a")
            if wa is None:
                no_ann += 1
            elif isinstance(wa, (int, float)) and np.isfinite(float(wa)):
                has_ann += 1
            else:
                errors.append(f"collection {cid_str} point {pid_str} invalid wind_a: {wa!r}")
            n_pts += 1
        if has_ann > 0 and no_ann > 0:
            errors.append(f"collection {cid_str} mixes annotated ({has_ann}) and unannotated ({no_ann}) points")
        elif has_ann > 0:
            n_rel += 1
        else:
            n_same += 1

    return {
        "valid": len(errors) == 0,
        "path": str(p),
        "version": doc.get("vc_pointcollections_json_version"),
        "num_collections": len(cols),
        "num_relative_collections": n_rel,
        "num_same_winding_collections": n_same,
        "num_points": n_pts,
        "errors": errors,
    }


def export_vc3d_point_collections(
    rays: Sequence[CertifiedRay],
    same_winding_tracks: Sequence[SameWindingTrack],
    output_json: str | Path,
    *,
    coord_scale: float = 1.0,
    max_relative: int = 500,
    max_same: int = 200,
) -> Dict[str, Any]:
    """Export relative-winding (with wind_a) and same-winding VC3D v1 point collections.

    Strictly conforms to ScrollPrize/villa/volume-cartographer/core/src/PointCollections.cpp
    (`vc_pointcollections_json_version = "1"`, RFC-4122 collection UUIDs, non-mixed `wind_a`).
    """
    collections: Dict[str, Any] = {}
    cid = 1
    pid_global = 1
    now_ms = int(time.time() * 1000)

    # Relative-winding collections (longest rays first)
    sorted_rays = sorted(rays, key=lambda r: -int(r.r_crossings.size))[:max_relative]
    for r in sorted_rays:
        pts: Dict[str, Any] = {}
        st, ct = float(np.sin(r.theta)), float(np.cos(r.theta))
        for k in range(r.r_crossings.size):
            rv = float(r.r_crossings[k])
            x = (r.x0 + rv * ct) * coord_scale
            y = (r.y0 + rv * st) * coord_scale
            z = r.z * coord_scale
            pts[str(pid_global)] = {
                "id": pid_global,
                "collection_id": cid,
                "p": [float(x), float(y), float(z)],
                "creation_time": now_ms,
                "wind_a": float(int(r.levels[k])),
            }
            pid_global += 1
        collections[str(cid)] = {
            "id": cid,
            "uuid": str(uuid.uuid4()),
            "name": f"curlwind_rel_{cid:04d}",
            "color": [0.06, 0.46, 0.43],
            "metadata": {
                "source": "curlwind",
                "constraint_type": "relative_winding",
                "winding_is_absolute": False,
                "min_edge_confidence": float(r.edge_confidences.min()) if r.edge_confidences.size else 1.0,
            },
            "points": pts,
        }
        cid += 1

    # Same-winding collections (wind_a=null, matching PointCollections.cpp & pcl_views.py)
    for tr in list(same_winding_tracks)[:max_same]:
        pts = {}
        for k in range(tr.points_zyx.shape[0]):
            z, y, x = (float(v) * coord_scale for v in tr.points_zyx[k])
            pts[str(pid_global)] = {
                "id": pid_global,
                "collection_id": cid,
                "p": [x, y, z],
                "creation_time": now_ms,
                "wind_a": None,
            }
            pid_global += 1
        collections[str(cid)] = {
            "id": cid,
            "uuid": str(uuid.uuid4()),
            "name": f"curlwind_same_{tr.track_id:04d}",
            "color": [0.15, 0.39, 0.92],
            "metadata": {
                "source": "curlwind",
                "constraint_type": "same_winding",
                "winding_is_absolute": False,
                "min_edge_confidence": float(tr.min_confidence),
            },
            "points": pts,
        }
        cid += 1

    doc = {
        "vc_pointcollections_json_version": VC_POINTCOLLECTIONS_JSON_VERSION,
        "collections": collections,
    }
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return {
        "path": str(out),
        "version": VC_POINTCOLLECTIONS_JSON_VERSION,
        "num_relative_collections": len(sorted_rays),
        "num_same_winding_collections": min(len(same_winding_tracks), max_same),
        "num_points": pid_global - 1,
    }
