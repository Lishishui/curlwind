"""Direct HTTPS chunked S3 Zarr v2 reader, lasagna v2 decoder, umbilicus & tifxyz I/O."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numcodecs
import numpy as np
import requests
import tifffile
from scipy.interpolate import interp1d
from scipy.ndimage import map_coordinates

DEFAULT_S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data_cache"
DEFAULT_FALLBACK_CACHES: Tuple[Path, ...] = (
    Path(__file__).resolve().parents[3] / "sheetlock" / "data_cache",
)

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def _key_to_rel_parts(key_or_url: str) -> Tuple[str, ...]:
    if key_or_url.startswith(("http://", "https://")):
        rel = urlparse(key_or_url).path.lstrip("/")
    else:
        rel = key_or_url.lstrip("/")
    return tuple(rel.split("/"))


def _find_in_caches(
    rel_parts: Tuple[str, ...],
    cache_dir: Path,
    fallback_cache_dirs: Sequence[Path],
    allow_404: bool,
) -> Tuple[Optional[bytes], bool]:
    """Return (bytes_or_none, hit_flag) searching primary then read-only fallback caches."""
    for root in (cache_dir, *fallback_cache_dirs):
        if root is None:
            continue
        p = Path(root).joinpath(*rel_parts)
        if p.is_file():
            return p.read_bytes(), True
        if allow_404:
            sentinel = p.with_suffix(p.suffix + ".404")
            if sentinel.is_file():
                return None, True
    return None, False


def fetch_url_bytes(
    url: str,
    cache_dir: Optional[Path] = None,
    fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
    timeout: float = 30.0,
    retries: int = 4,
    allow_404: bool = False,
) -> Optional[bytes]:
    """Download URL bytes with primary + read-only fallback cache and retries."""
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    rel_parts = _key_to_rel_parts(url)
    cached, hit = _find_in_caches(rel_parts, cdir, fallback_cache_dirs, allow_404=allow_404)
    if hit:
        return cached

    cache_path = cdir.joinpath(*rel_parts)
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = _get_session().get(url, timeout=timeout)
            if resp.status_code == 404:
                if allow_404:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.with_suffix(cache_path.suffix + ".404").write_bytes(b"")
                    return None
                raise FileNotFoundError(f"404 Not Found: {url}")
            resp.raise_for_status()
            data = resp.content
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(
                cache_path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}"
            )
            tmp.write_bytes(data)
            os.replace(tmp, cache_path)
            return data
        except FileNotFoundError:
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"Failed to fetch {url} after {retries} retries: {last_err}")


def decode_lasagna_unit(raw_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decode uint8 lasagna cos/nx/ny channel matching villa/spiral-fitting/losses.py.

    Returns (float32 values in [-1, 1], bool valid mask where raw != 0).
    """
    arr = np.asarray(raw_u8)
    valid = arr != 0
    val = (arr.astype(np.float32) - 128.0) / 127.0
    val = np.where(valid, val, 0.0).astype(np.float32)
    return val, valid


def decode_lasagna_grad_mag(
    raw_u8: np.ndarray,
    *,
    grad_mag_factor: float,
    grad_mag_encode_scale: float,
    target_voxel_to_base_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode uint8 lasagna grad_mag channel into windings per target-grid voxel.

    Matches villa/spiral-fitting/losses.py:
        density = grad_mag_u8 * (grad_mag_factor / grad_mag_encode_scale) * target_scale
    """
    arr = np.asarray(raw_u8)
    valid = arr != 0
    decode = float(grad_mag_factor) / float(grad_mag_encode_scale) * float(target_voxel_to_base_scale)
    density = arr.astype(np.float32) * decode
    density = np.where(valid, density, 0.0).astype(np.float32)
    return density, valid


class S3ZarrVolume:
    """Read-only chunked Zarr v2 reader over HTTPS with primary/fallback disk caches.

    Supports uncompressed arrays and Blosc codecs (zstd, lz4, etc.).
    """

    def __init__(
        self,
        prefix_or_url: str,
        cache_dir: Optional[Path] = None,
        fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
        max_workers: int = 8,
        timeout: float = 30.0,
    ) -> None:
        local_dir = None if prefix_or_url.startswith(("http://", "https://")) else Path(prefix_or_url)
        if local_dir is not None and local_dir.is_dir():
            self.local_root: Optional[Path] = local_dir.resolve()
            self.base_url = str(self.local_root)
        else:
            self.local_root = None
            if prefix_or_url.startswith(("http://", "https://")):
                self.base_url = prefix_or_url.rstrip("/")
            else:
                self.base_url = f"{DEFAULT_S3_BASE}/{prefix_or_url.strip('/')}"
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.fallback_cache_dirs = tuple(Path(p) for p in fallback_cache_dirs)
        self.max_workers = int(max_workers)
        self.timeout = float(timeout)

        if self.local_root is not None:
            meta_bytes = (self.local_root / ".zarray").read_bytes()
        else:
            meta_bytes = fetch_url_bytes(
                f"{self.base_url}/.zarray",
                cache_dir=self.cache_dir,
                fallback_cache_dirs=self.fallback_cache_dirs,
                timeout=self.timeout,
            )
        assert meta_bytes is not None
        self.meta = json.loads(meta_bytes.decode("utf-8"))
        if self.meta.get("zarr_format") != 2:
            raise ValueError(f"Only Zarr v2 supported, got format={self.meta.get('zarr_format')}")
        if self.meta.get("order", "C") != "C":
            raise ValueError(f"Only C-order arrays supported, got order={self.meta.get('order')}")

        self.shape: Tuple[int, int, int] = tuple(int(v) for v in self.meta["shape"])
        self.chunks: Tuple[int, int, int] = tuple(int(v) for v in self.meta["chunks"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.fill_value = self.meta.get("fill_value", 0)
        self.dim_sep = self.meta.get("dimension_separator", ".")

        comp_cfg = self.meta.get("compressor")
        self.compressor = numcodecs.get_codec(comp_cfg) if comp_cfg is not None else None
        filters_cfg = self.meta.get("filters") or []
        self.filters = [numcodecs.get_codec(fc) for fc in filters_cfg]

    def _chunk_key(self, cz: int, cy: int, cx: int) -> str:
        return self.dim_sep.join((str(cz), str(cy), str(cx)))

    def _read_chunk(self, cz: int, cy: int, cx: int) -> np.ndarray:
        c_shape = self.chunks
        if self.local_root is not None:
            p = self.local_root / self._chunk_key(cz, cy, cx)
            raw = p.read_bytes() if p.is_file() else None
        else:
            url = f"{self.base_url}/{self._chunk_key(cz, cy, cx)}"
            raw = fetch_url_bytes(
                url,
                cache_dir=self.cache_dir,
                fallback_cache_dirs=self.fallback_cache_dirs,
                timeout=self.timeout,
                allow_404=True,
            )
        if raw is None:
            return np.full(c_shape, self.fill_value, dtype=self.dtype)
        buf = raw
        if self.compressor is not None:
            buf = self.compressor.decode(buf)
        for flt in reversed(self.filters):
            buf = flt.decode(buf)
        arr = np.frombuffer(buf, dtype=self.dtype)
        expected = math.prod(c_shape)
        if arr.size != expected:
            raise ValueError(f"Chunk {url} decoded to {arr.size} elements, expected {expected}")
        return arr.reshape(c_shape)

    def read_box(
        self,
        z0: int,
        z1: int,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        *,
        progress_label: Optional[str] = None,
    ) -> np.ndarray:
        """Read half-open box [z0:z1, y0:y1, x0:x1], fill-padding out-of-bounds."""
        Z, Y, X = self.shape
        cz_s, cy_s, cx_s = self.chunks
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill_value, dtype=self.dtype)

        vz0, vz1 = max(0, z0), min(Z, z1)
        vy0, vy1 = max(0, y0), min(Y, y1)
        vx0, vx1 = max(0, x0), min(X, x1)
        if vz0 >= vz1 or vy0 >= vy1 or vx0 >= vx1:
            return out

        coords = [
            (cz, cy, cx)
            for cz in range(vz0 // cz_s, (vz1 - 1) // cz_s + 1)
            for cy in range(vy0 // cy_s, (vy1 - 1) // cy_s + 1)
            for cx in range(vx0 // cx_s, (vx1 - 1) // cx_s + 1)
        ]

        total = len(coords)
        show_prog = progress_label is not None and total >= 200
        t0 = time.monotonic()

        def _fetch(triple: Tuple[int, int, int]):
            return triple, self._read_chunk(*triple)

        def _place(triple: Tuple[int, int, int], chunk: np.ndarray) -> None:
            cz, cy, cx = triple
            gz0, gy0, gx0 = cz * cz_s, cy * cy_s, cx * cx_s
            gz1, gy1, gx1 = gz0 + cz_s, gy0 + cy_s, gx0 + cx_s
            iz0, iz1 = max(vz0, gz0), min(vz1, gz1)
            iy0, iy1 = max(vy0, gy0), min(vy1, gy1)
            ix0, ix1 = max(vx0, gx0), min(vx1, gx1)
            out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = chunk[
                iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
            ]

        if total <= 1 or self.max_workers <= 1:
            for done, c in enumerate(coords, 1):
                triple, chunk = _fetch(c)
                _place(triple, chunk)
                if show_prog and (done % 500 == 0 or done == total):
                    print(f"  [{progress_label}] chunks {done}/{total} ({time.monotonic() - t0:.1f}s)", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, total)) as ex:
                for done, (triple, chunk) in enumerate(ex.map(_fetch, coords), 1):
                    _place(triple, chunk)
                    if show_prog and (done % 500 == 0 or done == total):
                        print(f"  [{progress_label}] chunks {done}/{total} ({time.monotonic() - t0:.1f}s)", flush=True)
        return out


@dataclass
class LasagnaSlab:
    """Decoded lasagna channels resampled onto a target CT subvolume box."""

    cos: np.ndarray            # float32 (Z, Y, X) in [-1, 1]
    cos_valid: np.ndarray      # bool (Z, Y, X)
    grad_mag: np.ndarray       # float32 (Z, Y, X), windings per target voxel
    grad_valid: np.ndarray     # bool (Z, Y, X)
    nx: np.ndarray             # float32 (Z, Y, X), normalized unit-plane x-component
    ny: np.ndarray             # float32 (Z, Y, X), normalized unit-plane y-component
    norm_valid: np.ndarray     # bool (Z, Y, X)


def _resample_channel_to_box(
    vol: S3ZarrVolume,
    ch_shape: Tuple[int, int, int],
    target_shape: Tuple[int, int, int],
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    decode_fn,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read only overlapping coarse chunks and cell-center trilinearly upsample to target box."""
    tz, ty, tx = target_shape
    cz, cy, cx = ch_shape
    sz, sy, sx = cz / tz, cy / ty, cx / tx

    # Cell-center mapping: u_ch = (u_t + 0.5) * (ch / target) - 0.5
    uz = (np.arange(z0, z1, dtype=np.float64) + 0.5) * sz - 0.5
    uy = (np.arange(y0, y1, dtype=np.float64) + 0.5) * sy - 0.5
    ux = (np.arange(x0, x1, dtype=np.float64) + 0.5) * sx - 0.5

    cz0 = max(0, int(math.floor(uz[0])) - 1)
    cz1 = min(cz, int(math.ceil(uz[-1])) + 2)
    cy0 = max(0, int(math.floor(uy[0])) - 1)
    cy1 = min(cy, int(math.ceil(uy[-1])) + 2)
    cx0 = max(0, int(math.floor(ux[0])) - 1)
    cx1 = min(cx, int(math.ceil(ux[-1])) + 2)

    raw = vol.read_box(cz0, cz1, cy0, cy1, cx0, cx1)
    vals, valid = decode_fn(raw)
    valid_f = valid.astype(np.float32)

    # Local coordinates inside cropped coarse slab
    lz = np.clip(uz - cz0, 0.0, vals.shape[0] - 1.0)
    ly = np.clip(uy - cy0, 0.0, vals.shape[1] - 1.0)
    lx = np.clip(ux - cx0, 0.0, vals.shape[2] - 1.0)
    zz, yy, xx = np.meshgrid(lz, ly, lx, indexing="ij")
    coords = np.stack([zz, yy, xx], axis=0)

    # Validity-weighted trilinear interpolation avoids zero-padding bleed
    num = map_coordinates(vals * valid_f, coords, order=1, mode="nearest")
    den = map_coordinates(valid_f, coords, order=1, mode="nearest")
    out_val = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0).astype(np.float32)
    out_valid = den > 0.5
    return out_val, out_valid


def load_lasagna_slab(
    manifest_key_or_url: str,
    target_shape_zyx: Tuple[int, int, int],
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    cache_dir: Optional[Path] = None,
    fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
    max_workers: int = 8,
) -> LasagnaSlab:
    """Load and decode lasagna v2 (cos, grad_mag, nx, ny) onto target CT box."""
    if manifest_key_or_url.startswith(("http://", "https://")):
        manifest_url = manifest_key_or_url
    else:
        manifest_url = f"{DEFAULT_S3_BASE}/{manifest_key_or_url.lstrip('/')}"
    parent_url = manifest_url.rsplit("/", 1)[0]

    raw = fetch_url_bytes(
        manifest_url, cache_dir=cache_dir, fallback_cache_dirs=fallback_cache_dirs
    )
    assert raw is not None
    doc = json.loads(raw.decode("utf-8"))
    if int(doc.get("version", 0)) != 2:
        raise ValueError(f"Unsupported lasagna manifest version: {doc.get('version')}")

    base_shape = tuple(int(v) for v in doc["base_shape_zyx"])
    grad_scale = float(doc.get("grad_mag_encode_scale", 1000.0))
    grad_factor = float(doc.get("grad_mag_factor", 1.0))
    source_to_base = float(doc.get("source_to_base", 1.0))
    # Average xy scale ratio converts base-voxel winding density -> target-voxel density
    target_to_base = (
        0.5 * (base_shape[1] / target_shape_zyx[1] + base_shape[2] / target_shape_zyx[2])
        * source_to_base
    )

    groups = doc["groups"]

    def _open(ch: str) -> S3ZarrVolume:
        rel = groups[ch]["zarr"].strip("/")
        return S3ZarrVolume(
            f"{parent_url}/{rel}",
            cache_dir=cache_dir,
            fallback_cache_dirs=fallback_cache_dirs,
            max_workers=max_workers,
        )

    v_cos = _open("cos")
    v_gm = _open("grad_mag")
    v_nx = _open("nx")
    v_ny = _open("ny")

    cos_val, cos_ok = _resample_channel_to_box(
        v_cos, v_cos.shape, target_shape_zyx, z0, z1, y0, y1, x0, x1, decode_lasagna_unit
    )
    gm_val, gm_ok = _resample_channel_to_box(
        v_gm,
        v_gm.shape,
        target_shape_zyx,
        z0,
        z1,
        y0,
        y1,
        x0,
        x1,
        lambda a: decode_lasagna_grad_mag(
            a,
            grad_mag_factor=grad_factor,
            grad_mag_encode_scale=grad_scale,
            target_voxel_to_base_scale=target_to_base,
        ),
    )
    nx_val, nx_ok = _resample_channel_to_box(
        v_nx, v_nx.shape, target_shape_zyx, z0, z1, y0, y1, x0, x1, decode_lasagna_unit
    )
    ny_val, ny_ok = _resample_channel_to_box(
        v_ny, v_ny.shape, target_shape_zyx, z0, z1, y0, y1, x0, x1, decode_lasagna_unit
    )
    norm_ok = nx_ok & ny_ok
    mag = np.hypot(nx_val, ny_val)
    good_mag = norm_ok & (mag > 0.15)
    nx_val = np.where(good_mag, nx_val / np.maximum(mag, 1e-6), 0.0).astype(np.float32)
    ny_val = np.where(good_mag, ny_val / np.maximum(mag, 1e-6), 0.0).astype(np.float32)

    return LasagnaSlab(
        cos=cos_val,
        cos_valid=cos_ok,
        grad_mag=gm_val,
        grad_valid=gm_ok,
        nx=nx_val,
        ny=ny_val,
        norm_valid=good_mag,
    )


def _sample_coarse_channel_at_points(
    vol: S3ZarrVolume,
    target_shape: Tuple[int, int, int],
    pz: np.ndarray,
    py: np.ndarray,
    px: np.ndarray,
    decode_fn,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a coarse Zarr channel directly at arbitrary target-grid (z, y, x) points.

    Reads only overlapping coarse chunks and performs a single validity-weighted
    trilinear interpolation directly at the query coordinates (avoiding dense
    Cartesian upsampling).
    """
    tz, ty, tx = target_shape
    cz, cy, cx = vol.shape
    sz, sy, sx = cz / tz, cy / ty, cx / tx

    # Cell-center mapping: u_ch = (u_t + 0.5) * (ch / target) - 0.5
    uz = (pz.astype(np.float64) + 0.5) * sz - 0.5
    uy = (py.astype(np.float64) + 0.5) * sy - 0.5
    ux = (px.astype(np.float64) + 0.5) * sx - 0.5

    cz0 = max(0, int(math.floor(float(uz.min()))) - 1)
    cz1 = min(cz, int(math.ceil(float(uz.max()))) + 2)
    cy0 = max(0, int(math.floor(float(uy.min()))) - 1)
    cy1 = min(cy, int(math.ceil(float(uy.max()))) + 2)
    cx0 = max(0, int(math.floor(float(ux.min()))) - 1)
    cx1 = min(cx, int(math.ceil(float(ux.max()))) + 2)

    raw = vol.read_box(cz0, cz1, cy0, cy1, cx0, cx1)
    vals, valid = decode_fn(raw)
    valid_f = valid.astype(np.float32)

    coords = np.stack(
        [
            np.clip(uz - cz0, 0.0, vals.shape[0] - 1.0),
            np.clip(uy - cy0, 0.0, vals.shape[1] - 1.0),
            np.clip(ux - cx0, 0.0, vals.shape[2] - 1.0),
        ],
        axis=0,
    )
    num = map_coordinates(vals * valid_f, coords, order=1, mode="nearest")
    den = map_coordinates(valid_f, coords, order=1, mode="nearest")
    out_val = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0).astype(np.float32)
    out_valid = den > 0.5
    return out_val, out_valid


def sample_lasagna_to_polar(
    manifest_key_or_url: str,
    target_shape_zyx: Tuple[int, int, int],
    zs: np.ndarray,
    cy: np.ndarray,
    cx: np.ndarray,
    thetas: np.ndarray,
    rs: np.ndarray,
    *,
    cache_dir: Optional[Path] = None,
    fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
    max_workers: int = 8,
) -> Dict[str, np.ndarray]:
    """Sample lasagna v2 channels directly onto a polar grid (Nz, Ntheta, Nr).

    Avoids allocating a huge dense Cartesian upsampled slab when coarse lasagna
    channels (e.g. 4x downsampled) cover a wide scroll diameter.
    """
    local_manifest = Path(manifest_key_or_url)
    is_local = local_manifest.is_file()
    if is_local:
        doc = json.loads(local_manifest.read_text(encoding="utf-8"))
        local_parent = local_manifest.parent
        parent_url = None
    else:
        if manifest_key_or_url.startswith(("http://", "https://")):
            manifest_url = manifest_key_or_url
        else:
            manifest_url = f"{DEFAULT_S3_BASE}/{manifest_key_or_url.lstrip('/')}"
        parent_url = manifest_url.rsplit("/", 1)[0]
        raw = fetch_url_bytes(
            manifest_url, cache_dir=cache_dir, fallback_cache_dirs=fallback_cache_dirs
        )
        assert raw is not None
        doc = json.loads(raw.decode("utf-8"))
        local_parent = None
    if int(doc.get("version", 0)) != 2:
        raise ValueError(f"Unsupported lasagna manifest version: {doc.get('version')}")

    base_shape = tuple(int(v) for v in doc["base_shape_zyx"])
    grad_scale = float(doc.get("grad_mag_encode_scale", 1000.0))
    grad_factor = float(doc.get("grad_mag_factor", 1.0))
    source_to_base = float(doc.get("source_to_base", 1.0))
    target_to_base = (
        0.5 * (base_shape[1] / target_shape_zyx[1] + base_shape[2] / target_shape_zyx[2])
        * source_to_base
    )

    zs_a = np.asarray(zs, dtype=np.float64)
    cy_a = np.asarray(cy, dtype=np.float64)
    cx_a = np.asarray(cx, dtype=np.float64)
    th_a = np.asarray(thetas, dtype=np.float64)
    rs_a = np.asarray(rs, dtype=np.float64)
    cos_t = np.cos(th_a)[None, :, None]
    sin_t = np.sin(th_a)[None, :, None]
    pz = np.broadcast_to(zs_a[:, None, None], (zs_a.size, th_a.size, rs_a.size))
    py = cy_a[:, None, None] + rs_a[None, None, :] * sin_t
    px = cx_a[:, None, None] + rs_a[None, None, :] * cos_t

    groups = doc["groups"]

    def _open(ch: str) -> S3ZarrVolume:
        rel = groups[ch]["zarr"].strip("/")
        loc = str((local_parent / rel).resolve()) if is_local else f"{parent_url}/{rel}"
        return S3ZarrVolume(
            loc,
            cache_dir=cache_dir,
            fallback_cache_dirs=fallback_cache_dirs,
            max_workers=max_workers,
        )

    cos_val, cos_ok = _sample_coarse_channel_at_points(
        _open("cos"), target_shape_zyx, pz, py, px, decode_lasagna_unit
    )
    gm_val, gm_ok = _sample_coarse_channel_at_points(
        _open("grad_mag"),
        target_shape_zyx,
        pz,
        py,
        px,
        lambda a: decode_lasagna_grad_mag(
            a,
            grad_mag_factor=grad_factor,
            grad_mag_encode_scale=grad_scale,
            target_voxel_to_base_scale=target_to_base,
        ),
    )
    nx_val, nx_ok = _sample_coarse_channel_at_points(
        _open("nx"), target_shape_zyx, pz, py, px, decode_lasagna_unit
    )
    ny_val, ny_ok = _sample_coarse_channel_at_points(
        _open("ny"), target_shape_zyx, pz, py, px, decode_lasagna_unit
    )
    norm_ok = nx_ok & ny_ok
    mag = np.hypot(nx_val, ny_val)
    good_mag = norm_ok & (mag > 0.15)
    nx_n = np.where(good_mag, nx_val / np.maximum(mag, 1e-6), 0.0).astype(np.float32)
    ny_n = np.where(good_mag, ny_val / np.maximum(mag, 1e-6), 0.0).astype(np.float32)
    las_nr = (nx_n * cos_t + ny_n * sin_t).astype(np.float32)
    las_nt = (-nx_n * sin_t + ny_n * cos_t).astype(np.float32)

    return {
        "cos": cos_val,
        "cos_valid": cos_ok,
        "grad_mag": gm_val,
        "grad_valid": gm_ok,
        "nr": las_nr,
        "ntheta": las_nt,
        "norm_valid": good_mag,
    }


@dataclass
class Umbilicus:
    """Piecewise-linear scroll centerline interpolator (x, y as a function of z)."""

    zs: np.ndarray
    xs: np.ndarray
    ys: np.ndarray

    def center_xy(self, z: np.ndarray | float) -> Tuple[np.ndarray | float, np.ndarray | float]:
        z_arr = np.asarray(z, dtype=np.float64)
        zc = np.clip(z_arr, self.zs[0], self.zs[-1])
        if self.zs.size == 1:
            cx = np.full_like(z_arr, self.xs[0])
            cy = np.full_like(z_arr, self.ys[0])
        else:
            cx = interp1d(self.zs, self.xs, kind="linear", assume_sorted=True)(zc)
            cy = interp1d(self.zs, self.ys, kind="linear", assume_sorted=True)(zc)
        if np.ndim(z) == 0:
            return float(cx), float(cy)
        return cx, cy

    def center_yx(self, z: np.ndarray | float) -> np.ndarray:
        """Return (..., 2) array of (y, x) matching villa ray_orientation convention."""
        cx, cy = self.center_xy(z)
        return np.stack([cy, cx], axis=-1)


def load_umbilicus(
    path_or_url: str | Path,
    scale: float = 1.0,
    cache_dir: Optional[Path] = None,
    fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
) -> Umbilicus:
    s = str(path_or_url)
    p = Path(s)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        url = s if s.startswith(("http://", "https://")) else f"{DEFAULT_S3_BASE}/{s.lstrip('/')}"
        raw = fetch_url_bytes(url, cache_dir=cache_dir, fallback_cache_dirs=fallback_cache_dirs)
        assert raw is not None
        data = json.loads(raw.decode("utf-8"))

    pts = sorted(data["control_points"], key=lambda d: float(d["z"]))
    zs = np.array([float(d["z"]) * scale for d in pts], dtype=np.float64)
    xs = np.array([float(d["x"]) * scale for d in pts], dtype=np.float64)
    ys = np.array([float(d["y"]) * scale for d in pts], dtype=np.float64)
    return Umbilicus(zs=zs, xs=xs, ys=ys)


def transform_umbilicus_points(
    control_points: Sequence[Dict],
    transformation_matrix: Sequence[Sequence[float]],
) -> Umbilicus:
    """Apply an official 3x4 affine transformation matrix to umbilicus control points."""
    M = np.asarray(transformation_matrix, dtype=np.float64)
    if M.shape != (3, 4):
        raise ValueError(f"Expected 3x4 transformation_matrix, got {M.shape}")
    pts = np.array(
        [[float(p["x"]), float(p["y"]), float(p["z"]), 1.0] for p in control_points],
        dtype=np.float64,
    )
    out = pts @ M.T  # (N, 3): x, y, z
    order = np.argsort(out[:, 2])
    out = out[order]
    return Umbilicus(zs=out[:, 2], xs=out[:, 0], ys=out[:, 1])


def load_transformed_umbilicus(
    umbilicus_key_or_url: str | Path,
    transform_key_or_url: str | Path,
    *,
    cache_dir: Optional[Path] = None,
    fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
) -> Umbilicus:
    """Load a published umbilicus JSON and map it through an official S3 transform.json."""
    def _read_json(src: str | Path) -> Dict:
        s = str(src)
        p = Path(s)
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        url = s if s.startswith(("http://", "https://")) else f"{DEFAULT_S3_BASE}/{s.lstrip('/')}"
        raw = fetch_url_bytes(url, cache_dir=cache_dir, fallback_cache_dirs=fallback_cache_dirs)
        assert raw is not None
        return json.loads(raw.decode("utf-8"))

    umb_doc = _read_json(umbilicus_key_or_url)
    tf_doc = _read_json(transform_key_or_url)
    return transform_umbilicus_points(umb_doc["control_points"], tf_doc["transformation_matrix"])


def estimate_umbilicus_from_pyramid(
    zarr_prefix_or_url: str,
    z_target_lo: float,
    z_target_hi: float,
    *,
    z_scale: float,
    xy_scale: float,
    threshold: float = 20.0,
    cache_dir: Optional[Path] = None,
    fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
) -> Umbilicus:
    """100%-blind linear centerline from a coarse multiscale CT pyramid level (e.g. L5)."""
    vol = S3ZarrVolume(
        zarr_prefix_or_url,
        cache_dir=cache_dir,
        fallback_cache_dirs=fallback_cache_dirs,
    )
    lz0 = max(0, int(math.floor(z_target_lo / z_scale)) - 2)
    lz1 = min(vol.shape[0], int(math.ceil(z_target_hi / z_scale)) + 3)
    slab = vol.read_box(lz0, lz1, 0, vol.shape[1], 0, vol.shape[2])

    zs, xs, ys = [], [], []
    for iz in range(slab.shape[0]):
        mask = slab[iz] > threshold
        if int(mask.sum()) >= 50:
            yy, xx = np.nonzero(mask)
            zs.append((lz0 + iz + 0.5) * float(z_scale))
            xs.append((float(xx.mean()) + 0.5) * float(xy_scale))
            ys.append((float(yy.mean()) + 0.5) * float(xy_scale))

    if not zs:
        zm = 0.5 * (z_target_lo + z_target_hi)
        return Umbilicus(
            zs=np.array([zm - 40.0, zm + 40.0], dtype=np.float64),
            xs=np.full(2, 0.5 * vol.shape[2] * xy_scale, dtype=np.float64),
            ys=np.full(2, 0.5 * vol.shape[1] * xy_scale, dtype=np.float64),
        )

    z_arr = np.asarray(zs, dtype=np.float64)
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    zg = np.array([z_target_lo - 40.0, z_target_hi + 40.0], dtype=np.float64)
    if z_arr.size >= 2:
        px = np.polyfit(z_arr, x_arr, 1)
        py = np.polyfit(z_arr, y_arr, 1)
        return Umbilicus(zs=zg, xs=np.polyval(px, zg), ys=np.polyval(py, zg))
    return Umbilicus(zs=zg, xs=np.full(2, x_arr[0]), ys=np.full(2, y_arr[0]))


def estimate_umbilicus_from_ct(
    ct_slab: np.ndarray,
    z0: int,
    y0: int = 0,
    x0: int = 0,
    threshold: float = 40.0,
) -> Umbilicus:
    """Blind CT-mask centroid fallback when no umbilicus JSON is published."""
    zs: List[float] = []
    xs: List[float] = []
    ys: List[float] = []
    for iz in range(ct_slab.shape[0]):
        mask = ct_slab[iz] > threshold
        if int(mask.sum()) < 100:
            continue
        yy, xx = np.nonzero(mask)
        zs.append(float(z0 + iz))
        ys.append(float(y0 + yy.mean()))
        xs.append(float(x0 + xx.mean()))
    if not zs:
        zs = [float(z0)]
        ys = [float(y0 + ct_slab.shape[1] * 0.5)]
        xs = [float(x0 + ct_slab.shape[2] * 0.5)]
    return Umbilicus(
        zs=np.array(zs, dtype=np.float64),
        xs=np.array(xs, dtype=np.float64),
        ys=np.array(ys, dtype=np.float64),
    )


@dataclass
class TifxyzMesh:
    """Quad-mesh grid in VC3D tifxyz format (already scaled to target volume coords)."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    valid: np.ndarray
    scale: Tuple[float, float]
    meta: Dict


def load_tifxyz(
    prefix_or_path: str | Path,
    coord_scale: float = 1.0,
    cache_dir: Optional[Path] = None,
    fallback_cache_dirs: Sequence[Path] = DEFAULT_FALLBACK_CACHES,
) -> TifxyzMesh:
    """Load VC3D tifxyz mesh from local dir or S3 prefix (caching automatically)."""
    p = Path(str(prefix_or_path))
    if p.is_dir() and (p / "meta.json").is_file():
        d = p
    else:
        s = str(prefix_or_path).rstrip("/")
        base_url = s if s.startswith(("http://", "https://")) else f"{DEFAULT_S3_BASE}/{s}"
        cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        rel_parts = _key_to_rel_parts(base_url)
        # Check if already present in any fallback cache
        found_dir: Optional[Path] = None
        for root in (cdir, *fallback_cache_dirs):
            cand = Path(root).joinpath(*rel_parts)
            if cand.is_dir() and all((cand / f).is_file() for f in ("meta.json", "x.tif", "y.tif", "z.tif")):
                found_dir = cand
                break
        if found_dir is not None:
            d = found_dir
        else:
            d = cdir.joinpath(*rel_parts)
            for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
                fetch_url_bytes(
                    f"{base_url}/{fname}",
                    cache_dir=cdir,
                    fallback_cache_dirs=fallback_cache_dirs,
                )
            fetch_url_bytes(
                f"{base_url}/mask.tif",
                cache_dir=cdir,
                fallback_cache_dirs=fallback_cache_dirs,
                allow_404=True,
            )

    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    x = tifffile.imread(d / "x.tif").astype(np.float32, copy=False)
    y = tifffile.imread(d / "y.tif").astype(np.float32, copy=False)
    z = tifffile.imread(d / "z.tif").astype(np.float32, copy=False)
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= 0.0)
        & (y >= 0.0)
        & (z >= 0.0)
        & ~((x == 0.0) & (y == 0.0) & (z == 0.0))
    )
    mask_path = d / "mask.tif"
    if mask_path.is_file():
        m = tifffile.imread(mask_path)
        if m.shape == valid.shape:
            valid &= m > 0

    if coord_scale != 1.0:
        x = np.where(valid, x * np.float32(coord_scale), -1.0).astype(np.float32)
        y = np.where(valid, y * np.float32(coord_scale), -1.0).astype(np.float32)
        z = np.where(valid, z * np.float32(coord_scale), -1.0).astype(np.float32)

    scale_raw = meta.get("scale", [0.05, 0.05])
    return TifxyzMesh(
        x=x,
        y=y,
        z=z,
        valid=valid,
        scale=(float(scale_raw[0]), float(scale_raw[1])),
        meta=meta,
    )
