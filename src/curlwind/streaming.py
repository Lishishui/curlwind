"""Constant-memory axial-tiled streaming extraction for tall Z stacks."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .detector import extract_ray_crossings
from .export_villa import (
    export_vc3d_point_collections,
    export_winding_inference_crossings,
    verify_winding_inference_store,
)
from .io_s3 import S3ZarrVolume, Umbilicus, load_lasagna_slab
from .polar import estimate_local_slopes, resample_to_polar
from .topology import (
    BurgersField,
    CertifiedRay,
    SameWindingTrack,
    certify_and_split_rays,
    compute_burgers_field,
    extract_same_winding_tracks,
)


def _get_ws_mb() -> float:
    """Return current process working set (MiB) on Windows (or ru_maxrss on POSIX)."""
    try:
        import ctypes
        import ctypes.wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PMC),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def _plan_z_tiles(nz: int, tile_z: int, overlap_z: int) -> List[Tuple[int, int, int, int]]:
    """Return list of `(t0, t1, core0_local, core1_local)` covering `[0, nz)` exactly once."""
    if nz <= tile_z:
        return [(0, nz, 0, nz)]
    ov = max(1, min(int(overlap_z), tile_z // 2))
    core_step = max(1, tile_z - 2 * ov)
    tiles: List[Tuple[int, int, int, int]] = []
    c0 = 0
    while c0 < nz:
        c1 = min(nz, c0 + core_step)
        t0 = max(0, c0 - ov)
        t1 = min(nz, c1 + ov)
        tiles.append((t0, t1, c0 - t0, c1 - t0))
        c0 = c1
    return tiles


def _accumulate_burgers_stats(bf: BurgersField, core0: int, core1: int, acc: Dict[str, int]) -> None:
    for iz in range(core0, core1):
        for it in range(len(bf.has_burgers_1step[iz])):
            a1 = bf.has_burgers_1step[iz][it]
            am = bf.has_burgers_multi[iz][it]
            ac = bf.has_corner_defect[iz][it]
            ag = bf.has_ct_ghost[iz][it]
            acc["total_edges"] += int(a1.size)
            acc["burgers_1step"] += int(a1.sum())
            acc["burgers_multi"] += int(am.sum())
            acc["corner_defects"] += int(ac.sum())
            acc["ct_ghost_flagged"] += int(ag.sum())


def extract_streaming(
    ct_source: S3ZarrVolume | np.ndarray,
    umbilicus: Umbilicus,
    *,
    z_values: np.ndarray,
    theta_start: float,
    theta_end: float,
    dtheta: float,
    r_start: float,
    r_end: float,
    dr: float = 0.5,
    m7_source: Optional[S3ZarrVolume | np.ndarray] = None,
    lasagna_manifest: Optional[str] = None,
    modality: str = "auto",
    lasagna_cos_sign: float = 1.0,
    full_circle: bool = False,
    tile_z_samples: int = 32,
    overlap_z_samples: Optional[int] = None,
    w_theta: int = 3,
    w_z: int = 2,
    max_match_frac: float = 0.38,
    min_bridge: Optional[float] = None,
    spacing_sigma: float = 0.38,
    min_sep_frac: Optional[float] = None,
    threshold: float = 0.75,
    min_crossings: int = 2,
    include_same_winding: bool = True,
    min_track_points: int = 6,
    max_tracks: int = 200,
    coord_scale: float = 1.0,
    max_rays_per_shard: Optional[int] = 4000,
    output_dir: Optional[str | Path] = None,
    enable_ct_ghost_guard: bool = True,
    collect_gc: bool = True,
    box_pad: int = 6,
    source_origin_zyx: Tuple[int, int, int] = (0, 0, 0),
    source_extra_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[List[CertifiedRay], Dict[str, Any]]:
    """Stream overlapping polar Z tiles with exact 3D Burgers boundary ownership.

    Using `overlap_z_samples >= 2 * w_z` guarantees that every owned interior
    slice sees identical `±w_z` Burgers chains, 3D corner squares, and `slope_z`
    estimates as monolithic extraction (aside from negligible edge-padding differences
    on the farthest slice derivatives).
    """
    t_wall0 = time.perf_counter()
    zs = np.asarray(z_values, dtype=np.float64)
    nz = int(zs.size)
    if nz == 0:
        raise ValueError("z_values must be non-empty")

    ov_default = max(2 * int(w_z), 4)
    ov = ov_default if overlap_z_samples is None else max(int(w_z) + 1, int(overlap_z_samples))
    tile_plan = _plan_z_tiles(nz, max(2, int(tile_z_samples)), ov)

    if full_circle:
        ntheta = int(round(2.0 * math.pi / dtheta))
        thetas = np.linspace(theta_start, theta_start + 2.0 * math.pi, ntheta, endpoint=False)
    else:
        ntheta = max(2, int(round((theta_end - theta_start) / dtheta)) + 1)
        thetas = np.linspace(theta_start, theta_end, ntheta)

    ct_is_arr = isinstance(ct_source, np.ndarray)
    m7_is_arr = isinstance(m7_source, np.ndarray)
    oz0, oy0, ox0 = (int(v) for v in source_origin_zyx)

    all_rays: List[CertifiedRay] = []
    all_tracks: List[SameWindingTrack] = []
    b_stats = {
        "total_edges": 0,
        "burgers_1step": 0,
        "burgers_multi": 0,
        "corner_defects": 0,
        "ct_ghost_flagged": 0,
    }
    tile_ws_mb: List[float] = []
    io_s = 0.0
    solve_s = 0.0
    mod_resolved = modality

    for t_idx, (t0, t1, core0, core1) in enumerate(tile_plan):
        z_tile = zs[t0:t1]
        t_io0 = time.perf_counter()
        if ct_is_arr:
            assert isinstance(ct_source, np.ndarray)
            # Slice tight z-window inside array
            z_lo_idx = max(0, int(math.floor(z_tile.min())) - box_pad - oz0)
            z_hi_idx = min(ct_source.shape[0], int(math.ceil(z_tile.max())) + box_pad + 1 - oz0)
            ct_box = ct_source[z_lo_idx:z_hi_idx]
            origin_zyx = (oz0 + z_lo_idx, oy0, ox0)
            m7_box = None
            if m7_source is not None:
                assert m7_is_arr and isinstance(m7_source, np.ndarray)
                m7_raw = m7_source[z_lo_idx:z_hi_idx]
                m7_box = (m7_raw.astype(np.float32) / 255.0) if m7_raw.dtype == np.uint8 else m7_raw.astype(np.float32, copy=False)
            las = None
        else:
            cx_t, cy_t = umbilicus.center_xy(z_tile)
            xs_b = cx_t[:, None, None] + np.array([r_start, r_end])[None, None, :] * np.cos(thetas)[None, :, None]
            ys_b = cy_t[:, None, None] + np.array([r_start, r_end])[None, None, :] * np.sin(thetas)[None, :, None]
            z0_b = int(math.floor(z_tile.min())) - box_pad
            z1_b = int(math.ceil(z_tile.max())) + box_pad + 1
            y0_b = int(math.floor(ys_b.min())) - box_pad
            y1_b = int(math.ceil(ys_b.max())) + box_pad + 1
            x0_b = int(math.floor(xs_b.min())) - box_pad
            x1_b = int(math.ceil(xs_b.max())) + box_pad + 1
            ct_box = ct_source.read_box(z0_b, z1_b, y0_b, y1_b, x0_b, x1_b)
            origin_zyx = (z0_b, y0_b, x0_b)
            m7_box = None
            if m7_source is not None:
                assert isinstance(m7_source, S3ZarrVolume)
                m7_raw = m7_source.read_box(z0_b, z1_b, y0_b, y1_b, x0_b, x1_b)
                m7_box = (m7_raw.astype(np.float32) / 255.0) if m7_raw.dtype == np.uint8 else m7_raw.astype(np.float32, copy=False)
            las = None
            if lasagna_manifest is not None:
                las = load_lasagna_slab(lasagna_manifest, ct_source.shape, z0_b, z1_b, y0_b, y1_b, x0_b, x1_b)
        io_s += time.perf_counter() - t_io0

        t_sv0 = time.perf_counter()
        slab = resample_to_polar(
            ct_box,
            origin_zyx,
            umbilicus,
            z_values=z_tile,
            theta_start=theta_start,
            theta_end=theta_end,
            dtheta=dtheta,
            r_start=r_start,
            r_end=r_end,
            dr=dr,
            m7_box=m7_box,
            lasagna=las,
            theta_wraps=full_circle,
        )
        guide = (
            slab.m7
            if (slab.m7 is not None and modality in ("auto", "ct+m7"))
            else (lasagna_cos_sign * slab.las_cos if (slab.las_cos is not None and modality in ("auto", "ct+lasagna")) else slab.ct)
        )
        estimate_local_slopes(slab, source_field=guide)
        cv = extract_ray_crossings(
            slab,
            modality=modality,
            lasagna_cos_sign=lasagna_cos_sign,
            min_sep_frac=min_sep_frac,
        )
        mod_resolved = cv.modality
        bf = compute_burgers_field(
            cv,
            w_theta=w_theta,
            w_z=w_z,
            max_match_frac=max_match_frac,
            min_bridge=min_bridge,
            spacing_sigma=spacing_sigma,
            enable_ct_ghost_guard=enable_ct_ghost_guard,
        )
        _accumulate_burgers_stats(bf, core0, core1, b_stats)
        rays_t = certify_and_split_rays(cv, bf, mode="curlwind", threshold=threshold, min_crossings=min_crossings)
        for r in rays_t:
            if core0 <= r.iz < core1:
                all_rays.append(
                    CertifiedRay(
                        iz=t0 + r.iz,
                        it=r.it,
                        z=r.z,
                        y0=r.y0,
                        x0=r.x0,
                        theta=r.theta,
                        r_crossings=r.r_crossings,
                        levels=r.levels,
                        orig_indices=r.orig_indices,
                        edge_confidences=r.edge_confidences,
                    )
                )
        if include_same_winding and len(all_tracks) < max_tracks:
            tracks_t = extract_same_winding_tracks(cv, bf, threshold=threshold, min_points=min_track_points, max_tracks=max_tracks)
            for tr in tracks_t:
                iz_loc = int(tr.iz_indices[0])
                if core0 <= iz_loc < core1:
                    all_tracks.append(
                        SameWindingTrack(
                            track_id=len(all_tracks),
                            points_zyx=tr.points_zyx,
                            iz_indices=tr.iz_indices + t0,
                            it_indices=tr.it_indices,
                            min_confidence=tr.min_confidence,
                        )
                    )
                    if len(all_tracks) >= max_tracks:
                        break
        solve_s += time.perf_counter() - t_sv0

        ws_now = _get_ws_mb()
        if ws_now > 0.0:
            tile_ws_mb.append(round(ws_now, 1))

        del ct_box, m7_box, las, slab, cv, bf, rays_t
        if collect_gc:
            gc.collect()

    all_rays.sort(key=lambda r: (r.iz, r.it, int(r.orig_indices[0]) if r.orig_indices.size else 0))

    store_ver = None
    pcl_info = None
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        store_dir = out_p / "crossings_store"
        extra_meta = {
            "modality": mod_resolved,
            "streaming": True,
            "num_tiles": len(tile_plan),
            "tile_z_samples": int(tile_z_samples),
            "overlap_z_samples": ov,
            "threshold": float(threshold),
        }
        if source_extra_metadata:
            extra_meta.update(source_extra_metadata)
        export_winding_inference_crossings(
            all_rays,
            store_dir,
            max_rays_per_shard=max_rays_per_shard,
            coord_scale=coord_scale,
            extra_metadata=extra_meta,
        )
        store_ver = verify_winding_inference_store(
            store_dir,
            z_to_umbilicus_yx=lambda z: umbilicus.center_yx(z / coord_scale) * coord_scale,
        )
        pcl_info = export_vc3d_point_collections(
            all_rays, all_tracks, out_p / "pcls.json", coord_scale=coord_scale
        )

    wall_s = time.perf_counter() - t_wall0
    total_polar_rays = nz * ntheta
    zero_curl_pct = round(
        100.0 * (1.0 - (b_stats["burgers_1step"] + b_stats["burgers_multi"]) / max(b_stats["total_edges"], 1)),
        2,
    )
    stats: Dict[str, Any] = {
        "modality": mod_resolved,
        "num_tiles": len(tile_plan),
        "tile_plan": [list(t) for t in tile_plan],
        "tile_z_samples": int(tile_z_samples),
        "overlap_z_samples": ov,
        "total_polar_rays": int(total_polar_rays),
        "n_certified_rays": len(all_rays),
        "n_certified_crossings": int(sum(r.r_crossings.size for r in all_rays)),
        "n_same_winding_tracks": len(all_tracks),
        "burgers_stats": b_stats,
        "zero_curl_edge_pct": zero_curl_pct,
        "io_s": round(io_s, 3),
        "solve_s": round(solve_s, 3),
        "wall_s": round(wall_s, 3),
        "rays_per_sec": round(total_polar_rays / max(solve_s, 1e-6), 1),
        "tile_ws_mb": tile_ws_mb,
        "min_tile_ws_mb": round(min(tile_ws_mb), 1) if tile_ws_mb else None,
        "max_tile_ws_mb": round(max(tile_ws_mb), 1) if tile_ws_mb else None,
        "villa_store_verification": store_ver,
        "vc3d_pcls_export": pcl_info,
    }
    if output_dir is not None:
        (Path(output_dir) / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return all_rays, stats
