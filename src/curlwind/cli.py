"""Command-line entry point for curlwind."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .detector import extract_ray_crossings
from .export_villa import (
    export_vc3d_point_collections,
    export_winding_inference_crossings,
    merge_winding_inference_stores,
    validate_vc3d_point_collections,
    verify_winding_inference_store,
)
from .io_s3 import (
    S3ZarrVolume,
    estimate_umbilicus_from_pyramid,
    load_transformed_umbilicus,
    load_umbilicus,
    sample_lasagna_to_polar,
)
from .polar import (
    estimate_local_slopes,
    estimate_spiral_outward_sense,
    resample_to_polar,
)
from .streaming import extract_streaming
from .topology import run_curlwind


def _cmd_verify(args: argparse.Namespace) -> int:
    z_fn = None
    if args.umbilicus:
        if args.transform:
            umb = load_transformed_umbilicus(args.umbilicus, args.transform)
        else:
            umb = load_umbilicus(args.umbilicus, scale=args.umbilicus_scale)
        z_fn = umb.center_yx
    report = verify_winding_inference_store(args.store_dir, z_to_umbilicus_yx=z_fn)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    z_vals = np.arange(args.z0, args.z1, args.dz, dtype=np.float64)
    if args.umbilicus:
        if args.transform:
            umb = load_transformed_umbilicus(args.umbilicus, args.transform)
        else:
            umb = load_umbilicus(args.umbilicus, scale=args.umbilicus_scale)
    elif args.pyramid_l5:
        umb = estimate_umbilicus_from_pyramid(
            args.pyramid_l5,
            float(z_vals[0]),
            float(z_vals[-1]),
            z_scale=args.pyramid_scale,
            xy_scale=args.pyramid_scale,
        )
    else:
        raise SystemExit("Provide --umbilicus (optionally with --transform) or --pyramid-l5")

    ct_vol = S3ZarrVolume(args.ct)
    if int(getattr(args, "tile_z", 0)) > 0:
        m7_vol = S3ZarrVolume(args.m7) if args.m7 else None
        _, summary = extract_streaming(
            ct_vol,
            umb,
            z_values=z_vals,
            theta_start=args.theta0,
            theta_end=args.theta1,
            dtheta=args.dtheta,
            r_start=args.r0,
            r_end=args.r1,
            dr=args.dr,
            m7_source=m7_vol,
            lasagna_manifest=args.lasagna,
            modality=args.modality,
            lasagna_cos_sign=args.lasagna_cos_sign,
            full_circle=args.full_circle,
            tile_z_samples=int(args.tile_z),
            overlap_z_samples=(int(args.overlap_z) if args.overlap_z > 0 else None),
            threshold=args.threshold,
            coord_scale=args.coord_scale,
            max_rays_per_shard=args.max_rays_per_shard,
            output_dir=args.out,
            source_extra_metadata={"ct": args.ct},
        )
        print(json.dumps(summary, indent=2))
        return 0

    cx, cy = umb.center_xy(z_vals)
    thetas = (
        np.linspace(args.theta0, args.theta0 + 2.0 * math.pi, max(4, int(round(2.0 * math.pi / args.dtheta))), endpoint=False)
        if args.full_circle
        else np.linspace(args.theta0, args.theta1, max(2, int(round((args.theta1 - args.theta0) / args.dtheta)) + 1))
    )
    pad = 6
    z0_b = int(math.floor(z_vals.min())) - pad
    z1_b = int(math.ceil(z_vals.max())) + pad + 1
    xs_b = cx[:, None, None] + np.array([args.r0, args.r1])[None, None, :] * np.cos(thetas)[None, :, None]
    ys_b = cy[:, None, None] + np.array([args.r0, args.r1])[None, None, :] * np.sin(thetas)[None, :, None]
    y0_b = int(math.floor(ys_b.min())) - pad
    y1_b = int(math.ceil(ys_b.max())) + pad + 1
    x0_b = int(math.floor(xs_b.min())) - pad
    x1_b = int(math.ceil(xs_b.max())) + pad + 1

    ct_box = ct_vol.read_box(z0_b, z1_b, y0_b, y1_b, x0_b, x1_b)
    m7_box = None
    las_polar = None
    if args.m7:
        m7_vol = S3ZarrVolume(args.m7)
        m7_box = m7_vol.read_box(z0_b, z1_b, y0_b, y1_b, x0_b, x1_b).astype(np.float32) / 255.0
    if args.lasagna:
        nr = max(4, int(round((args.r1 - args.r0) / args.dr)) + 1)
        rs = np.linspace(args.r0, args.r1, nr)
        las_polar = sample_lasagna_to_polar(args.lasagna, ct_vol.shape, z_vals, cy, cx, thetas, rs)

    slab = resample_to_polar(
        ct_box,
        (z0_b, y0_b, x0_b),
        umb,
        z_values=z_vals,
        theta_start=args.theta0,
        theta_end=args.theta1,
        dtheta=args.dtheta,
        r_start=args.r0,
        r_end=args.r1,
        dr=args.dr,
        m7_box=m7_box,
        lasagna_polar=las_polar,
        theta_wraps=args.full_circle,
    )
    guide = (
        slab.m7
        if (slab.m7 is not None and args.modality in ("auto", "ct+m7"))
        else (
            args.lasagna_cos_sign * slab.las_cos
            if (slab.las_cos is not None and args.modality in ("auto", "ct+lasagna"))
            else slab.ct
        )
    )
    estimate_local_slopes(slab, source_field=guide)
    sense_est = estimate_spiral_outward_sense(slab)
    sense_dict = sense_est.to_dict()
    cv = extract_ray_crossings(slab, modality=args.modality, lasagna_cos_sign=args.lasagna_cos_sign)
    result = run_curlwind(cv, threshold=args.threshold)

    out_dir = Path(args.out)
    store_dir = out_dir / "crossings_store"
    export_winding_inference_crossings(
        result.certified_rays,
        store_dir,
        max_rays_per_shard=args.max_rays_per_shard,
        coord_scale=args.coord_scale,
        spiral_outward_sense=sense_dict,
        extra_metadata={"ct": args.ct, "modality": cv.modality, "threshold": args.threshold},
    )
    pcl_info = export_vc3d_point_collections(
        result.certified_rays,
        result.same_winding_tracks,
        out_dir / "pcls.json",
        coord_scale=args.coord_scale,
    )
    pcl_val = validate_vc3d_point_collections(out_dir / "pcls.json")
    ver = verify_winding_inference_store(
        store_dir, z_to_umbilicus_yx=lambda z: umb.center_yx(z / args.coord_scale) * args.coord_scale
    )
    summary = {
        "modality": cv.modality,
        "slab_shape": list(slab.shape),
        "spiral_outward_sense": sense_dict,
        "n_certified_rays": len(result.certified_rays),
        "n_same_winding_tracks": len(result.same_winding_tracks),
        "villa_store": ver,
        "vc3d_pcls": pcl_info,
        "vc3d_pcls_validation": pcl_val,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    z_fn = None
    if args.umbilicus:
        if args.transform:
            umb = load_transformed_umbilicus(args.umbilicus, args.transform)
        else:
            umb = load_umbilicus(args.umbilicus, scale=args.umbilicus_scale)
        z_fn = umb.center_yx
    report = merge_winding_inference_stores(
        args.stores,
        args.out,
        weights=args.weights,
        balance=bool(args.balance),
        max_rays_per_store=args.max_rays_per_store,
        max_total_rays=args.max_total_rays,
        max_rays_per_shard=args.max_rays_per_shard,
        seed=args.seed,
        z_range=tuple(args.z_range) if args.z_range is not None else None,
        z_to_umbilicus_yx=z_fn,
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="curlwind",
        description="Scale-invariant discrete Burgers-vector relative-winding constraint generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify a winding_inference_crossings v1 store.")
    p_ver.add_argument("store_dir", type=Path, help="Path to exported store directory.")
    p_ver.add_argument("--umbilicus", type=str, default=None)
    p_ver.add_argument("--transform", type=str, default=None)
    p_ver.add_argument("--umbilicus-scale", type=float, default=1.0)
    p_ver.set_defaults(func=_cmd_verify)

    p_ext = sub.add_parser("extract", help="Extract certified relative-winding rays from S3 Zarr.")
    p_ext.add_argument("--ct", required=True, help="S3 key or URL to Zarr v2 CT level.")
    p_ext.add_argument("--m7", default=None, help="Optional S3 key/URL to m7 surface probability Zarr.")
    p_ext.add_argument("--lasagna", default=None, help="Optional S3 key/URL to lasagna.json manifest.")
    p_ext.add_argument("--lasagna-cos-sign", type=float, default=1.0)
    p_ext.add_argument("--modality", default="auto", choices=["auto", "ct+m7", "ct+lasagna", "ct-only"])
    p_ext.add_argument("--umbilicus", default=None, help="Umbilicus JSON path/S3 key/URL.")
    p_ext.add_argument("--transform", default=None, help="Optional 3x4 affine transform.json for umbilicus.")
    p_ext.add_argument("--umbilicus-scale", type=float, default=1.0)
    p_ext.add_argument("--pyramid-l5", default=None, help="Coarse CT pyramid Zarr for blind centerline.")
    p_ext.add_argument("--pyramid-scale", type=float, default=8.0)
    p_ext.add_argument("--z0", type=float, required=True)
    p_ext.add_argument("--z1", type=float, required=True)
    p_ext.add_argument("--dz", type=float, default=4.0)
    p_ext.add_argument("--theta0", type=float, default=-math.pi)
    p_ext.add_argument("--theta1", type=float, default=math.pi)
    p_ext.add_argument("--dtheta", type=float, default=0.008)
    p_ext.add_argument("--full-circle", action="store_true")
    p_ext.add_argument("--r0", type=float, required=True)
    p_ext.add_argument("--r1", type=float, required=True)
    p_ext.add_argument("--dr", type=float, default=0.5)
    p_ext.add_argument("--threshold", type=float, default=0.75)
    p_ext.add_argument("--coord-scale", type=float, default=1.0)
    p_ext.add_argument("--max-rays-per-shard", type=int, default=None)
    p_ext.add_argument("--tile-z", type=int, default=0, help="Enable constant-memory axial-tiled streaming with given z-samples per tile.")
    p_ext.add_argument("--overlap-z", type=int, default=0, help="Overlap z-samples between tiles (default: max(2*w_z, 4)).")
    p_ext.add_argument("--out", required=True, help="Output directory for store and pcls.json.")
    p_ext.set_defaults(func=_cmd_extract)

    p_mrg = sub.add_parser("merge", help="Merge multiple winding_inference_crossings v1 stores.")
    p_mrg.add_argument("--stores", nargs="+", required=True, help="Input store directories to merge.")
    p_mrg.add_argument("--weights", nargs="+", type=float, default=None, help="Optional per-store positive ray weights.")
    p_mrg.add_argument("--balance", action="store_true", help="Subsample each input store equally to min(ray_counts).")
    p_mrg.add_argument("--max-rays-per-store", type=int, default=None)
    p_mrg.add_argument("--max-total-rays", type=int, default=None)
    p_mrg.add_argument("--max-rays-per-shard", type=int, default=None)
    p_mrg.add_argument("--z-range", nargs=2, type=float, default=None, metavar=("Z0", "Z1"), help="Optional [Z0, Z1) axial filter applied before balancing/weighting.")
    p_mrg.add_argument("--seed", type=int, default=0)
    p_mrg.add_argument("--umbilicus", default=None)
    p_mrg.add_argument("--transform", default=None)
    p_mrg.add_argument("--umbilicus-scale", type=float, default=1.0)
    p_mrg.add_argument("--out", required=True, help="Output merged store directory.")
    p_mrg.set_defaults(func=_cmd_merge)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
