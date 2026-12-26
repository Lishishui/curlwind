r"""RTX 4060 PyTorch GPU spiral-fitting validation consuming native winding_inference_crossings v1 stores.

Run with sheetlock's CUDA venv:
  $env:PYTHONPATH='f:\ai\test\curlwind\src;f:\ai\test\curlwind'
  f:\ai\test\sheetlock\.venv\Scripts\python.exe f:\ai\test\curlwind\benchmarks\run_gpu_spiral_fit.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmarks.run_real_benchmarks import (
    PHERC0139_TF_KEY,
    PHERC0139_UMB_KEY,
    PHERC1667_PYRAMID_L5,
    build_gt_ray_table,
    collect_gt_eval_points,
)
from curlwind.gpu_fit import fit_winding_field_gpu_from_store
from curlwind.io_s3 import (
    S3ZarrVolume,
    estimate_umbilicus_from_pyramid,
    load_lasagna_slab,
    load_tifxyz,
    load_transformed_umbilicus,
)
from curlwind.polar import PolarSlab, estimate_local_slopes, resample_to_polar
from curlwind.detector import extract_ray_crossings
from curlwind.topology import build_same_winding_pairs, compute_burgers_field
from curlwind.winding_fit import evaluate_winding_field

ROOT = Path(__file__).resolve().parents[1]
STORE_DIR = ROOT / "outputs" / "stores"
BENCH_JSON = ROOT / "benchmarks" / "results.json"
STREAM_JSON = ROOT / "_scratch" / "curlwind_1024_streaming.json"


def _make_same_pairs_from_slab(slab, modality: str, lasagna_cos_sign: float = 1.0, threshold: float = 0.75):
    cv = extract_ray_crossings(slab, modality=modality, lasagna_cos_sign=lasagna_cos_sign)
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)
    return build_same_winding_pairs(cv, bf, threshold=threshold, certified=True)


def main() -> None:
    ct139 = S3ZarrVolume("PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0")
    m7139 = S3ZarrVolume(
        "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
    )
    umb139 = load_transformed_umbilicus(PHERC0139_UMB_KEY, PHERC0139_TF_KEY)
    meshes139 = {
        w: load_tifxyz(f"PHerc0139/segments/{s}/mesh/{s.split('-')[0]}-on-20250728140407-9.362um.tifxyz")
        for w, s in [
            (25, "20250108000000-w025_2025010863"),
            (26, "20250108000001-w026_2025010854"),
            (27, "20250108000002-w027_2025010845"),
            (28, "20250108000003-w028_2025010836"),
            (29, "20250108000004-w029_2025010827"),
            (30, "20250108000005-w030_2025010818"),
        ]
    }

    gpu_results = {}

    # 1. PHerc0139 R2 pinch & R1 compressed
    for key, store_name, z_vals, th0, th1, r0, r1, y0, y1, x0, x1 in [
        ("pherc0139_r2_pinch", "pherc0139_r2_pinch", np.arange(2848, 2912, 4, dtype=np.float64), -3.02, -2.05, 405.0, 625.0, 2560, 3260, 2176, 2720),
        ("pherc0139_r1_compressed", "pherc0139_r1_compressed", np.arange(5152, 5216, 4, dtype=np.float64), 1.14, 1.86, 595.0, 810.0, 3968, 4352, 2688, 3328),
    ]:
        z0, z1 = int(z_vals[0]) - 2, int(z_vals[-1]) + 3
        slab = resample_to_polar(
            ct139.read_box(z0, z1, y0, y1, x0, x1),
            (z0, y0, x0),
            umb139,
            z_values=z_vals,
            theta_start=th0,
            theta_end=th1,
            dtheta=0.008,
            r_start=r0,
            r_end=r1,
            dr=0.5,
            m7_box=m7139.read_box(z0, z1, y0, y1, x0, x1).astype(np.float32) / 255.0,
        )
        estimate_local_slopes(slab, source_field=slab.m7)
        gt = build_gt_ray_table(meshes139, slab)
        gt_pts, gt_w = collect_gt_eval_points(gt, slab)
        sp, st = _make_same_pairs_from_slab(slab, "ct+m7")

        mdl_rel, st_rel = fit_winding_field_gpu_from_store(
            STORE_DIR / store_name, umb139,
            z_range=(float(z_vals[0]), float(z_vals[-1])), theta_range=(th0, th1), r_range=(r0, r1),
            same_winding_pairs=None, gz=5, gt=24, gr=16, steps=450, lr=0.08,
        )
        ev_rel = evaluate_winding_field(mdl_rel, gt_pts, gt_w)

        mdl_full, st_full = fit_winding_field_gpu_from_store(
            STORE_DIR / store_name, umb139,
            z_range=(float(z_vals[0]), float(z_vals[-1])), theta_range=(th0, th1), r_range=(r0, r1),
            same_winding_pairs=(sp, st), gz=5, gt=24, gr=16, steps=450, lr=0.08,
        )
        ev_full = evaluate_winding_field(mdl_full, gt_pts, gt_w)
        mdl_vs, st_vs = fit_winding_field_gpu_from_store(
            STORE_DIR / store_name, umb139,
            z_range=(float(z_vals[0]), float(z_vals[-1])), theta_range=(th0, th1), r_range=(r0, r1),
            same_winding_pairs=(sp, st), loss_mode="villa_split", gz=5, gt=24, gr=16, steps=450, lr=0.08,
        )
        ev_vs = evaluate_winding_field(mdl_vs, gt_pts, gt_w)
        gpu_results[key] = {
            "radial_only_store": {**st_rel, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev_rel.items()}},
            "store_plus_same_winding": {**st_full, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev_full.items()}},
            "villa_split_plus_same_winding": {**st_vs, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev_vs.items()}},
        }
        print(f"GPU [{key:24s}] radial MAE={ev_rel['mae_wraps']:.4f} | +same MAE={ev_full['mae_wraps']:.4f} w50={ev_full['within_050_pct']:.1f}% | villa_split MAE={ev_vs['mae_wraps']:.4f} w50={ev_vs['within_050_pct']:.1f}% ({st_vs['fit_time_s']:.2f}s, {st_vs['peak_vram_mb']:.1f} MB VRAM, {st_vs['device']})")

    # 2. PHerc1667 ct+lasagna (ZERO m7, coord_scale=4.0)
    ct1667 = S3ZarrVolume("PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2")
    meshes1667 = {
        w: load_tifxyz(f"PHerc1667/segments/{s}", coord_scale=0.25)
        for w, s in [
            (28, "20251208130119-w028_20251208130119156_flatboi/mesh/20251208130119-on-20251217075048-2.399um.tifxyz"),
            (29, "20251212185248-w029_20251212185248662_flatboi/mesh/20251212185248-on-20251217075048-2.399um.tifxyz"),
            (30, "20251220020000-w030_2025122002_flatboi/mesh/20251220020000-on-20251217075048-2.399um.tifxyz"),
            (31, "20251223230000-w031_2025122323_flatboi/mesh/20251223230000-on-20251217075048-2.399um.tifxyz"),
            (32, "20260105050000-w032_2026010505_flatboi/mesh/20260105050000-on-20251217075048-2.399um.tifxyz"),
            (33, "20260110010000-w033_2026011001_flatboi/mesh/20260110010000-on-20251217075048-2.399um.tifxyz"),
            (34, "20260115160000-w034_2026011516_flatboi/mesh/20260115160000-on-20251217075048-2.399um.tifxyz"),
            (35, "20260116230000-w035_2026011623_flatboi/mesh/20260116230000-on-20251217075048-2.399um.tifxyz"),
        ]
    }
    z_vals16 = np.arange(3984, 4018, 2, dtype=np.float64)
    z0, z1, y0, y1, x0, x1 = 3980, 4020, 2600, 2980, 1300, 1700
    las = load_lasagna_slab(
        "PHerc1667/representations/predictions/lasagna/20251217075048-lasagna-20260419180421-L2/PHerc1667-20251217075048-lasagna-20260724.lasagna.json",
        ct1667.shape, z0, z1, y0, y1, x0, x1,
    )
    umb16 = estimate_umbilicus_from_pyramid(PHERC1667_PYRAMID_L5, float(z_vals16[0]), float(z_vals16[-1]), z_scale=8.0, xy_scale=8.0)
    sl16 = resample_to_polar(
        ct1667.read_box(z0, z1, y0, y1, x0, x1), (z0, y0, x0), umb16,
        z_values=z_vals16, theta_start=1.39, theta_end=1.74, dtheta=0.0055, r_start=860.0, r_end=1185.0, dr=0.5, lasagna=las,
    )
    estimate_local_slopes(sl16, source_field=sl16.las_cos)
    gt16 = build_gt_ray_table(meshes1667, sl16, z_pad=20.0)
    gt16_pts, gt16_w = collect_gt_eval_points(gt16, sl16)
    sp16, st16 = _make_same_pairs_from_slab(sl16, "ct+lasagna")
    mdl16_r, st16_r = fit_winding_field_gpu_from_store(
        STORE_DIR / "pherc1667_lasagna", umb16,
        z_range=(float(z_vals16[0]), float(z_vals16[-1])), theta_range=(1.39, 1.74), r_range=(860.0, 1185.0),
        coord_scale=4.0, same_winding_pairs=None, gz=5, gt=24, gr=16, steps=450, lr=0.08,
    )
    ev16_r = evaluate_winding_field(mdl16_r, gt16_pts, gt16_w)
    mdl16_f, st16_f = fit_winding_field_gpu_from_store(
        STORE_DIR / "pherc1667_lasagna", umb16,
        z_range=(float(z_vals16[0]), float(z_vals16[-1])), theta_range=(1.39, 1.74), r_range=(860.0, 1185.0),
        coord_scale=4.0, same_winding_pairs=(sp16, st16), gz=5, gt=24, gr=16, steps=450, lr=0.08,
    )
    ev16_f = evaluate_winding_field(mdl16_f, gt16_pts, gt16_w)
    mdl16_vs, st16_vs = fit_winding_field_gpu_from_store(
        STORE_DIR / "pherc1667_lasagna", umb16,
        z_range=(float(z_vals16[0]), float(z_vals16[-1])), theta_range=(1.39, 1.74), r_range=(860.0, 1185.0),
        coord_scale=4.0, same_winding_pairs=(sp16, st16), loss_mode="villa_split", gz=5, gt=24, gr=16, steps=450, lr=0.08,
    )
    ev16_vs = evaluate_winding_field(mdl16_vs, gt16_pts, gt16_w)
    gpu_results["pherc1667_lasagna"] = {
        "radial_only_store": {**st16_r, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev16_r.items()}},
        "store_plus_same_winding": {**st16_f, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev16_f.items()}},
        "villa_split_plus_same_winding": {**st16_vs, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev16_vs.items()}},
    }
    print(f"GPU [{'pherc1667_lasagna':24s}] radial MAE={ev16_r['mae_wraps']:.4f} | +same MAE={ev16_f['mae_wraps']:.4f} w50={ev16_f['within_050_pct']:.1f}% | villa_split MAE={ev16_vs['mae_wraps']:.4f} w50={ev16_vs['within_050_pct']:.1f}% ({st16_vs['fit_time_s']:.2f}s, {st16_vs['peak_vram_mb']:.1f} MB VRAM)")

    # 3. PHerc0139 1,024-slice multi-shard streaming store (256 z-samples, 9.59 mm)
    s1024_dir = STORE_DIR / "pherc0139_1024sl_streaming"
    if s1024_dir.is_dir():
        z_vals_l = np.arange(4400, 5424, 4, dtype=np.float64)
        th0, th1, dtheta, r0, r1 = 1.14, 1.86, 0.008, 550.0, 770.0
        ntheta = max(2, int(round((th1 - th0) / dtheta)) + 1)
        thetas = np.linspace(th0, th1, ntheta)
        rs = np.arange(r0, r1 + 1e-9, 0.5)
        cx_all, cy_all = umb139.center_xy(z_vals_l)
        dummy_slab = PolarSlab(
            ct=np.empty((z_vals_l.size, ntheta, 1), dtype=np.float32),
            zs=z_vals_l, thetas=thetas, rs=rs,
            cx=np.asarray(cx_all, dtype=np.float64), cy=np.asarray(cy_all, dtype=np.float64),
            dz=4.0, dtheta=float(thetas[1] - thetas[0]), dr=0.5, theta_wraps=False,
        )
        gt_l = build_gt_ray_table(meshes139, dummy_slab)
        gt_l_pts, gt_l_w = collect_gt_eval_points(gt_l, dummy_slab)
        # Also sample multi-shard store purely on GPU (radial-only, verifying zero schema/dtype friction across ALL shards!)
        mdl_l, st_l = fit_winding_field_gpu_from_store(
            s1024_dir, umb139,
            z_range=(float(z_vals_l[0]), float(z_vals_l[-1])), theta_range=(th0, th1), r_range=(r0, r1),
            same_winding_pairs=None, gz=17, gt=24, gr=18, max_rel_pairs=350_000, steps=500, lr=0.08,
        )
        ev_l = evaluate_winding_field(mdl_l, gt_l_pts, gt_l_w)
        # Dense tile-bridged Δw=0 pairs exported by streaming v0.4.0!
        same_npz = ROOT / "outputs" / "pherc0139_1024sl_streaming" / "same_winding_pairs.npz"
        mdl_lf, st_lf = fit_winding_field_gpu_from_store(
            s1024_dir, umb139,
            z_range=(float(z_vals_l[0]), float(z_vals_l[-1])), theta_range=(th0, th1), r_range=(r0, r1),
            same_winding_npz=same_npz if same_npz.is_file() else None,
            gz=17, gt=24, gr=18, max_rel_pairs=350_000, steps=500, lr=0.08,
        )
        ev_lf = evaluate_winding_field(mdl_lf, gt_l_pts, gt_l_w)
        mdl_lvs, st_lvs = fit_winding_field_gpu_from_store(
            s1024_dir, umb139,
            z_range=(float(z_vals_l[0]), float(z_vals_l[-1])), theta_range=(th0, th1), r_range=(r0, r1),
            same_winding_npz=same_npz if same_npz.is_file() else None,
            loss_mode="villa_split",
            gz=17, gt=24, gr=18, max_rel_pairs=350_000, steps=500, lr=0.08,
        )
        ev_lvs = evaluate_winding_field(mdl_lvs, gt_l_pts, gt_l_w)
        gpu_results["pherc0139_1024sl_streaming"] = {
            "radial_only_store": {**st_l, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev_l.items()}},
            "store_plus_dense_same_winding": {**st_lf, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev_lf.items()}},
            "villa_split_plus_dense_same_winding": {**st_lvs, **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev_lvs.items()}},
        }
        print(f"GPU [{'pherc0139_1024sl_stream':24s}] shards={st_lf['store_num_shards']} same={st_lf['n_same_pairs']} | radial={ev_l['mae_wraps']:.4f} | +dense={ev_lf['mae_wraps']:.4f} w50={ev_lf['within_050_pct']:.1f}% | villa_split={ev_lvs['mae_wraps']:.4f} w50={ev_lvs['within_050_pct']:.1f}% ({st_lvs['fit_time_s']:.2f}s, {st_lvs['peak_vram_mb']:.1f} MB VRAM)")

    # Merge GPU + streaming results cleanly into benchmarks/results.json
    results = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    results["version"] = "0.4.0"
    results["gpu_spiral_fitting"] = gpu_results
    if STREAM_JSON.is_file():
        results["pherc0139_1024sl_streaming"] = json.loads(STREAM_JSON.read_text(encoding="utf-8"))
    BENCH_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Merged GPU spiral-fitting + 1024-slice streaming into {BENCH_JSON}")


if __name__ == "__main__":
    main()
