#!/usr/bin/env python3
"""End-to-end unmodified ScrollPrize/villa fit_spiral.py CLI benchmark (WSL2 Linux + C++ vc_object_store + Triton).

Subcommands (run inside WSL2 with villa's Python 3.14 .venv):
  prepare  Build phercparis4_outer_shell.vcobj and the 4 input manifests.
  run      Execute unmodified fit_spiral.py CLI for chosen conditions/steps/seeds.
  eval     Evaluate saved checkpoint_fitted.ckpt files on held-out PHercParis4 GT.

Example:
  cd /root/villa_p2/villa/spiral-fitting
  .venv/bin/python /mnt/f/ai/test/curlwind/benchmarks/run_fit_spiral_wsl2.py prepare
  .venv/bin/python /mnt/f/ai/test/curlwind/benchmarks/run_fit_spiral_wsl2.py run --conditions curlwind_v051 --steps 200 --seeds 0 --tag smoke
  .venv/bin/python /mnt/f/ai/test/curlwind/benchmarks/run_fit_spiral_wsl2.py eval --tag smoke --out /tmp/smoke_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

VILLA_DIR = Path(os.environ.get("VILLA_DIR", "/root/villa_p2/villa/spiral-fitting"))
DATA_ROOT = Path(os.environ.get("P2_DATA_ROOT", "/root/villa_p2/data"))
CACHE_DIR = Path(os.environ.get("P2_CACHE_DIR", "/root/villa_p2/cache"))
RUNS_ROOT = Path(os.environ.get("P2_RUNS_ROOT", "/root/villa_p2/runs"))

VOLUME_UUID = "20260411134726"
Z_BEGIN = 15308
Z_END = 15564
BASE_SHAPE_L2 = [18946, 8174, 8174]
VOXEL_SIZE_UM = 9.6
SENSE = "CW"

LASAGNA_MANIFEST_NAME = "PHercParis4-20260411134726-las-sd2-5b17ff6c.lasagna.json"
OUTER_SHELL_NS = str(uuid.uuid5(uuid.NAMESPACE_DNS, "curlwind.phercparis4.outer_shell"))

CONDITIONS: Dict[str, Dict[str, Any]] = {
    "grad_mag": {
        "dense_spacing_mode": "grad_mag",
        "input_use_gradient_magnitude": True,
        "input_use_winding_inference": False,
        "store_rel": None,
    },
    "official_7gpu_neural": {
        "dense_spacing_mode": "winding_model",
        "input_use_gradient_magnitude": False,
        "input_use_winding_inference": True,
        "store_rel": "stores/official_7gpu",
    },
    "curlwind_v051": {
        "dense_spacing_mode": "winding_model",
        "input_use_gradient_magnitude": False,
        "input_use_winding_inference": True,
        "store_rel": "stores/curlwind_v051",
    },
    "merged_50_50": {
        "dense_spacing_mode": "winding_model",
        "input_use_gradient_magnitude": False,
        "input_use_winding_inference": True,
        "store_rel": "stores/merged_50_50",
    },
    "curlwind_full_r": {
        "dense_spacing_mode": "winding_model",
        "input_use_gradient_magnitude": False,
        "input_use_winding_inference": True,
        "store_rel": "stores/curlwind_full_r",
    },
    "merged_full_r_50_50": {
        "dense_spacing_mode": "winding_model",
        "input_use_gradient_magnitude": False,
        "input_use_winding_inference": True,
        "store_rel": "stores/merged_full_r_50_50",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_path(cond: str) -> Path:
    return DATA_ROOT / f"inputs_{cond}.json"


def store_vcobj_path() -> Path:
    return DATA_ROOT / "phercparis4_outer_shell.vcobj"


def cmd_prepare(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(VILLA_DIR))
    from vc_object_store import ObjectStore

    vcobj = store_vcobj_path()
    shell_dir = DATA_ROOT / "outer_shell"
    if not shell_dir.is_dir():
        raise FileNotFoundError(f"Missing outer_shell dir: {shell_dir}")

    if vcobj.exists():
        print(f"Removing existing {vcobj} for clean rebuild")
        for p in vcobj.parent.glob(vcobj.name + "*"):
            p.unlink()

    print(f"Creating {vcobj} with official outer_shell tagged 'spiral-outer-shell'...")
    from tifxyz import load_tifxyz
    shell = load_tifxyz(str(shell_dir))
    zyxs = shell.zyxs.numpy().astype(np.float32)
    invalid = np.all(zyxs == -1, axis=-1)
    xyz = np.ascontiguousarray(zyxs[..., ::-1], dtype="<f4")
    xyz[invalid] = -1.0
    scale = [float(v) for v in shell.scale.tolist()]
    arrays = [
        {"name": "points", "dtype": "<f4", "shape": list(xyz.shape), "data": xyz.tobytes()},
    ]
    with ObjectStore.create(str(vcobj), author="curlwind-p2") as db:
        uid = db.upsert_object({
            "kind": "surface",
            "tags": ["spiral-outer-shell"],
            "meta": {"coordinates": {"volume_uuid": VOLUME_UUID, "scale_factor": 1}, "source_uuid": str(shell.uuid)},
        })
        db.put_geometry(uid, {"kind": "surface", "attributes": {"scale": scale}, "arrays": arrays})
        objs = db.objects_by_kind("surface")
        print(f"Surface objects in store: {len(objs)}")
        for o in objs:
            print(" ", o.get("uuid"), o.get("tags"), o.get("meta", {}).get("coordinates"))

    # Write schema_version=1 manifests for requested or available conditions
    las_manifest = str(DATA_ROOT / "lasagna" / LASAGNA_MANIFEST_NAME)
    umb_path = str(DATA_ROOT / "umbilicus.json")
    selected = args.conditions if args.conditions else [
        c for c, spec in CONDITIONS.items()
        if spec["store_rel"] is None or (DATA_ROOT / spec["store_rel"] / "manifest.json").is_file()
    ]
    for cond in selected:
        spec = CONDITIONS[cond]
        doc: Dict[str, Any] = {
            "schema_version": 1,
            "volume_uuid": VOLUME_UUID,
            "scroll": {
                "name": "PHercParis4",
                "voxel_size_um": VOXEL_SIZE_UM,
                "base_shape_zyx": BASE_SHAPE_L2,
                "spiral_outward_sense": SENSE,
            },
            "umbilicus": {"path": umb_path, "coordinate_scale": 1},
            "lasagna": {"manifest": las_manifest},
        }
        if spec["store_rel"] is not None:
            st = DATA_ROOT / spec["store_rel"]
            if not (st / "manifest.json").is_file():
                raise FileNotFoundError(f"Missing crossing store manifest: {st / 'manifest.json'}")
            doc["winding_inference"] = str(st)
        out = manifest_path(cond)
        out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out}")

    # Verify store acceptance with official object_store_inputs.py
    print("Verifying store with official object_store_inputs.py...")
    res = subprocess.run(
        [sys.executable, str(VILLA_DIR / "object_store_inputs.py"), str(vcobj), "--z-begin", str(Z_BEGIN), "--z-end", str(Z_END)],
        cwd=str(VILLA_DIR),
        check=True,
        text=True,
        capture_output=True,
    )
    print(res.stdout)


def build_config_overrides(cond: str, steps: int, seed: int, lr: float | None = None) -> Dict[str, Any]:
    spec = CONDITIONS[cond]
    overrides: Dict[str, Any] = {
        "z_begin": Z_BEGIN,
        "z_end": Z_END,
        "fit_volume_uuid": VOLUME_UUID,
        "fit_volume_level": 0,
        "optimizer_random_seed": int(seed),
        "optimizer_num_training_steps": int(steps),
        "object_store_refresh_links": False,
        "output_save_png_visualizations": False,
        "input_use_verified_patches": False,
        "input_use_fibers": False,
        "input_use_tracks": False,
        "input_use_fiber_directions": False,
        "input_use_pcl_absolute": False,
        "input_use_pcl_relative": False,
        "input_use_pcl_same_winding": False,
        "input_use_pcl_drawn_control_points": False,
        "input_use_patch_overlaps": False,
        "input_use_normals": True,
        "input_use_gradient_magnitude": bool(spec["input_use_gradient_magnitude"]),
        "input_use_winding_inference": bool(spec["input_use_winding_inference"]),
        "input_use_outer_shell": True,
        "dense_spacing_mode": spec["dense_spacing_mode"],
    }
    if lr is not None:
        overrides["optimizer_learning_rate"] = float(lr)
    return overrides


def _backup_run_artifacts(run_dir: Path, backup_root: Path, tag: str) -> None:
    dst = backup_root / tag / run_dir.name
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("run_meta.json", "metrics.jsonl", "fit_spiral.log", "checkpoint_fitted.ckpt"):
        src = run_dir / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)
    print(f"  Backed up {run_dir.name} -> {dst}", flush=True)


def cmd_run(args: argparse.Namespace) -> None:
    tag_root = RUNS_ROOT / args.tag
    tag_root.mkdir(parents=True, exist_ok=True)
    vcobj = store_vcobj_path()
    backup_root = Path(args.backup_dir).resolve() if args.backup_dir else None

    for seed in args.seeds:
        for cond in args.conditions:
            run_dir = tag_root / f"{cond}_s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            meta_file = run_dir / "run_meta.json"
            ckpt_file = run_dir / "checkpoint_fitted.ckpt"

            # Optional restore from backup dir if local run dir is empty
            if args.resume and backup_root is not None and not (ckpt_file.is_file() and meta_file.is_file()):
                bdir = backup_root / args.tag / run_dir.name
                if (bdir / "checkpoint_fitted.ckpt").is_file() and (bdir / "run_meta.json").is_file():
                    for fname in ("run_meta.json", "metrics.jsonl", "fit_spiral.log", "checkpoint_fitted.ckpt"):
                        if (bdir / fname).is_file():
                            shutil.copy2(bdir / fname, run_dir / fname)

            if args.resume and ckpt_file.is_file() and meta_file.is_file():
                try:
                    prev = json.loads(meta_file.read_text(encoding="utf-8"))
                    if int(prev.get("returncode", -1)) == 0 and int(prev.get("steps", -1)) == int(args.steps):
                        print(f"\n=== Skipping completed {cond} seed={seed} steps={args.steps} (--resume) ===", flush=True)
                        continue
                except Exception:
                    pass

            metrics_path = run_dir / "metrics.jsonl"
            if metrics_path.exists():
                metrics_path.unlink()
            log_path = run_dir / "fit_spiral.log"
            overrides = build_config_overrides(cond, args.steps, seed, lr=args.lr)

            env = os.environ.copy()
            env["WANDB_MODE"] = "disabled"
            env["FIT_SPIRAL_OUT_DIR"] = str(tag_root)
            env["FIT_SPIRAL_RUN_DIR"] = str(run_dir)
            env["FIT_SPIRAL_METRICS_HISTORY"] = str(metrics_path)
            env["FIT_SPIRAL_CONFIG_OVERRIDES"] = json.dumps(overrides)
            env.pop("FIT_SPIRAL_TRITON", None)  # keep native Linux Triton active!

            cmd = [
                sys.executable,
                str(VILLA_DIR / "fit_spiral.py"),
                "--inputs", str(manifest_path(cond)),
                "--object-store", str(vcobj),
                "--cache", str(CACHE_DIR),
            ]
            print(f"\n=== Running {cond} seed={seed} steps={args.steps} lr={args.lr or 'default(3e-5)'} ===", flush=True)
            t0 = time.monotonic()
            with log_path.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(VILLA_DIR),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    lf.write(line)
                    if any(k in line for k in ("ERROR", "Traceback", "WARNING", "iter ", "iteration", "scaled per-step", "Triton", "triton", "peak", "Peak", "saved", "Saved", "finished", "Finished", "winding_inference")):
                        print("  " + line.rstrip(), flush=True)
                rc = proc.wait()
            wall = time.monotonic() - t0
            meta = {
                "condition": cond,
                "seed": seed,
                "steps": args.steps,
                "lr_override": args.lr,
                "returncode": rc,
                "wall_seconds": wall,
                "cmd": cmd,
                "overrides": overrides,
            }
            meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print(f"=== Done {cond} s={seed}: rc={rc} wall={wall:.2f}s ({wall / max(1, args.steps) * 1000:.2f} s/1k steps) ===", flush=True)
            if rc != 0:
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
                print("\n".join(tail))
                raise SystemExit(rc)
            if backup_root is not None:
                _backup_run_artifacts(run_dir, backup_root, args.tag)


def _build_umb_curve_xy(umb_path: Path):
    doc = json.loads(umb_path.read_text(encoding="utf-8"))
    cps = sorted(doc["control_points"], key=lambda p: float(p["z"]))
    zs = np.array([float(p["z"]) for p in cps], dtype=np.float64)
    ys = np.array([float(p["y"]) for p in cps], dtype=np.float64)
    xs = np.array([float(p["x"]) for p in cps], dtype=np.float64)
    return zs, ys, xs


def _load_gt_pairs(
    umb_zs, umb_ys, umb_xs
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], float]:
    rw = json.loads((DATA_ROOT / "relative_windings.json").read_text(encoding="utf-8"))
    cols = rw.get("collections", rw)
    all_pairs, r1550_pairs, r_gt_1550_pairs, dr_s = [], [], [], []
    for cid, c in cols.items():
        pts = []
        for _pid, p in c.get("points", {}).items():
            if "p" not in p or p.get("wind_a") is None:
                continue
            x, y, z = float(p["p"][0]), float(p["p"][1]), float(p["p"][2])
            if not (Z_BEGIN <= z < Z_END):
                continue
            cx = float(np.interp(z, umb_zs, umb_xs))
            cy = float(np.interp(z, umb_zs, umb_ys))
            r = math.hypot(x - cx, y - cy)
            pts.append((float(p["wind_a"]), [z, y, x], r))
        pts.sort(key=lambda t: t[0])
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dw = pts[j][0] - pts[i][0]
                if dw <= 0:
                    continue
                rec = {
                    "cid": str(cid),
                    "a": pts[i][1],
                    "b": pts[j][1],
                    "dw_gt": dw,
                    "r_a": pts[i][2],
                    "r_b": pts[j][2],
                }
                all_pairs.append(rec)
                if 150.0 <= pts[i][2] <= 1550.0 and 150.0 <= pts[j][2] <= 1550.0:
                    r1550_pairs.append(rec)
                    if dw >= 3:
                        dr_s.append((pts[j][2] - pts[i][2]) / dw)
                if max(pts[i][2], pts[j][2]) > 1550.0:
                    r_gt_1550_pairs.append(rec)
    return r1550_pairs, r_gt_1550_pairs, all_pairs, float(np.median(dr_s))


def _metrics_from_arrays(pred: np.ndarray, dw_gt: np.ndarray) -> Dict[str, Any]:
    ok = np.isfinite(pred)
    if not np.any(ok):
        return {
            "n": 0,
            "mae": None,
            "median_abs_err": None,
            "p95": None,
            "exact_0p5": None,
            "within_1p0": None,
            "median_bias": None,
            "median_scale_ratio": None,
            "n_err_gt_4": 0,
        }
    p_ok = pred[ok]
    g_ok = dw_gt[ok]
    signed = p_ok - g_ok
    err = np.abs(signed)
    rat = p_ok / np.maximum(g_ok, 1e-6)
    return {
        "n": int(ok.sum()),
        "mae": float(err.mean()),
        "median_abs_err": float(np.median(err)),
        "p95": float(np.percentile(err, 95)),
        "exact_0p5": float((err < 0.5).mean()),
        "within_1p0": float((err <= 1.0).mean()),
        "median_bias": float(np.median(signed)),
        "median_scale_ratio": float(np.median(rat)),
        "n_err_gt_4": int((err > 4.0).sum()),
    }


def _eval_ckpt(
    ckpt_path: Path, r1550_pairs, r_gt_1550_pairs, all_pairs, umb_zs, umb_ys, umb_xs
) -> Dict[str, Any]:
    import torch
    sys.path.insert(0, str(VILLA_DIR))
    import checkpoint_io
    import sample_spiral
    from transforms import SpiralAndTransform

    ckpt = checkpoint_io.load_checkpoint_cpu(str(ckpt_path))
    cfg = ckpt["resolved_config"]
    z_lo_m = int(ckpt["z_begin"])
    z_hi_m = int(ckpt["z_end"])
    z_margin = int(cfg["model_flow_bounds_z_margin"])
    r_box = float(cfg["model_flow_bounds_radius"])

    sd = ckpt["spiral_and_transform"]
    if "umbilicus_zyx" in sd:
        umb_t = sd["umbilicus_zyx"].to(device="cuda", dtype=torch.float32)
    else:
        zs_grid = np.arange(z_lo_m - z_margin, z_hi_m + z_margin + 1, dtype=np.float64)
        ys_grid = np.interp(zs_grid, umb_zs, umb_ys)
        xs_grid = np.interp(zs_grid, umb_zs, umb_xs)
        umb_t = torch.from_numpy(np.stack([zs_grid, ys_grid, xs_grid], axis=-1).astype(np.float32)).cuda()

    if "flow_min_corner_zyx" in sd and "flow_max_corner_zyx" in sd:
        fmin = sd["flow_min_corner_zyx"].to(device="cuda", dtype=torch.float32)
        fmax = sd["flow_max_corner_zyx"].to(device="cuda", dtype=torch.float32)
    else:
        fmin = torch.tensor([float(z_lo_m - z_margin), -r_box, -r_box], dtype=torch.float32, device="cuda")
        fmax = torch.tensor([float(z_hi_m + z_margin), r_box, r_box], dtype=torch.float32, device="cuda")

    model = SpiralAndTransform(
        flow_integration_steps=int(cfg["model_num_flow_integration_steps"]),
        flow_integration_solver=str(cfg["model_flow_integration_solver"]),
        flow_min_corner_zyx=fmin,
        flow_max_corner_zyx=fmax,
        umbilicus_zyx=umb_t,
        config=cfg,
        spiral_outward_sense=str(ckpt["spiral_outward_sense"]),
    ).cuda()
    model.load_state_dict(sd, strict=True)
    model.eval()

    def predict_pairs(pairs) -> Tuple[np.ndarray, np.ndarray]:
        pa = torch.tensor([p["a"] for p in pairs], dtype=torch.float32, device="cuda")
        pb = torch.tensor([p["b"] for p in pairs], dtype=torch.float32, device="cuda")
        dw_gt = np.array([p["dw_gt"] for p in pairs], dtype=np.float64)
        pts = torch.stack([pa, pb], dim=1)
        with torch.no_grad():
            dr = model.get_dr_per_winding()
            s2sp = model.get_slice_to_spiral_transform()
            sp = s2sp(pts.reshape(-1, 3)).reshape(-1, 2, 3)
            th, _r, sh = sample_spiral.get_theta_and_radii(sp[..., 1:], dr)
            unw, _ = sample_spiral.unwrap_shifted_radii(th, sh, dr, dim=-1)
            dw_pred = ((unw[:, 1] - unw[:, 0]) / dr).cpu().numpy()
        return dw_pred, dw_gt

    pred_r1550, gt_r1550 = predict_pairs(r1550_pairs)
    pred_rgt, gt_rgt = predict_pairs(r_gt_1550_pairs)
    pred_all, gt_all = predict_pairs(all_pairs)

    hop_masks = {
        "hop_1": gt_all == 1.0,
        "hop_2_5": (gt_all >= 2.0) & (gt_all <= 5.0),
        "hop_6_15": (gt_all >= 6.0) & (gt_all <= 15.0),
        "hop_16_plus": gt_all >= 16.0,
    }
    eval_by_hop = {
        name: _metrics_from_arrays(pred_all[m], gt_all[m])
        for name, m in hop_masks.items()
    }
    r_min_pair = np.array([min(p["r_a"], p["r_b"]) for p in all_pairs], dtype=np.float64)
    radius_masks = {
        "r_0_600": (r_min_pair >= 0.0) & (r_min_pair < 600.0),
        "r_600_1000": (r_min_pair >= 600.0) & (r_min_pair < 1000.0),
        "r_1000_1550": (r_min_pair >= 1000.0) & (r_min_pair < 1550.0),
        "r_1550_plus": r_min_pair >= 1550.0,
    }
    eval_by_radius = {
        name: _metrics_from_arrays(pred_all[m], gt_all[m])
        for name, m in radius_masks.items()
    }

    with torch.no_grad():
        dr_val = float(model.get_dr_per_winding().item())

    return {
        "completed_iterations": int(ckpt["completed_iterations"]),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "model_state_sha256": ckpt.get("model_state_sha256"),
        "winding_inference_fingerprint": ckpt.get("winding_inference_fingerprint"),
        "object_store_digest": (ckpt.get("input_manifest") or {}).get("object_store_digest"),
        "dr_final": dr_val,
        "optimizer_learning_rate": float(cfg["optimizer_learning_rate"]),
        "eval_r1550": _metrics_from_arrays(pred_r1550, gt_r1550),
        "eval_r_gt_1550": _metrics_from_arrays(pred_rgt, gt_rgt),
        "eval_all_radii": _metrics_from_arrays(pred_all, gt_all),
        "eval_by_hop": eval_by_hop,
        "eval_by_radius": eval_by_radius,
        "resolved_sample_counts": {k: v for k, v in cfg.items() if k.startswith("sample_count_")},
    }


def _check_pcls_cpp_object_store(pcls_arg: str | None = None) -> Dict[str, Any]:
    """Verify curlwind's exported pcls.json ingests cleanly into compiled C++ vc_object_store."""
    pcls_path = Path(pcls_arg) if pcls_arg else Path("/mnt/f/ai/test/curlwind/outputs/pherc0139_1024sl_streaming/pcls.json")
    if not pcls_path.is_file():
        return {"checked": False, "reason": "skipped"}
    import tempfile
    from vc_object_store import ObjectStore
    with tempfile.TemporaryDirectory() as td:
        dbp = Path(td) / "pcl_audit.vcobj"
        with ObjectStore.create(str(dbp), author="curlwind-audit") as db:
            rep = db.ingest_geometry_source(
                "point_collection",
                str(pcls_path),
                coordinate_context={"volume_uuid": "pherc0139-audit", "scale_factor": 1},
            )
    probs = rep.get("problems") or []
    return {
        "checked": True,
        "path": str(pcls_path),
        "ingested": int(rep.get("ingested", 0)),
        "num_problems": len(probs),
        "problems": probs[:5],
    }


def _agg_metric_block(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": blocks[0]["n"]}
    for key in ("mae", "median_abs_err", "p95", "exact_0p5", "within_1p0", "median_bias", "median_scale_ratio", "n_err_gt_4"):
        vals = [float(b[key]) for b in blocks if b.get(key) is not None]
        if vals:
            out[f"{key}_mean"] = float(np.mean(vals))
            out[f"{key}_std"] = float(np.std(vals))
    return out


def _read_metrics_history(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def cmd_eval(args: argparse.Namespace) -> None:
    import torch
    import triton

    tag_root = RUNS_ROOT / args.tag
    umb_zs, umb_ys, umb_xs = _build_umb_curve_xy(DATA_ROOT / "umbilicus.json")
    r1550_pairs, r_gt_1550_pairs, all_pairs, dr_gt_median = _load_gt_pairs(umb_zs, umb_ys, umb_xs)

    villa_sha = subprocess.check_output(
        ["git", "-C", str(VILLA_DIR.parent), "rev-parse", "HEAD"], text=True
    ).strip()

    pcls_check = _check_pcls_cpp_object_store(args.pcls_path)
    print(f"C++ vc_object_store pcls.json check: {pcls_check}", flush=True)

    results: Dict[str, Any] = {
        "schema": "curlwind_fit_spiral_cli_v2",
        "villa_commit": villa_sha,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "triton_enabled": os.environ.get("FIT_SPIRAL_TRITON", "1") != "0",
        "roi": {"z_begin": Z_BEGIN, "z_end": Z_END, "r_max_flow_bounds": 3200},
        "dr_true_gt_median": dr_gt_median,
        "n_gt_r_le_1550": len(r1550_pairs),
        "n_gt_r_gt_1550": len(r_gt_1550_pairs),
        "n_gt_all_radii": len(all_pairs),
        "vc_object_store_pcls_check": pcls_check,
        "tag": args.tag,
        "conditions": {},
    }

    for run_dir in sorted(tag_root.iterdir()):
        if not run_dir.is_dir():
            continue
        meta_file = run_dir / "run_meta.json"
        ckpt_file = run_dir / "checkpoint_fitted.ckpt"
        if not meta_file.is_file() or not ckpt_file.is_file():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        cond = meta["condition"]
        print(f"Evaluating {run_dir.name} ...", flush=True)
        ev = _eval_ckpt(ckpt_file, r1550_pairs, r_gt_1550_pairs, all_pairs, umb_zs, umb_ys, umb_xs)
        hist = _read_metrics_history(run_dir / "metrics.jsonl")
        log_txt = (run_dir / "fit_spiral.log").read_text(encoding="utf-8", errors="replace") if (run_dir / "fit_spiral.log").is_file() else ""
        store_manifest_info = None
        if CONDITIONS[cond]["store_rel"] is not None:
            sm = json.loads((DATA_ROOT / CONDITIONS[cond]["store_rel"] / "manifest.json").read_text(encoding="utf-8"))
            store_manifest_info = {"num_rays": sm.get("num_rays"), "num_crossings": sm.get("num_crossings"), "fingerprint": sm.get("fingerprint")}

        last_m = hist[-1]["metrics"] if hist else {}
        rec = {
            "run_dir": str(run_dir),
            "seed": meta["seed"],
            "steps": meta["steps"],
            "wall_seconds": meta["wall_seconds"],
            "sec_per_1k_steps": meta["wall_seconds"] / max(1, meta["steps"]) * 1000.0,
            "store_info": store_manifest_info,
            "last_metrics": last_m,
            "metrics_history": hist,
            "log_mentions_triton_disabled": ("FIT_SPIRAL_TRITON" in log_txt and "disabled" in log_txt.lower()),
            **ev,
        }
        results["conditions"].setdefault(cond, {"runs": []})["runs"].append(rec)
        print(
            f"  [{cond} s={meta['seed']}] steps={ev['completed_iterations']} dr={ev['dr_final']:.3f} "
            f"r<=1550 MAE={ev['eval_r1550']['mae']:.3f} ex={ev['eval_r1550']['exact_0p5']*100:.1f}% | "
            f"r>1550 MAE={ev['eval_r_gt_1550']['mae']:.3f} | "
            f"ALL MAE={ev['eval_all_radii']['mae']:.3f} ex={ev['eval_all_radii']['exact_0p5']*100:.1f}% "
            f"rat={ev['eval_all_radii']['median_scale_ratio']:.3f} wall={meta['wall_seconds']:.1f}s",
            flush=True,
        )

    for cond, entry in results["conditions"].items():
        runs = entry["runs"]
        if len(runs) > 1:
            shell_vals = [float(r["last_metrics"]["shell_outer_error_mean"]) for r in runs if "shell_outer_error_mean" in r["last_metrics"]]
            sym_vals = [float(r["last_metrics"]["sym_dirichlet_loss"]) for r in runs if "sym_dirichlet_loss" in r["last_metrics"]]
            norm_vals = [float(r["last_metrics"]["dense_normals_loss"]) for r in runs if "dense_normals_loss" in r["last_metrics"]]
            hop_names = list(runs[0]["eval_by_hop"].keys())
            rad_names = list(runs[0]["eval_by_radius"].keys())
            entry["summary"] = {
                "n_seeds": len(runs),
                "dr_final_mean": float(np.mean([r["dr_final"] for r in runs])),
                "dr_final_std": float(np.std([r["dr_final"] for r in runs])),
                "shell_outer_error_mean_mean": float(np.mean(shell_vals)) if shell_vals else None,
                "shell_outer_error_mean_std": float(np.std(shell_vals)) if shell_vals else None,
                "sym_dirichlet_loss_mean": float(np.mean(sym_vals)) if sym_vals else None,
                "sym_dirichlet_loss_std": float(np.std(sym_vals)) if sym_vals else None,
                "dense_normals_loss_mean": float(np.mean(norm_vals)) if norm_vals else None,
                "dense_normals_loss_std": float(np.std(norm_vals)) if norm_vals else None,
                "wall_seconds_mean": float(np.mean([r["wall_seconds"] for r in runs])),
                "wall_seconds_std": float(np.std([r["wall_seconds"] for r in runs])),
                "eval_r1550": _agg_metric_block([r["eval_r1550"] for r in runs]),
                "eval_r_gt_1550": _agg_metric_block([r["eval_r_gt_1550"] for r in runs]),
                "eval_all_radii": _agg_metric_block([r["eval_all_radii"] for r in runs]),
                "eval_by_hop": {
                    hn: _agg_metric_block([r["eval_by_hop"][hn] for r in runs])
                    for hn in hop_names
                },
                "eval_by_radius": {
                    rn: _agg_metric_block([r["eval_by_radius"][rn] for r in runs])
                    for rn in rad_names
                },
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved evaluation report to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=None)
    p_run = sub.add_parser("run")
    p_run.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    p_run.add_argument("--steps", type=int, required=True)
    p_run.add_argument("--seeds", nargs="+", type=int, default=[0])
    p_run.add_argument("--lr", type=float, default=None)
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--resume", action="store_true", help="Skip (cond, seed) runs already completed with rc=0 and matching steps.")
    p_run.add_argument("--backup-dir", type=str, default=None, help="Optional backup dir (e.g. Google Drive) to mirror completed run artifacts.")
    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--tag", required=True)
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--pcls-path", type=str, default=None)
    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "eval":
        cmd_eval(args)


if __name__ == "__main__":
    main()
