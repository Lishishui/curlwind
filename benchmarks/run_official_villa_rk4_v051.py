"""P1 converged 3-seed official ScrollPrize/villa (54e1f07) RK4 benchmark on PHercParis4.

Addresses EVERY methodological issue from the v0.5.0 review:
  1. Uses unmodified villa LazyMomentAdamW + EXACT fit_spiral.py L2469-2503
     5 param_groups (NO dr*10 hack!) + ExponentialLR (final factor 0.3).
  2. Untruncated ROI: r_max = 3200.0 (exact villa default
     model_flow_bounds_radius = 3200), so ALL official 7-GPU neural rays are used.
  3. Evaluates on BOTH:
       - gt_r_le_1550 (2,281 held-out pairs inside curlwind's extraction annulus)
       - gt_all_radii (2,429 held-out pairs across ALL radii r=198..2026)
  4. Compares 4 matched conditions x 3 random seeds (0, 1, 2):
       (a) grad_mag_dense (PR #3100 mode, calibrated decoding verified in villa)
       (b) official_7gpu_neural (untruncated)
       (c) curlwind_v051 (zero-training CPU ct+lasagna store)
       (d) merged_neural_plus_curlwind (50/50 balanced native v1 store)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["FIT_SPIRAL_TRITON"] = "0"

REPO_ROOT = Path(__file__).resolve().parents[1]
VILLA_DIR = REPO_ROOT / "_scratch" / "villa_official"
sys.path.insert(0, str(VILLA_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

import sample_spiral
from lazy_moment_adamw import LazyMomentAdamW
from losses import get_symmetric_dirichlet_loss, iter_lasagna_losses
from transforms import SpiralAndTransform
from winding_supervision import WindingInferenceStore, get_winding_inference_losses

from curlwind.export_villa import _manifest_fingerprint, _sha256
from curlwind.io_s3 import DEFAULT_S3_BASE, S3ZarrVolume, Umbilicus, fetch_url_bytes, load_umbilicus

SPIRAL_PREFIX = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150"
LAS_KEY = "PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c.lasagna.json"
OUT_ROOT = REPO_ROOT / "outputs" / "official_rk4_v051"
RESULT_PATH = REPO_ROOT / "benchmarks" / "results_official_rk4.json"

Z0, Z1 = 15308.0, 15564.0
R_MIN, R_MAX = 0.0, 3200.0  # exact villa model_flow_bounds_radius = 3200
DR_INIT = 16.0
SENSE = "CW"  # Official ScrollPrize/villa spiral-input-PHercParis4-README.md


class ConstantROIShellMap:
    """Minimal ShellPolarMap-compatible wrapper keeping all rays in [z0, z1) and r <= r_max."""

    def __init__(self, umb: Umbilicus, r_min: float, r_max: float, z0: float, z1: float):
        self.umb = umb
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.z0 = float(z0)
        self.z1 = float(z1)

    def lookup(self, points_zyx: torch.Tensor):
        shape = points_zyx.shape[:-1]
        flat = points_zyx.detach().reshape(-1, 3).cpu().numpy()
        cx, cy = self.umb.center_xy(flat[:, 0])
        rad = np.hypot(flat[:, 2] - cx, flat[:, 1] - cy).astype(np.float32)
        valid = (
            np.isfinite(flat).all(axis=-1)
            & (flat[:, 0] >= self.z0)
            & (flat[:, 0] < self.z1)
            & (rad >= self.r_min)
            & (rad <= self.r_max)
        )
        dev = points_zyx.device
        return (
            torch.full(shape, self.r_max, dtype=torch.float32, device=dev),
            torch.from_numpy(rad).to(dev).reshape(shape),
            torch.ones(shape, dtype=torch.float32, device=dev),
            torch.from_numpy(valid).to(dev).reshape(shape),
        )


def _load_store_raw(store_dir: Path) -> Dict[str, np.ndarray]:
    man = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    o_l, s_l, t_l, lv_l, sw_l = [], [], [], [], []
    off_l = [np.array([0], dtype=np.int64)]
    cb = 0
    for sh in man["shards"]:
        sd = store_dir / sh["name"]
        arrs = sh["arrays"]
        o_l.append(np.load(sd / arrs["ray_origin_zyx"]["file"]))
        s_l.append(np.load(sd / arrs["ray_step_zyx"]["file"]))
        t_l.append(np.load(sd / arrs["crossing_t"]["file"]))
        lv_l.append(np.load(sd / arrs["crossing_level"]["file"]))
        sw_l.append(np.load(sd / arrs["seed_winding"]["file"]))
        lo = np.load(sd / arrs["crossing_offsets"]["file"])
        off_l.append(lo[1:].astype(np.int64) + cb)
        cb += int(lo[-1])
    return {
        "origin": np.concatenate(o_l).astype(np.float32),
        "step": np.concatenate(s_l).astype(np.float32),
        "crossing_t": np.concatenate(t_l).astype(np.float32),
        "crossing_level": np.concatenate(lv_l).astype(np.int16),
        "seed_winding": np.concatenate(sw_l).astype(np.int16),
        "offset": np.concatenate(off_l).astype(np.int64),
    }


def _subsample_raw(raw: Dict[str, np.ndarray], target_n: int, seed: int = 0) -> Dict[str, np.ndarray]:
    n = len(raw["origin"])
    if n <= target_n:
        return raw
    keep = np.sort(np.random.default_rng(seed).choice(n, size=target_n, replace=False))
    lo = raw["offset"]
    lens = lo[keep + 1] - lo[keep]
    tot = int(lens.sum())
    ct = np.empty(tot, dtype=np.float32)
    cl = np.empty(tot, dtype=np.int16)
    pos = 0
    for ri, L in zip(keep, lens):
        a, b = int(lo[ri]), int(lo[ri + 1])
        ct[pos : pos + L] = raw["crossing_t"][a:b]
        cl[pos : pos + L] = raw["crossing_level"][a:b]
        pos += int(L)
    offs = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(lens, dtype=np.int64)])
    return {
        "origin": raw["origin"][keep],
        "step": raw["step"][keep],
        "crossing_t": ct,
        "crossing_level": cl,
        "seed_winding": raw["seed_winding"][keep],
        "offset": offs,
    }


def build_balanced_merged_store(off_dir: Path, cw_dir: Path, dst_dir: Path, *, seed: int = 0) -> Dict[str, Any]:
    """Create a 50/50 balanced native winding_inference_crossings v1 store."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    r_off = _load_store_raw(off_dir)
    r_cw_full = _load_store_raw(cw_dir)
    n_off = len(r_off["origin"])
    r_cw = _subsample_raw(r_cw_full, target_n=n_off, seed=seed)

    shards = []
    tot_r, tot_c = 0, 0
    for sname, raw in [("shard_0000_official_7gpu", r_off), ("shard_0001_curlwind_lasagna", r_cw)]:
        sd = dst_dir / sname
        sd.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for key, arr in [
            ("ray_origin_zyx", raw["origin"]),
            ("ray_step_zyx", raw["step"]),
            ("crossing_offsets", raw["offset"]),
            ("crossing_t", raw["crossing_t"]),
            ("crossing_level", raw["crossing_level"]),
            ("seed_winding", raw["seed_winding"]),
        ]:
            p = sd / f"{key}.npy"
            np.save(p, arr, allow_pickle=False)
            arrays[key] = {
                "file": f"{key}.npy",
                "shape": [int(d) for d in arr.shape],
                "dtype": np.dtype(arr.dtype).str,
                "sha256": _sha256(p),
            }
        nr = len(raw["origin"])
        nc = len(raw["crossing_t"])
        sm = {
            "name": sname,
            "num_source_rays": int(nr),
            "num_available_rays": int(nr),
            "num_retained_rays": int(nr),
            "num_crossings": int(nc),
            "arrays": arrays,
        }
        (sd / "manifest.json").write_text(json.dumps(sm, indent=2, sort_keys=True), encoding="utf-8")
        shards.append(sm)
        tot_r += nr
        tot_c += nc

    man = {
        "artifact_type": "winding_inference_crossings",
        "format_version": 1,
        "coordinate_order": "zyx",
        "coordinate_space": "reference zarr scale-0 voxels",
        "source_cache": f"balanced_50_50_merge(official={n_off}, curlwind={len(r_cw['origin'])}, seed={seed})",
        "num_rays": int(tot_r),
        "num_crossings": int(tot_c),
        "shards": shards,
    }
    man["fingerprint"] = _manifest_fingerprint(man)
    (dst_dir / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8")
    return {"num_rays": int(tot_r), "num_crossings": int(tot_c), "official_rays": n_off, "curlwind_rays": len(r_cw["origin"])}


def load_raw_lasagna_dense_full(umb: Umbilicus) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cache_dir = REPO_ROOT / "data_cache"
    url = f"{DEFAULT_S3_BASE}/{LAS_KEY}"
    parent_url = url.rsplit("/", 1)[0]
    doc = json.loads(fetch_url_bytes(url, cache_dir=cache_dir).decode("utf-8"))
    groups = doc["groups"]
    v_nx = S3ZarrVolume(f"{parent_url}/{groups['nx']['zarr'].strip('/')}", cache_dir=cache_dir)
    v_ny = S3ZarrVolume(f"{parent_url}/{groups['ny']['zarr'].strip('/')}", cache_dir=cache_dir)
    v_gm = S3ZarrVolume(f"{parent_url}/{groups['grad_mag']['zarr'].strip('/')}", cache_dir=cache_dir)

    target_shape = (18946, 8174, 8174)
    sz = target_shape[0] / v_gm.shape[0]
    sy = target_shape[1] / v_gm.shape[1]
    sx = target_shape[2] / v_gm.shape[2]
    las_scale = float(0.5 * (sy + sx))

    cx0, cy0 = umb.center_xy(0.5 * (Z0 + Z1))
    lz0 = max(0, int(math.floor((Z0 - 16) / sz)) - 2)
    lz1 = min(v_gm.shape[0], int(math.ceil((Z1 + 16) / sz)) + 2)
    ly0 = max(0, int(math.floor((cy0 - R_MAX - 64) / sy)) - 2)
    ly1 = min(v_gm.shape[1], int(math.ceil((cy0 + R_MAX + 64) / sy)) + 2)
    lx0 = max(0, int(math.floor((cx0 - R_MAX - 64) / sx)) - 2)
    lx1 = min(v_gm.shape[2], int(math.ceil((cx0 + R_MAX + 64) / sx)) + 2)

    nx_u8 = v_nx.read_box(lz0, lz1, ly0, ly1, lx0, lx1)
    ny_u8 = v_ny.read_box(lz0, lz1, ly0, ly1, lx0, lx1)
    gm_u8 = v_gm.read_box(lz0, lz1, ly0, ly1, lx0, lx1)
    vol_np = np.stack([nx_u8, ny_u8, gm_u8], axis=0)
    nz_gm = gm_u8[gm_u8 > 0]
    dense = {
        "backend": "dense",
        "volume": torch.from_numpy(vol_np).cuda(),
        "shape": (int(lz1 - lz0), int(ly1 - ly0), int(lx1 - lx0)),
        "z_origin": int(lz0),
        "y_origin": int(ly0),
        "x_origin": int(lx0),
        "lasagna_scale": las_scale,
    }
    meta = {
        "lasagna_scale": las_scale,
        "grad_mag_factor": 0.25,
        "grad_mag_encode_scale": 1000.0,
        "dense_shape": list(vol_np.shape),
        "gm_median_u8": float(np.median(nz_gm)) if nz_gm.size else 0.0,
    }
    return dense, meta


def load_gt_subsets(umb: Umbilicus) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    rw = json.loads((REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/relative_windings.json".split("/"))).read_text())
    cols = rw.get("collections", rw)
    all_pairs, r1550_pairs, dr_s = [], [], []
    for cid, c in cols.items():
        pts = []
        for pid, p in c.get("points", {}).items():
            if "p" not in p or p.get("wind_a") is None:
                continue
            x, y, z = float(p["p"][0]), float(p["p"][1]), float(p["p"][2])
            if not (Z0 <= z < Z1):
                continue
            cx, cy = umb.center_xy(z)
            r = math.hypot(x - cx, y - cy)
            pts.append((float(p["wind_a"]), [z, y, x], r))
        pts.sort(key=lambda t: t[0])
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dw = pts[j][0] - pts[i][0]
                if dw <= 0:
                    continue
                rec = {"cid": str(cid), "a": pts[i][1], "b": pts[j][1], "dw_gt": dw}
                all_pairs.append(rec)
                if 150.0 <= pts[i][2] <= 1550.0 and 150.0 <= pts[j][2] <= 1550.0:
                    r1550_pairs.append(rec)
                    if dw >= 3:
                        dr_s.append((pts[j][2] - pts[i][2]) / dw)
    return r1550_pairs, all_pairs, float(np.median(dr_s))


def make_model_and_optimizer(umb: Umbilicus, las_meta: Dict[str, Any], base_lr: float, steps: int):
    z_margin = 160
    z_lo, z_hi = int(Z0) - z_margin, int(Z1) + z_margin
    zs = np.arange(z_lo, z_hi + 1, dtype=np.float64)
    cx, cy = umb.center_xy(zs)
    umb_t = torch.from_numpy(np.stack([zs, cy, cx], axis=-1).astype(np.float32)).cuda()
    r_box = R_MAX
    vox_res = 96  # keeps [6, 66, 66] Cartesian grid compact on 8 GB RTX 4060 at r_max=3200
    n_wind = int(math.ceil(R_MAX / DR_INIT) * 1.2)
    cfg = {
        "model_flow_voxel_resolution": vox_res,
        "model_flow_field_type": "cartesian",
        "model_num_flow_stages": 1,
        "model_flow_field_direct_lr": True,
        "model_linear_z_resolution": 64,
        "model_gap_expander_logit_resolution": 32,
        "model_gap_expander_num_windings": n_wind,
        "model_gap_expander_capacity_windings": n_wind,
        "model_initial_dr_per_winding": DR_INIT,
        "model_gap_expander_lr_scale": 0.3,
        "model_gap_expander_min_gap": 1.0,
        "model_gap_expander_softplus_bias": 4.0,
        "model_sym_dirichlet_finite_difference_epsilon": 4.0,
        "model_flow_field_low_res_lr_scale": 1.0,
        "model_flow_field_high_res_lr_scale_initial": 0.2,
        "optimizer_learning_rate": float(base_lr),
        "optimizer_weight_decay_gap_expander": 0.01,
        "optimizer_weight_decay_flow_field": 0.0,
        "dense_grad_mag_encode_scale": float(las_meta["grad_mag_encode_scale"]),
        "dense_grad_mag_factor": float(las_meta["grad_mag_factor"]),
        "dense_spacing_integration_steps": 8,
        "dense_normals_finite_difference_epsilon": 8.0,
        "winding_model_relative_pair_delta": [3, 15],
        "winding_model_huber_delta": 0.5,
        "sample_count_winding_model_relative_pairs": 4096,
        "sample_count_winding_model_density_pairs": 4096,
        "loss_weight_dense_spacing": 12.0,
        "loss_weight_dense_spacing_density": 12.0,
        "loss_weight_dense_normals": 50.0,
        "loss_weight_sym_dirichlet": 10.0,
    }
    model = SpiralAndTransform(
        flow_integration_steps=3,
        flow_integration_solver="rk4",
        flow_min_corner_zyx=torch.tensor([float(z_lo), -r_box, -r_box], dtype=torch.float32, device="cuda"),
        flow_max_corner_zyx=torch.tensor([float(z_hi), r_box, r_box], dtype=torch.float32, device="cuda"),
        umbilicus_zyx=umb_t,
        config=cfg,
        spiral_outward_sense=SENSE,
    ).cuda()

    # Exact fit_spiral.py L2469-2503 5 param_groups + LazyMomentAdamW + ExponentialLR (NO dr*10 hack!)
    low_res_flow_params = [model.flow_field.flows[0]]
    high_res_flow_params = [model.flow_field.flows[1]]
    flow_field_params = low_res_flow_params + high_res_flow_params
    gap_expander_params = list(model.gap_expander_params.parameters())
    linear_params = [model.linear_logits]
    grouped_ids = {id(p) for p in flow_field_params + gap_expander_params + linear_params}
    other_params = [p for p in model.parameters() if id(p) not in grouped_ids]
    param_groups = [
        {"params": other_params, "weight_decay": 0.0},
        {"params": linear_params, "weight_decay": 0.0},
        {"params": gap_expander_params, "weight_decay": cfg["optimizer_weight_decay_gap_expander"]},
        {"params": low_res_flow_params, "weight_decay": cfg["optimizer_weight_decay_flow_field"], "lr": base_lr * 1.0},
        {"params": high_res_flow_params, "weight_decay": cfg["optimizer_weight_decay_flow_field"], "lr": base_lr * 0.2},
    ]
    opt = LazyMomentAdamW(param_groups, lr=base_lr, betas=(0.9, 0.999), eps=1e-8, fused=True)
    gamma = 0.3 ** (1.0 / max(1, steps))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    return model, cfg, opt, sched


def eval_pairs(model: SpiralAndTransform, pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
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
    ok = np.isfinite(dw_pred)
    err = np.abs(dw_pred[ok] - dw_gt[ok])
    rat = dw_pred[ok] / np.maximum(dw_gt[ok], 1e-6)
    return {
        "n": int(ok.sum()),
        "mae": float(err.mean()),
        "p95": float(np.percentile(err, 95)),
        "exact_0p5": float((err < 0.5).mean()),
        "within_1p0": float((err <= 1.0).mean()),
        "median_scale_ratio": float(np.median(rat)),
    }


def run_one(
    *,
    name: str,
    mode: str,
    seed: int,
    steps: int,
    base_lr: float,
    umb: Umbilicus,
    las_dense: Dict[str, Any],
    las_meta: Dict[str, Any],
    store: Optional[WindingInferenceStore],
    shell_map: ConstantROIShellMap,
    r1550_pairs: List[Dict[str, Any]],
    all_pairs: List[Dict[str, Any]],
    log_every: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, cfg, opt, sched = make_model_and_optimizer(umb, las_meta, base_lr=base_lr, steps=steps)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    hist = []
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        dr = model.get_dr_per_winding()
        s2sp = model.get_slice_to_spiral_transform()
        total = dr.new_zeros(())
        cur_outer = float(R_MAX) / float(dr.detach().clamp(min=2.0).item())
        for lname, lval in iter_lasagna_losses(
            s2sp, dr, las_dense, cur_outer, num_points=2048,
            compute_spacing=(mode == "grad_mag"), compute_normals=True,
            cfg=cfg, z_begin=Z0, z_end=Z1,
        ):
            w = cfg["loss_weight_dense_normals"] if lname == "dense_normals" else cfg["loss_weight_dense_spacing"]
            total = total + w * lval
        if mode == "winding_store":
            assert store is not None
            wi, _ = get_winding_inference_losses(
                s2sp, dr, store, shell_map, cfg, Z0, Z1, generator=gen, with_metrics=False
            )
            total = total + cfg["loss_weight_dense_spacing"] * wi["dense_spacing_winding_model_relative"]
            total = total + cfg["loss_weight_dense_spacing_density"] * wi["dense_spacing_winding_model_density"]
        l_sym = get_symmetric_dirichlet_loss(
            s2sp, dr, cur_outer, num_points=512, cfg=cfg, z_begin=Z0, z_end=Z1
        )
        total = total + cfg["loss_weight_sym_dirichlet"] * l_sym
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()

        if step == 1 or step % log_every == 0 or step == steps:
            e1550 = eval_pairs(model, r1550_pairs)
            eall = eval_pairs(model, all_pairs)
            rec = {
                "step": step,
                "elapsed_s": float(time.monotonic() - t0),
                "dr": float(dr.detach().item()),
                "lr": float(opt.param_groups[0]["lr"]),
                "sym_dir": float(l_sym.detach().item()),
                "total": float(total.detach().item()),
                "eval_r1550": e1550,
                "eval_all_radii": eall,
            }
            hist.append(rec)
            print(
                f"  [{name} s={seed}] {step:4d}/{steps} ({rec['elapsed_s']:5.1f}s) "
                f"dr={rec['dr']:5.2f} sym={rec['sym_dir']:5.3f} | "
                f"r<=1550 MAE={e1550['mae']:.3f} rat={e1550['median_scale_ratio']:.3f} | "
                f"ALL MAE={eall['mae']:.3f} rat={eall['median_scale_ratio']:.3f}",
                flush=True,
            )

    return {
        "seed": seed,
        "steps": steps,
        "base_lr": base_lr,
        "dr_final": float(model.get_dr_per_winding().item()),
        "wall_seconds": float(time.monotonic() - t0),
        "history": hist,
        "final_r1550": hist[-1]["eval_r1550"],
        "final_all_radii": hist[-1]["eval_all_radii"],
        "final_sym_dir": hist[-1]["sym_dir"],
    }


def _agg_seeds(runs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    return {
        "dr_final_mean": float(np.mean([r["dr_final"] for r in runs])),
        "dr_final_std": float(np.std([r["dr_final"] for r in runs])),
        "sym_dir_mean": float(np.mean([r["final_sym_dir"] for r in runs])),
        "mae_mean": float(np.mean([r[key]["mae"] for r in runs])),
        "mae_std": float(np.std([r[key]["mae"] for r in runs])),
        "p95_mean": float(np.mean([r[key]["p95"] for r in runs])),
        "exact_0p5_mean": float(np.mean([r[key]["exact_0p5"] for r in runs])),
        "exact_0p5_std": float(np.std([r[key]["exact_0p5"] for r in runs])),
        "within_1p0_mean": float(np.mean([r[key]["within_1p0"] for r in runs])),
        "scale_ratio_mean": float(np.mean([r[key]["median_scale_ratio"] for r in runs])),
        "scale_ratio_std": float(np.std([r[key]["median_scale_ratio"] for r in runs])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--base-lr", type=float, default=3e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--probe", action="store_true", help="Quick 200-step probe on 1 seed.")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    umb = load_umbilicus(REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/umbilicus.json".split("/")))
    r1550_pairs, all_pairs, dr_true = load_gt_subsets(umb)
    print(f"GT: r<=1550={len(r1550_pairs)}, all_radii={len(all_pairs)}, median_dr_gt={dr_true:.2f} vx", flush=True)

    las_dense, las_meta = load_raw_lasagna_dense_full(umb)
    print(f"Full-radii dense lasagna (r_max={R_MAX}): {las_meta}", flush=True)

    off_roi_dir = REPO_ROOT / "outputs" / "official_rk4" / "phercparis4_official_7gpu_roi"
    cw_dir = REPO_ROOT / "outputs" / "phercparis4_curlwind_lasagna"
    merged_dir = OUT_ROOT / "phercparis4_merged_50_50"
    merge_info = build_balanced_merged_store(off_roi_dir, cw_dir, merged_dir, seed=0)
    print(f"Built balanced merged store: {merge_info}", flush=True)

    shell_map = ConstantROIShellMap(umb, R_MIN, R_MAX, Z0, Z1)
    stores = {
        "official_7gpu_neural": WindingInferenceStore(off_roi_dir, "cuda", verify=True, z_range=(Z0, Z1), z_to_umbilicus_yx=umb.center_yx),
        "curlwind_v051": WindingInferenceStore(cw_dir, "cuda", verify=True, z_range=(Z0, Z1), z_to_umbilicus_yx=umb.center_yx),
        "merged_neural_plus_curlwind": WindingInferenceStore(merged_dir, "cuda", verify=True, z_range=(Z0, Z1), z_to_umbilicus_yx=umb.center_yx),
    }

    conditions = [
        ("grad_mag_dense", "grad_mag", None),
        ("official_7gpu_neural", "winding_store", stores["official_7gpu_neural"]),
        ("curlwind_v051", "winding_store", stores["curlwind_v051"]),
        ("merged_neural_plus_curlwind", "winding_store", stores["merged_neural_plus_curlwind"]),
    ]

    if args.probe:
        print(f"\n=== 200-step LR calibration probe (base_lr={args.base_lr}) ===", flush=True)
        for name, mode, st in [conditions[1], conditions[2]]:
            run_one(
                name=name, mode=mode, seed=0, steps=200, base_lr=args.base_lr,
                umb=umb, las_dense=las_dense, las_meta=las_meta, store=st, shell_map=shell_map,
                r1550_pairs=r1550_pairs, all_pairs=all_pairs, log_every=50,
            )
        return

    all_methods: Dict[str, Any] = {}
    for name, mode, st in conditions:
        print(f"\n=== Condition: {name} (steps={args.steps}, base_lr={args.base_lr}, seeds={args.seeds}) ===", flush=True)
        runs = [
            run_one(
                name=name, mode=mode, seed=sd, steps=args.steps, base_lr=args.base_lr,
                umb=umb, las_dense=las_dense, las_meta=las_meta, store=st, shell_map=shell_map,
                r1550_pairs=r1550_pairs, all_pairs=all_pairs, log_every=args.log_every,
            )
            for sd in args.seeds
        ]
        all_methods[name] = {
            "runs": runs,
            "summary_r1550": _agg_seeds(runs, "final_r1550"),
            "summary_all_radii": _agg_seeds(runs, "final_all_radii"),
        }
        s1 = all_methods[name]["summary_r1550"]
        s2 = all_methods[name]["summary_all_radii"]
        print(
            f"  >> SUMMARY {name}: dr={s1['dr_final_mean']:.2f}±{s1['dr_final_std']:.2f} | "
            f"r<=1550 MAE={s1['mae_mean']:.3f}±{s1['mae_std']:.3f} rat={s1['scale_ratio_mean']:.3f} | "
            f"ALL MAE={s2['mae_mean']:.3f}±{s2['mae_std']:.3f} rat={s2['scale_ratio_mean']:.3f}",
            flush=True,
        )

    # Preserve v0.5.0 PHerc0211 record for Limitations section
    prev = json.loads(RESULT_PATH.read_text(encoding="utf-8")) if RESULT_PATH.exists() else {}
    out = {
        "version": "0.5.1",
        "villa_commit": (VILLA_DIR / "VILLA_COMMIT.txt").read_text(encoding="utf-8").splitlines()[0],
        "optimizer": "LazyMomentAdamW (exact fit_spiral.py 5 param_groups + ExponentialLR final=0.3)",
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "phercparis4_v051": {
            "scroll": "PHercParis4 (Scroll 1, L2 9.6 um/vx)",
            "roi": {"z0": Z0, "z1": Z1, "r_min": R_MIN, "r_max": R_MAX},
            "spiral_outward_sense": SENSE,
            "spiral_outward_sense_source": "official ScrollPrize/villa spiral-input-PHercParis4-README.md (curlwind v0.5.1 abstains UNKNOWN)",
            "dr_true_gt_median": dr_true,
            "dr_init": DR_INIT,
            "steps": args.steps,
            "base_lr": args.base_lr,
            "seeds": args.seeds,
            "n_gt_r_le_1550": len(r1550_pairs),
            "n_gt_all_radii": len(all_pairs),
            "merged_store": merge_info,
            "lasagna_meta": las_meta,
            "methods": all_methods,
        },
        "pherc0211_limitations_v050": prev.get("pherc0211", {}),
    }
    RESULT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
