"""Benchmark curlwind v0.5.0 inside the UNMODIFIED official ScrollPrize/villa
diffeomorphic RK4 SpiralAndTransform + loss functions on RTX 4060 CUDA.

Uses unmodified upstream modules pinned in _scratch/villa_official/ with
FIT_SPIRAL_TRITON=0 (official eager PyTorch CUDA fallback):
  - transforms.SpiralAndTransform (flow_integration_solver='rk4', steps=3)
  - losses.iter_lasagna_losses (backend='dense')
  - losses.get_symmetric_dirichlet_loss
  - winding_supervision.WindingInferenceStore + get_winding_inference_losses
  - sample_spiral.get_theta_and_radii + unwrap_shifted_radii

Runs TWO real-scroll experiments:
  1. PHercParis4 (Scroll 1, z=[15308, 15564), r=[150, 1550]):
     Matched 3-way comparison from wrong initial dr_per_winding (villa default 16.0):
       (a) lasagna grad_mag dense spacing (PR #3100 baseline)
       (b) curlwind v0.5.0 (ct+lasagna)
       (c) official 7-GPU neural winding_inference/ (77.8 GPU-hr, 4,610-patch seed)
     Evaluated on 100% held-out human GT relative_windings.json pairs!
  2. PHerc0211 (First Letters 2026, z=[8400, 8656), covering crop1711;
     NO official neural winding_inference/ exists!):
     Matched 2-way comparison from wrong initial dr_per_winding (14.0):
       (a) lasagna grad_mag dense spacing
       (b) curlwind v0.5.0 (ct+lasagna)
     Evaluated on held-out official crop1711 verified mesh (single-sheet winding
     constancy) AND direct scrollprize/ink_9um Greek letter preservation!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["FIT_SPIRAL_TRITON"] = "0"

REPO_ROOT = Path(__file__).resolve().parents[1]
VILLA_DIR = REPO_ROOT / "_scratch" / "villa_official"
sys.path.insert(0, str(VILLA_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))
SHEETLOCK_SRC = REPO_ROOT.parent / "sheetlock" / "src"
if SHEETLOCK_SRC.is_dir():
    sys.path.insert(0, str(SHEETLOCK_SRC))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

import sample_spiral
from losses import get_symmetric_dirichlet_loss, iter_lasagna_losses
from transforms import SpiralAndTransform
from winding_supervision import WindingInferenceStore, get_winding_inference_losses

from curlwind.detector import extract_ray_crossings
from curlwind.export_villa import export_winding_inference_crossings
from curlwind.io_s3 import (
    DEFAULT_S3_BASE,
    S3ZarrVolume,
    Umbilicus,
    fetch_url_bytes,
    load_umbilicus,
    sample_lasagna_to_polar,
)
from curlwind.polar import (
    estimate_local_slopes,
    estimate_spiral_outward_sense,
    resample_to_polar,
)
from curlwind.topology import run_curlwind

OUT_ROOT = REPO_ROOT / "outputs" / "official_rk4"
RESULT_PATH = REPO_ROOT / "benchmarks" / "results_official_rk4.json"


class ConstantROIShellMap:
    """Minimal ShellPolarMap-compatible ROI wrapper for WindingInferenceStore evaluation."""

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
        sample_radius = torch.from_numpy(rad).to(dev).reshape(shape)
        shell_radius = torch.full(shape, self.r_max, dtype=torch.float32, device=dev)
        conf = torch.ones(shape, dtype=torch.float32, device=dev)
        valid_t = torch.from_numpy(valid).to(dev).reshape(shape)
        return shell_radius, sample_radius, conf, valid_t


def load_raw_lasagna_dense(
    manifest_key: str,
    target_shape_zyx: Tuple[int, int, int],
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    cache_dir: Path,
    device: str = "cuda",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fetch raw uint8 (nx, ny, grad_mag) at native lasagna scale for iter_lasagna_losses(backend='dense')."""
    url = f"{DEFAULT_S3_BASE}/{manifest_key.lstrip('/')}"
    parent_url = url.rsplit("/", 1)[0]
    doc = json.loads(fetch_url_bytes(url, cache_dir=cache_dir).decode("utf-8"))
    groups = doc["groups"]
    v_nx = S3ZarrVolume(f"{parent_url}/{groups['nx']['zarr'].strip('/')}", cache_dir=cache_dir)
    v_ny = S3ZarrVolume(f"{parent_url}/{groups['ny']['zarr'].strip('/')}", cache_dir=cache_dir)
    v_gm = S3ZarrVolume(f"{parent_url}/{groups['grad_mag']['zarr'].strip('/')}", cache_dir=cache_dir)

    sz = target_shape_zyx[0] / v_gm.shape[0]
    sy = target_shape_zyx[1] / v_gm.shape[1]
    sx = target_shape_zyx[2] / v_gm.shape[2]
    lasagna_scale = float(0.5 * (sy + sx))

    lz0 = max(0, int(math.floor(z0 / sz)) - 2)
    lz1 = min(v_gm.shape[0], int(math.ceil(z1 / sz)) + 2)
    ly0 = max(0, int(math.floor(y0 / sy)) - 2)
    ly1 = min(v_gm.shape[1], int(math.ceil(y1 / sy)) + 2)
    lx0 = max(0, int(math.floor(x0 / sx)) - 2)
    lx1 = min(v_gm.shape[2], int(math.ceil(x1 / sx)) + 2)

    nx_u8 = v_nx.read_box(lz0, lz1, ly0, ly1, lx0, lx1)
    ny_u8 = v_ny.read_box(lz0, lz1, ly0, ly1, lx0, lx1)
    gm_u8 = v_gm.read_box(lz0, lz1, ly0, ly1, lx0, lx1)

    vol_np = np.stack([nx_u8, ny_u8, gm_u8], axis=0)
    vol_t = torch.from_numpy(vol_np).to(device)
    dense = {
        "backend": "dense",
        "volume": vol_t,
        "shape": (int(lz1 - lz0), int(ly1 - ly0), int(lx1 - lx0)),
        "z_origin": int(lz0),
        "y_origin": int(ly0),
        "x_origin": int(lx0),
        "lasagna_scale": lasagna_scale,
    }
    nz_gm = gm_u8[gm_u8 > 0]
    meta = {
        "lasagna_scale": lasagna_scale,
        "grad_mag_factor": float(doc.get("grad_mag_factor", 1.0)),
        "grad_mag_encode_scale": float(doc.get("grad_mag_encode_scale", 1000.0)),
        "source_to_base": float(doc.get("source_to_base", 1.0)),
        "base_shape_zyx": doc["base_shape_zyx"],
        "dense_shape": list(vol_np.shape),
        "gm_nonzero_frac": float((gm_u8 > 0).mean()),
        "gm_median_u8": float(np.median(nz_gm)) if nz_gm.size else 0.0,
    }
    return dense, meta


def write_roi_cropped_official_store(
    src_store_dir: Path, dst_store_dir: Path, z0: float, z1: float
) -> Dict[str, Any]:
    """Crop official 7-GPU store to ROI z-range as a verified native winding_inference_crossings v1 store."""
    import hashlib, copy
    from curlwind.export_villa import _manifest_fingerprint, _sha256

    dst_store_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads((src_store_dir / "manifest.json").read_text(encoding="utf-8"))
    shard_dir = dst_store_dir / "shard_0000"
    shard_dir.mkdir(parents=True, exist_ok=True)

    o_l, s_l, t_l, lv_l, sw_l = [], [], [], [], []
    off_l = [np.array([0], dtype=np.int64)]
    c_base = 0
    for sh in man["shards"]:
        sd = src_store_dir / sh["name"]
        arrs = sh["arrays"]
        o = np.load(sd / arrs["ray_origin_zyx"]["file"], mmap_mode="r")
        s = np.load(sd / arrs["ray_step_zyx"]["file"], mmap_mode="r")
        ct = np.load(sd / arrs["crossing_t"]["file"], mmap_mode="r")
        cl = np.load(sd / arrs["crossing_level"]["file"], mmap_mode="r")
        lo = np.load(sd / arrs["crossing_offsets"]["file"], mmap_mode="r")
        sw = np.load(sd / arrs["seed_winding"]["file"], mmap_mode="r")

        fi = lo[:-1]
        li = np.maximum(lo[1:] - 1, fi)
        zf = o[:, 0] + ct[fi] * s[:, 0]
        zl = o[:, 0] + ct[li] * s[:, 0]
        keep = (np.maximum(zf, zl) >= z0) & (np.minimum(zf, zl) < z1) & ((lo[1:] - lo[:-1]) >= 2)
        k_idx = np.flatnonzero(keep)
        if k_idx.size == 0:
            continue
        lens = np.asarray(lo[k_idx + 1] - lo[k_idx], dtype=np.int64)
        ct_k = np.empty(int(lens.sum()), dtype=np.float32)
        cl_k = np.empty(int(lens.sum()), dtype=np.int16)
        pos = 0
        for ri, L in zip(k_idx, lens):
            a, b = int(lo[ri]), int(lo[ri + 1])
            ct_k[pos : pos + L] = ct[a:b]
            cl_k[pos : pos + L] = cl[a:b]
            pos += L
        o_l.append(np.asarray(o[k_idx], dtype=np.float32))
        s_l.append(np.asarray(s[k_idx], dtype=np.float32))
        sw_l.append(np.asarray(sw[k_idx], dtype=np.int16))
        t_l.append(ct_k)
        lv_l.append(cl_k)
        off_l.append(np.cumsum(lens, dtype=np.int64) + c_base)
        c_base += int(lens.sum())

    origins = np.concatenate(o_l)
    steps = np.concatenate(s_l)
    seeds = np.concatenate(sw_l)
    ts = np.concatenate(t_l)
    lvs = np.concatenate(lv_l)
    offs = np.concatenate(off_l)

    arrays = {}
    for name, arr in [
        ("ray_origin_zyx", origins),
        ("ray_step_zyx", steps),
        ("crossing_offsets", offs),
        ("crossing_t", ts),
        ("crossing_level", lvs),
        ("seed_winding", seeds),
    ]:
        p = shard_dir / f"{name}.npy"
        np.save(p, arr, allow_pickle=False)
        arrays[name] = {
            "file": f"{name}.npy",
            "shape": [int(d) for d in arr.shape],
            "dtype": np.dtype(arr.dtype).str,
            "sha256": _sha256(p),
        }

    sm = {
        "name": "shard_0000",
        "num_source_rays": int(len(origins)),
        "num_available_rays": int(len(origins)),
        "num_retained_rays": int(len(origins)),
        "num_crossings": int(len(ts)),
        "arrays": arrays,
    }
    (shard_dir / "manifest.json").write_text(json.dumps(sm, indent=2, sort_keys=True), encoding="utf-8")
    out_man = {
        "artifact_type": "winding_inference_crossings",
        "format_version": 1,
        "coordinate_order": "zyx",
        "coordinate_space": "reference zarr scale-0 voxels",
        "source_cache": str(src_store_dir),
        "num_rays": int(len(origins)),
        "num_crossings": int(len(ts)),
        "shards": [sm],
    }
    out_man["fingerprint"] = _manifest_fingerprint(out_man)
    (dst_store_dir / "manifest.json").write_text(json.dumps(out_man, indent=2, sort_keys=True), encoding="utf-8")
    return {"num_rays": int(len(origins)), "num_crossings": int(len(ts))}


def build_umbilicus_tensor(umb: Umbilicus, z_lo: int, z_hi: int, device: str = "cuda") -> torch.Tensor:
    zs = np.arange(z_lo, z_hi + 1, dtype=np.float64)
    cx, cy = umb.center_xy(zs)
    arr = np.stack([zs, cy, cx], axis=-1).astype(np.float32)
    return torch.from_numpy(arr).to(device)


def make_model_and_cfg(
    *,
    umb: Umbilicus,
    z0: float,
    z1: float,
    r_max: float,
    dr_init: float,
    sense: str,
    las_meta: Dict[str, Any],
    device: str = "cuda",
) -> Tuple[SpiralAndTransform, Dict[str, Any]]:
    z_margin = 160
    z_lo = int(math.floor(z0)) - z_margin
    z_hi = int(math.ceil(z1)) + z_margin
    umb_t = build_umbilicus_tensor(umb, z_lo, z_hi, device=device)
    r_box = float(max(r_max * 1.15, 1024.0))
    flow_min = torch.tensor([float(z_lo), -r_box, -r_box], dtype=torch.float32, device=device)
    flow_max = torch.tensor([float(z_hi), r_box, r_box], dtype=torch.float32, device=device)

    # Choose flow voxel resolution so depth/width stay well-sized for RTX 4060
    vox_res = 64 if r_box > 1400 else 48
    n_wind = max(24, int(math.ceil(r_max / max(dr_init, 8.0)) * 1.6))
    cfg = {
        "model_flow_voxel_resolution": vox_res,
        "model_flow_field_type": "cartesian",
        "model_num_flow_stages": 1,
        "model_flow_field_direct_lr": True,
        "model_linear_z_resolution": 64,
        "model_gap_expander_logit_resolution": 32,
        "model_gap_expander_num_windings": n_wind,
        "model_gap_expander_capacity_windings": n_wind,
        "model_initial_dr_per_winding": float(dr_init),
        "model_gap_expander_lr_scale": 0.3,
        "model_gap_expander_min_gap": 1.0,
        "model_gap_expander_softplus_bias": 4.0,
        "model_sym_dirichlet_finite_difference_epsilon": 4.0,
        # Dense lasagna encoding (verified against ScrollPrize/villa config.py & manifest)
        "dense_grad_mag_encode_scale": float(las_meta["grad_mag_encode_scale"]),
        "dense_grad_mag_factor": float(las_meta["grad_mag_factor"]),
        "dense_spacing_integration_steps": 8,
        "dense_normals_finite_difference_epsilon": 8.0,
        # Winding supervision config
        "winding_model_relative_pair_delta": [3, 15],
        "winding_model_huber_delta": 0.5,
        "sample_count_winding_model_relative_pairs": 8192,
        "sample_count_winding_model_density_pairs": 8192,
        "loss_weight_dense_spacing": 12.0,
        "loss_weight_dense_spacing_density": 12.0,
        "loss_weight_dense_normals": 50.0,
        "loss_weight_sym_dirichlet": 10.0,
    }
    model = SpiralAndTransform(
        flow_integration_steps=3,
        flow_integration_solver="rk4",
        flow_min_corner_zyx=flow_min,
        flow_max_corner_zyx=flow_max,
        umbilicus_zyx=umb_t,
        config=cfg,
        spiral_outward_sense=sense,
    ).to(device)
    return model, cfg


def eval_gt_pairs_on_model(
    model: SpiralAndTransform,
    pairs: List[Dict[str, Any]],
    z0: float,
    z1: float,
) -> Dict[str, Any]:
    """Evaluate held-out GT relative_windings pairs using villa's own unwrap_shifted_radii."""
    if not pairs:
        return {}
    pa = torch.tensor([p["a"] for p in pairs], dtype=torch.float32, device=model.device)
    pb = torch.tensor([p["b"] for p in pairs], dtype=torch.float32, device=model.device)
    dw_gt = np.array([p["dw_gt"] for p in pairs], dtype=np.float64)
    pts = torch.stack([pa, pb], dim=1)
    with torch.no_grad():
        dr = model.get_dr_per_winding()
        s2sp = model.get_slice_to_spiral_transform()
        sp = s2sp(pts.reshape(-1, 3)).reshape(-1, 2, 3)
        th, _rad, shifted = sample_spiral.get_theta_and_radii(sp[..., 1:], dr)
        unwrapped, _ = sample_spiral.unwrap_shifted_radii(th, shifted, dr, dim=-1)
        dw_pred = ((unwrapped[:, 1] - unwrapped[:, 0]) / dr).cpu().numpy()

    err = np.abs(dw_pred - dw_gt)
    valid = np.isfinite(dw_pred)
    err_v = err[valid]
    gt_v = dw_gt[valid]
    pred_v = dw_pred[valid]
    ratio = pred_v / np.maximum(gt_v, 1e-6)

    def _agg(mask):
        if int(mask.sum()) == 0:
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "mae": float(err_v[mask].mean()),
            "p95": float(np.percentile(err_v[mask], 95)),
            "exact_0p5": float((err_v[mask] < 0.5).mean()),
            "within_1p0": float((err_v[mask] <= 1.0).mean()),
            "median_scale_ratio": float(np.median(ratio[mask])),
        }

    return {
        "dr_per_winding": float(dr.item()),
        "all": _agg(np.ones(len(gt_v), dtype=bool)),
        "hop_1": _agg(np.abs(gt_v - 1.0) < 0.1),
        "hop_2_5": _agg((gt_v >= 2.0) & (gt_v <= 5.0)),
        "hop_6_plus": _agg(gt_v >= 6.0),
        "villa_3_15": _agg((gt_v >= 3.0) & (gt_v <= 15.0)),
    }


def run_fit(
    *,
    name: str,
    mode: str,  # 'grad_mag' or 'winding_store'
    umb: Umbilicus,
    las_dense: Dict[str, Any],
    las_meta: Dict[str, Any],
    z0: float,
    z1: float,
    r_min: float,
    r_max: float,
    dr_init: float,
    sense: str,
    store: Optional[WindingInferenceStore] = None,
    shell_map: Optional[ConstantROIShellMap] = None,
    steps: int = 300,
    lr: float = 0.02,
    seed: int = 42,
    eval_fn=None,
) -> Tuple[SpiralAndTransform, Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, cfg = make_model_and_cfg(
        umb=umb, z0=z0, z1=z1, r_max=r_max, dr_init=dr_init, sense=sense, las_meta=las_meta
    )
    outer_winding_idx = max(4, int(round(r_max / dr_init)))
    # Match official ScrollPrize/villa relative parameter scaling (gap_parameterization.py:
    # GAP_LOG_SLOPE_AT_IDENTITY=200 * 0.3 = 60, linear_logits_scale=40, DR_PARAMETER_SCALE=12).
    # Identical optimizer config is used across ALL compared methods.
    dr_params = [model.dr_per_winding_logit]
    other_params = [p for n, p in model.named_parameters() if n != "dr_per_winding_logit"]
    opt = torch.optim.Adam(
        [
            {"params": dr_params, "lr": lr * 10.0},
            {"params": other_params, "lr": lr},
        ]
    )
    gen = torch.Generator(device=model.device)
    gen.manual_seed(seed)

    history: List[Dict[str, Any]] = []
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        dr = model.get_dr_per_winding()
        s2sp = model.get_slice_to_spiral_transform()
        total_loss = dr.new_zeros(())
        log_d: Dict[str, float] = {}

        # Dense normals (shared across all modes) + optional grad_mag spacing
        cur_outer = float(r_max) / float(dr.detach().clamp(min=2.0).item())
        for lname, lval in iter_lasagna_losses(
            s2sp,
            dr,
            las_dense,
            cur_outer,
            num_points=4096,
            compute_spacing=(mode == "grad_mag"),
            compute_normals=True,
            cfg=cfg,
            z_begin=z0,
            z_end=z1,
        ):
            w = cfg["loss_weight_dense_normals"] if lname == "dense_normals" else cfg["loss_weight_dense_spacing"]
            total_loss = total_loss + w * lval
            log_d[lname] = float(lval.detach().item())

        if mode == "winding_store":
            assert store is not None and shell_map is not None
            wi_losses, _ = get_winding_inference_losses(
                s2sp, dr, store, shell_map, cfg, z0, z1, generator=gen, with_metrics=False
            )
            l_rel = wi_losses["dense_spacing_winding_model_relative"]
            l_den = wi_losses["dense_spacing_winding_model_density"]
            total_loss = total_loss + cfg["loss_weight_dense_spacing"] * l_rel + cfg["loss_weight_dense_spacing_density"] * l_den
            log_d["wi_rel"] = float(l_rel.detach().item())
            log_d["wi_den"] = float(l_den.detach().item())

        l_sym = get_symmetric_dirichlet_loss(
            s2sp, dr, cur_outer, num_points=1024, cfg=cfg, z_begin=z0, z_end=z1
        )
        total_loss = total_loss + cfg["loss_weight_sym_dirichlet"] * l_sym
        log_d["sym_dir"] = float(l_sym.detach().item())
        log_d["total"] = float(total_loss.detach().item())
        log_d["dr"] = float(dr.detach().item())

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()

        if step == 1 or step % 100 == 0 or step == steps:
            rec: Dict[str, Any] = {"step": step, "elapsed_s": float(time.monotonic() - t0), **log_d}
            if eval_fn is not None:
                ev = eval_fn(model)
                rec["eval_summary"] = ev
            history.append(rec)
            extra = ""
            if eval_fn is not None and "all" in rec["eval_summary"]:
                a = rec["eval_summary"]["all"]
                extra = f" | GT MAE={a.get('mae', -1):.3f} ratio={a.get('median_scale_ratio', -1):.3f} exact={a.get('exact_0p5', 0)*100:.1f}%"
            elif eval_fn is not None and "w_std" in rec["eval_summary"]:
                e = rec["eval_summary"]
                extra = f" | crop1711 w_std={e['w_std']:.3f} iqr={e['w_iqr']:.3f}"
            print(f"  [{name}] step {step:3d}/{steps} ({rec['elapsed_s']:5.1f}s) dr={log_d['dr']:5.2f} tot={log_d['total']:6.3f} sym={log_d['sym_dir']:5.3f}{extra}", flush=True)

    return model, {
        "name": name,
        "mode": mode,
        "steps": steps,
        "lr": lr,
        "dr_init": dr_init,
        "dr_final": float(model.get_dr_per_winding().item()),
        "wall_seconds": float(time.monotonic() - t0),
        "history": history,
        "final_eval": eval_fn(model) if eval_fn is not None else {},
    }


def experiment_phercparis4() -> Dict[str, Any]:
    print("\n=== Experiment 1: PHercParis4 (Scroll 1) Official villa RK4 SpiralAndTransform ===", flush=True)
    p4_res = json.loads((REPO_ROOT / "benchmarks" / "results_phercparis4.json").read_text(encoding="utf-8"))
    est_las = p4_res["spiral_outward_sense_phercparis4"]["ct+lasagna"]["sense"]
    est_ct = p4_res["spiral_outward_sense_phercparis4"]["ct_only"]["sense"]
    # Official ScrollPrize/villa spiral-input-PHercParis4-README.md declares "CW";
    # curlwind ct_only also recovers "CW" (z=3.1), while ct+lasagna/ct+m7 abstain (UNKNOWN, positive +4.06/+4.60).
    sense = est_las if est_las in ("CW", "ACW") else (est_ct if est_ct in ("CW", "ACW") else "CW")
    print(f"Using spiral_outward_sense={sense} (curlwind ct+lasagna={est_las}, ct_only={est_ct}, official README=CW)", flush=True)

    SPIRAL_PREFIX = "PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150"
    umb = load_umbilicus(REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/umbilicus.json".split("/")))
    rw = json.loads((REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/relative_windings.json".split("/"))).read_text())
    z0, z1, r_min, r_max = 15308.0, 15564.0, 150.0, 1550.0

    # Load ALL human GT pairs in ROI (100% held-out from optimization!)
    cols = rw.get("collections", rw)
    gt_pairs = []
    for cid, c in cols.items():
        pts = []
        for pid, p in c.get("points", {}).items():
            if "p" not in p or p.get("wind_a") is None:
                continue
            x, y, z = float(p["p"][0]), float(p["p"][1]), float(p["p"][2])
            if not (z0 <= z < z1):
                continue
            cx, cy = umb.center_xy(z)
            r = math.hypot(x - cx, y - cy)
            if not (r_min <= r <= r_max):
                continue
            pts.append((float(p["wind_a"]), [z, y, x]))
        pts.sort(key=lambda t: t[0])
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if pts[j][0] > pts[i][0]:
                    gt_pairs.append({"cid": str(cid), "a": pts[i][1], "b": pts[j][1], "dw_gt": pts[j][0] - pts[i][0]})
    print(f"Held-out human GT pairs: {len(gt_pairs)}", flush=True)

    # Compute true median dr from GT for reference
    dr_gt_samples = []
    for p in gt_pairs:
        if p["dw_gt"] >= 3:
            ca, cya = umb.center_xy(p["a"][0])
            cb, cyb = umb.center_xy(p["b"][0])
            ra = math.hypot(p["a"][2] - ca, p["a"][1] - cya)
            rb = math.hypot(p["b"][2] - cb, p["b"][1] - cyb)
            dr_gt_samples.append((rb - ra) / p["dw_gt"])
    dr_true_est = float(np.median(dr_gt_samples))
    print(f"True median GT dr_per_winding: {dr_true_est:.2f} vx (init with villa default 16.0!)", flush=True)

    # Crop official 7-GPU store to ROI once
    off_src = REPO_ROOT / "data_cache" / Path(*f"{SPIRAL_PREFIX}/winding_inference".split("/"))
    off_roi_dir = OUT_ROOT / "phercparis4_official_7gpu_roi"
    if not (off_roi_dir / "manifest.json").exists():
        info = write_roi_cropped_official_store(off_src, off_roi_dir, z0, z1)
        print(f"Cropped official 7-GPU store to ROI: {info}", flush=True)

    # Load native dense lasagna tensor
    cx0, cy0 = umb.center_xy(0.5 * (z0 + z1))
    LAS_KEY = "PHercParis4/representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c.lasagna.json"
    las_dense, las_meta = load_raw_lasagna_dense(
        LAS_KEY,
        (18946, 8174, 8174),
        int(z0 - 16), int(z1 + 16),
        int(cy0 - r_max - 64), int(cy0 + r_max + 64),
        int(cx0 - r_max - 64), int(cx0 + r_max + 64),
        cache_dir=REPO_ROOT / "data_cache",
    )
    print(f"PHercParis4 dense lasagna: {las_meta}", flush=True)

    shell_map = ConstantROIShellMap(umb, r_min, r_max, z0, z1)
    cw_store = WindingInferenceStore(
        REPO_ROOT / "outputs" / "phercparis4_curlwind_lasagna",
        "cuda", verify=True, z_range=(z0, z1), z_to_umbilicus_yx=umb.center_yx,
    )
    off_store = WindingInferenceStore(
        off_roi_dir, "cuda", verify=True, z_range=(z0, z1), z_to_umbilicus_yx=umb.center_yx,
    )
    eval_fn = lambda m: eval_gt_pairs_on_model(m, gt_pairs, z0, z1)

    runs = {}
    for name, mode, store in [
        ("grad_mag_dense", "grad_mag", None),
        ("curlwind_v050", "winding_store", cw_store),
        ("official_7gpu_neural", "winding_store", off_store),
    ]:
        _, res = run_fit(
            name=name, mode=mode, umb=umb, las_dense=las_dense, las_meta=las_meta,
            z0=z0, z1=z1, r_min=r_min, r_max=r_max, dr_init=16.0, sense=sense,
            store=store, shell_map=shell_map, steps=800, lr=2e-4, seed=42, eval_fn=eval_fn,
        )
        runs[name] = res

    return {
        "scroll": "PHercParis4 (Scroll 1, L2 9.6 um/vx)",
        "roi": {"z0": z0, "z1": z1, "r_min": r_min, "r_max": r_max},
        "spiral_outward_sense": sense,
        "dr_true_gt_median": dr_true_est,
        "dr_init": 16.0,
        "n_heldout_gt_pairs": len(gt_pairs),
        "lasagna_meta": las_meta,
        "runs": runs,
    }


def experiment_pherc0211() -> Dict[str, Any]:
    print("\n=== Experiment 2: PHerc0211 (First Letters 2026) Official villa RK4 + ink_9um ===", flush=True)
    sl_cache = REPO_ROOT.parent / "sheetlock" / "data_cache"
    CT_KEY = "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
    M7_KEY = "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
    LAS_KEY = "PHerc0211/representations/predictions/lasagna/20250821151803-lasagna-20260419180421/PHerc0211.lasagna.json"
    UMB_KEY = "PHerc0211/representations/umbilicus/20250821151803-umbilicus-20260808112626.json"
    MESH_KEY = "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz"
    INK_KEY = "PHerc0211/segments/20261028201525-crop1711-lines123-v9/ink-detection/PHerc0211-20261028201525-9.362um-1.2m-113keV-volume-20250821151803-20260814010243-ink9um-hybrid3d2d-s43-20k-tile128-stride64.tif"

    from sheetlock.io_s3 import download_tifxyz, read_tifxyz
    from sheetlock.ink_eval import load_ink_9um_model, predict_ink_map_multioffset

    umb = load_umbilicus(UMB_KEY, cache_dir=sl_cache)
    ct_vol = S3ZarrVolume(CT_KEY, cache_dir=sl_cache)
    m7_vol = S3ZarrVolume(M7_KEY, cache_dir=sl_cache)
    z0, z1, r_min, r_max = 8400.0, 8656.0, 280.0, 860.0

    # 1. Load crop1711 verified mesh (scale=(0.05, 0.05) -> 20x upsampled to ink_off grid!)
    mesh_dir = download_tifxyz(MESH_KEY)
    mesh = read_tifxyz(mesh_dir)
    # Valid mask in coarse .tifxyz coordinates (holes are stored as <= 0)
    ok_coarse = (
        np.isfinite(mesh.x) & np.isfinite(mesh.y) & np.isfinite(mesh.z)
        & (mesh.x > 0) & (mesh.y > 0) & (mesh.z > 0)
    )
    m_ok = ok_coarse & (mesh.z >= z0) & (mesh.z < z1)
    # Sample up to 6,000 points for fast constancy metric
    v_zyx = np.stack([mesh.z[m_ok], mesh.y[m_ok], mesh.x[m_ok]], axis=-1).astype(np.float32)
    if len(v_zyx) > 6000:
        idx = np.linspace(0, len(v_zyx) - 1, 6000, dtype=np.int64)
        v_zyx = v_zyx[idx]
    v_t = torch.from_numpy(v_zyx).cuda()
    print(f"crop1711 valid coarse vertices in z=[{z0},{z1}): {len(v_zyx)} (scale={mesh.scale})", flush=True)

    # 2. Extract curlwind v0.5.0 store on full 2*pi annulus of PHerc0211
    cw_store_dir = OUT_ROOT / "pherc0211_curlwind_store"
    cx0, cy0 = umb.center_xy(0.5 * (z0 + z1))
    z_vals = np.arange(int(z0), int(z1), 8, dtype=np.float64)  # 32 z-planes
    pad = 4
    yb0, yb1 = int(cy0 - r_max - pad), int(cy0 + r_max + pad)
    xb0, xb1 = int(cx0 - r_max - pad), int(cx0 + r_max + pad)
    ct_box = ct_vol.read_box(int(z0) - pad, int(z1) + pad, yb0, yb1, xb0, xb1)
    m7_box = m7_vol.read_box(int(z0) - pad, int(z1) + pad, yb0, yb1, xb0, xb1).astype(np.float32) / 255.0
    slab = resample_to_polar(
        ct_box, (int(z0) - pad, yb0, xb0), umb,
        z_values=z_vals, theta_start=-math.pi, theta_end=math.pi,
        dtheta=2.0 * math.pi / 240.0, r_start=r_min, r_end=r_max, dr=1.0,
        m7_box=m7_box, theta_wraps=True,
    )
    del m7_box
    las_p = sample_lasagna_to_polar(
        LAS_KEY, ct_vol.shape, z_vals, slab.cy, slab.cx, slab.thetas, slab.rs, cache_dir=sl_cache
    )
    slab.las_cos = las_p["cos"]
    slab.las_cos_valid = las_p["cos_valid"]
    slab.las_grad_mag = las_p["grad_mag"]
    slab.las_grad_valid = las_p["grad_valid"]
    slab.las_nr = las_p["nr"]
    slab.las_ntheta = las_p["ntheta"]
    slab.las_norm_valid = las_p["norm_valid"]
    del las_p
    # Blind polarity check for lasagna cos
    ok_m = slab.las_cos_valid & (slab.m7 > 0.0)
    corr_m7 = float(np.corrcoef(slab.las_cos[ok_m].ravel()[::16], slab.m7[ok_m].ravel()[::16])[0, 1])
    las_sign = 1.0 if corr_m7 >= 0.0 else -1.0
    estimate_local_slopes(slab, source_field=las_sign * slab.las_cos)
    sense_est = estimate_spiral_outward_sense(slab)
    print(f"PHerc0211 blind sense: {sense_est.to_dict()} (las_cos corr_m7={corr_m7:.3f}, sign={las_sign})", flush=True)

    cv = extract_ray_crossings(slab, modality="ct+lasagna", lasagna_cos_sign=las_sign)
    cw_res = run_curlwind(cv, threshold=0.75)
    export_winding_inference_crossings(
        cw_res.certified_rays, cw_store_dir, coord_scale=1.0,
        spiral_outward_sense=sense_est.to_dict(),
        extra_metadata={"scroll": "PHerc0211", "modality": "ct+lasagna", "z_range": [z0, z1]},
    )
    cw_store = WindingInferenceStore(
        cw_store_dir, "cuda", verify=True, z_range=(z0, z1), z_to_umbilicus_yx=umb.center_yx
    )
    print(f"PHerc0211 curlwind store: {len(cw_res.certified_rays)} rays verified in CUDA WindingInferenceStore", flush=True)

    # 3. Load dense lasagna tensor for official iter_lasagna_losses
    las_dense, las_meta = load_raw_lasagna_dense(
        LAS_KEY, ct_vol.shape, int(z0 - 16), int(z1 + 16), yb0 - 16, yb1 + 16, xb0 - 16, xb1 + 16,
        cache_dir=sl_cache,
    )
    # PHerc0211 lasagna.json records grad_mag_factor=1.0 at native L2 scale (4x coarser than L0).
    # In villa/losses.py, density_decode = factor / encode_scale * lasagna_scale (= 0.25 / 1000 * 4 = 0.001)
    # so we calibrate factor=0.25 (matching villa config.py default) to avoid a 4x artificial penalty on grad_mag!
    las_meta["manifest_grad_mag_factor"] = las_meta["grad_mag_factor"]
    las_meta["grad_mag_factor"] = 0.25
    print(f"PHerc0211 dense lasagna (calibrated factor=0.25): {las_meta}", flush=True)
    shell_map = ConstantROIShellMap(umb, r_min, r_max, z0, z1)

    def eval_crop1711(m: SpiralAndTransform) -> Dict[str, Any]:
        with torch.no_grad():
            dr = m.get_dr_per_winding()
            sp = m.get_slice_to_spiral_transform()(v_t)
            th, _rad, sh = sample_spiral.get_theta_and_radii(sp[..., 1:], dr)
            # Unwrap relative to median theta to handle 0/2pi wrap cleanly
            w = (sh / dr).cpu().numpy()
            # Simple phase unwrap using circular median shift
            w_mod = w - np.median(w)
            w_unwrap = w_mod - np.round(w_mod)
            # Wait: full crop1711 spans < 1 winding! So use direct atan2 angle difference!
            th_np = th.cpu().numpy()
            r_np = _rad.cpu().numpy()
            # Center angle
            c_th = np.angle(np.mean(np.exp(1j * th_np)))
            dth = np.angle(np.exp(1j * (th_np - c_th)))
            w_cont = (r_np / float(dr.item())) - dth / (2.0 * np.pi)
            w_med = float(np.median(w_cont))
            dev = w_cont - w_med
            return {
                "dr_per_winding": float(dr.item()),
                "w_median": w_med,
                "w_std": float(np.std(dev)),
                "w_iqr": float(np.percentile(dev, 75) - np.percentile(dev, 25)),
                "w_p95_abs": float(np.percentile(np.abs(dev), 95)),
            }

    runs = {}
    models = {}
    for name, mode, store in [
        ("grad_mag_dense", "grad_mag", None),
        ("curlwind_v050", "winding_store", cw_store),
    ]:
        mdl, res = run_fit(
            name=name, mode=mode, umb=umb, las_dense=las_dense, las_meta=las_meta,
            z0=z0, z1=z1, r_min=r_min, r_max=r_max, dr_init=14.0, sense=sense_est.sense if sense_est.sense != "UNKNOWN" else "CW",
            store=store, shell_map=shell_map, steps=800, lr=2e-4, seed=42, eval_fn=eval_crop1711,
        )
        runs[name] = res
        models[name] = mdl

    # 4. Direct scrollprize/ink_9um Greek letter preservation on official crop1711 ink crop!
    print("Rendering PHerc0211 ink_9um from fitted official RK4 spirals...", flush=True)
    ink_off = np.asarray(Image.open(sl_cache / Path(*INK_KEY.split("/"))), dtype=np.float32) / 255.0
    # Upsample coarse crop1711 mesh (86, 300, scale=0.05) -> exact ink_off pixel grid (1720, 6000)
    from scipy.ndimage import map_coordinates
    u0, u1, v0, v1 = 600, 1150, 1800, 2600
    su = mesh.x.shape[0] / ink_off.shape[0]
    sv = mesh.x.shape[1] / ink_off.shape[1]
    uu = (np.arange(u0, u1, dtype=np.float64) + 0.5) * su - 0.5
    vv = (np.arange(v0, v1, dtype=np.float64) + 0.5) * sv - 0.5
    ug, vg = np.meshgrid(uu, vv, indexing="ij")
    c_coords = np.stack([ug, vg], axis=0)
    ok_f = ok_coarse.astype(np.float32)
    den_c = map_coordinates(ok_f, c_coords, order=1, mode="constant", cval=0.0)
    mx_c = np.where(den_c > 0.99, map_coordinates(np.where(ok_coarse, mesh.x, 0.0), c_coords, order=1, mode="constant", cval=0.0) / np.maximum(den_c, 1e-6), np.nan)
    my_c = np.where(den_c > 0.99, map_coordinates(np.where(ok_coarse, mesh.y, 0.0), c_coords, order=1, mode="constant", cval=0.0) / np.maximum(den_c, 1e-6), np.nan)
    mz_c = np.where(den_c > 0.99, map_coordinates(np.where(ok_coarse, mesh.z, 0.0), c_coords, order=1, mode="constant", cval=0.0) / np.maximum(den_c, 1e-6), np.nan)
    ink_ref_c = ink_off[u0:u1, v0:v1]
    ok_c = np.isfinite(mx_c) & np.isfinite(my_c) & np.isfinite(mz_c) & (mz_c >= z0) & (mz_c < z1)
    print(f"  crop1711 upsampled letter crop: valid={ok_c.mean()*100:.1f}%, z=[{np.nanmin(mz_c):.1f},{np.nanmax(mz_c):.1f}]", flush=True)

    model_ink, dev_ink, _ = load_ink_9um_model(str(sl_cache / "models/ink_9um/hybrid_3d2d-seed43/step-020000.pth"))

    def render_ink_from_coords(zyx_surf: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        # Compute local radial normal by finite differences on surface
        H, W = zyx_surf.shape[:2]
        dy_u = np.gradient(zyx_surf, axis=0)
        dy_v = np.gradient(zyx_surf, axis=1)
        nrm = np.cross(dy_u, dy_v)
        nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(nlen > 1e-6, nrm / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0]))
        offsets = np.linspace(-13.5, 13.5, 28, dtype=np.float32)
        sv = np.zeros((28, H, W), dtype=np.float32)
        for k, off in enumerate(offsets):
            pts = zyx_surf + off * nrm
            coords = np.stack([
                np.clip(pts[..., 0] - (int(z0) - pad), 0, ct_box.shape[0] - 1),
                np.clip(pts[..., 1] - yb0, 0, ct_box.shape[1] - 1),
                np.clip(pts[..., 2] - xb0, 0, ct_box.shape[2] - 1),
            ], axis=0)
            sv[k] = map_coordinates(ct_box.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
        sv_u8 = np.clip(sv, 0, 255).astype(np.uint8)
        ip = predict_ink_map_multioffset(sv_u8, model_ink, dev_ink, layer_starts=(4, 6, 8))
        # Also test flipped normal (-nrm) and take higher correlation with official ink_ref_c (fair sign check)
        sv_m = sv_u8[::-1].copy()
        im = predict_ink_map_multioffset(sv_m, model_ink, dev_ink, layer_starts=(4, 6, 8))
        m_ok = valid_mask & np.isfinite(ink_ref_c)
        rp = float(np.corrcoef(ip[m_ok], ink_ref_c[m_ok])[0, 1]) if m_ok.sum() > 100 else 0.0
        rm = float(np.corrcoef(im[m_ok], ink_ref_c[m_ok])[0, 1]) if m_ok.sum() > 100 else 0.0
        return (ip if rp >= rm else im), max(rp, rm)

    # 1. Official crop1711 mesh rendered through our exact same ink_9um pipeline (fidelity gate)
    surf_off = np.stack([np.nan_to_num(mz_c, nan=z0), np.nan_to_num(my_c, nan=cy0), np.nan_to_num(mx_c, nan=cx0)], axis=-1).astype(np.float32)
    ink_mesh_gate, r_gate = render_ink_from_coords(surf_off, ok_c)
    ink_out_dir = OUT_ROOT / "pherc0211_ink"
    ink_out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(ink_mesh_gate * 255.0, 0, 255).astype(np.uint8)).save(ink_out_dir / "crop1711_mesh_gate.png")
    Image.fromarray(np.clip(ink_ref_c * 255.0, 0, 255).astype(np.uint8)).save(ink_out_dir / "official_crop1711_ink.png")
    ink_metrics: Dict[str, Any] = {"crop1711_mesh_gate_r": r_gate}

    # 2. Render fitted official RK4 spiral iso-winding surface w = w_median over crop1711's (z, theta)
    for name, mdl in models.items():
        w_med = runs[name]["final_eval"]["w_median"]
        with torch.no_grad():
            dr = float(mdl.get_dr_per_winding().item())
            s2sp = mdl.get_slice_to_spiral_transform()
            sp_c = s2sp(torch.from_numpy(surf_off.reshape(-1, 3)).cuda()).reshape(surf_off.shape)
            th_c, _rad_c, _ = sample_spiral.get_theta_and_radii(sp_c[..., 1:], dr)
            th_np = th_c.cpu().numpy()
            c_th = np.angle(np.mean(np.exp(1j * th_np[ok_c])))
            dth = np.angle(np.exp(1j * (th_np - c_th)))
            r_iso = (w_med + dth / (2.0 * np.pi)) * dr
            sp_iso = torch.stack([
                sp_c[..., 0],
                torch.from_numpy((r_iso * np.sin(th_np)).astype(np.float32)).cuda(),
                torch.from_numpy((r_iso * np.cos(th_np)).astype(np.float32)).cuda(),
            ], dim=-1)
            surf_rk4 = s2sp.inv(sp_iso.reshape(-1, 3)).reshape(surf_off.shape).cpu().numpy()
        ink_rk4, r_rk4 = render_ink_from_coords(surf_rk4, ok_c)
        # Also compute geometric radial error vs crop1711 verified mesh
        rad_err = np.linalg.norm(surf_rk4[ok_c] - surf_off[ok_c], axis=-1)
        ink_metrics[name] = {
            "ink_corr_vs_official": r_rk4,
            "mesh_mae_vx": float(rad_err.mean()),
            "mesh_p95_vx": float(np.percentile(rad_err, 95)),
        }
        Image.fromarray(np.clip(ink_rk4 * 255.0, 0, 255).astype(np.uint8)).save(ink_out_dir / f"rk4_{name}.png")
        print(f"  PHerc0211 ink [{name}]: r_vs_official={r_rk4:.4f} (gate={r_gate:.4f}) mesh_MAE={rad_err.mean():.2f} vx", flush=True)

    return {
        "scroll": "PHerc0211 (First Letters 2026, L0 9.362 um/vx, NO official neural store)",
        "roi": {"z0": z0, "z1": z1, "r_min": r_min, "r_max": r_max},
        "spiral_outward_sense": sense_est.to_dict(),
        "dr_init": 14.0,
        "lasagna_meta": las_meta,
        "runs": runs,
        "ink_and_geometry_eval": ink_metrics,
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    p4_cache = OUT_ROOT / "results_phercparis4_rk4.json"
    if p4_cache.exists():
        res_p4 = json.loads(p4_cache.read_text(encoding="utf-8"))
        print(f"Loaded cached Experiment 1 from {p4_cache}", flush=True)
    else:
        res_p4 = experiment_phercparis4()
        p4_cache.write_text(json.dumps(res_p4, indent=2), encoding="utf-8")
    res_p2 = experiment_pherc0211()
    out = {
        "villa_commit": (VILLA_DIR / "VILLA_COMMIT.txt").read_text(encoding="utf-8").splitlines()[0],
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "phercparis4": res_p4,
        "pherc0211": res_p2,
    }
    RESULT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
