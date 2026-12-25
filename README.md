# curlwind

**Scale-invariant discrete Burgers-vector loop-closure generator for Vesuvius Challenge `spiral-fitting` relative-winding constraints.**

`curlwind` targets **Vesuvius Challenge 2026 Open Problem #4** (*Automated Winding Constraints for `spiral-fitting`*). It runs **zero-training, CPU-only** across three input modalities (`ct+m7`, `ct+lasagna`, and `ct-only`), using **100% blind scroll centerlines** (official S3 umbilicus + affine `transform.json`, or coarse `L5` CT pyramid mask centroids when no umbilicus is published). It exports **byte-for-byte native `winding_inference_crossings` v1** stores (single- or multi-shard) directly consumable by `ScrollPrize/villa/spiral-fitting/winding_supervision.py`, plus VC3D point-collection JSON.

---

## What's New in v0.2.0

| Upgrade | Measured Real-Scroll Impact (`v0.1.0` → `v0.2.0`) |
| :--- | :--- |
| **100% zero-GT-leak blind centerlines** (`io_s3.py`) | Replaced mesh-derived centerlines on `PHerc0139` with official S3 `umbilicus` + `transform.json` (`r1`/`r2` agree within `0.8 vx`), and on `PHerc1667` with blind `L5` CT pyramid mask centroid (`4.8 vx` from mesh center). Zero ground-truth meshes touched at inference across all 4 scrolls. |
| **Peak-referenced CT Interior Ghost-Sheet Guard** (`topology.py`) | Detects coordinated multi-ray `m7`/`lasagna` dropouts where `B = 0` without chopping dark wide air gaps. Boosts **`PHerc0211` cross-modality blind agreement** (`ct+m7` vs `ct+lasagna`) **`79.99%` → `95.69%`** (+15.7 pts); lifts **`PHerc1667`** exact Δw **`98.58%` → `99.08%`** (off-by-1+: `1.06%` → **`0.71%`**); cuts **`PHerc0139 R2`** off-by-1+ **`0.90%` → `0.51%`**; lifts **`PHerc0139 R1`** (harder official-centerline window) **`45.55%` → `61.51%`** (+16.0 pts over raw, +7.5 pts over 1D spacing). |
| **Full `curlwind extract` CLI + multi-shard v1 export** | End-to-end streaming extraction (`--ct`, `--m7`/`--lasagna`, `--umbilicus`+`--transform` or `--pyramid-l5`, `--max-rays-per-shard`) outputting verified `winding_inference_crossings` v1 + `pcls.json` + `summary.json`. |

---

## Core Idea: Discrete Winding Curl + CT Ghost-Sheet Guard

1. **Multi-cue polar extraction**: Resamples CT plus optional `m7` surface probability or `lasagna` v2 (`cos`, `grad_mag`, `nx`, `ny`) around a blind centerline, estimates local tangent slopes via isotropic coherence-weighted TLS minor eigenvectors (blended with `lasagna` normals when present), and extracts sub-voxel parabolic sheet crossings.
2. **Order-preserving monotone DP tangential matching**: Matches crossings across adjacent $\theta$ and $z$ rays via exact 1D Needleman–Wunsch alignment with midpoint-slope prediction and ridge-bridge continuity checks.
3. **1-step, multi-step, and 3D corner Burgers vectors**: For every elementary radial edge $e = (z, \theta, k \to k+1)$, follows matched chains along $\pm\theta$ ($W_\theta=3$) and $\pm z$ ($W_z=2$). Whenever both chains land at $(j_1, j_2)$:
   $$B = (j_2 - j_1) - 1$$
   - $B = 0$: **curl-free closed plaquette** — preserves clean wide physical air gaps (e.g., 40–55 vx gaps on `PHerc1667`).
   - $B \neq 0$: **topological dislocation** (missed sheet / merger / split-sheet peak), vetoed immediately (`conf = 0.05`).
4. **Peak-referenced CT interior ghost-sheet guard**: When an edge spans `≥ 1.15 × d_rad`, checks its interior `[r_k + m, r_{k+1} - m]` for a **tangentially persistent, papyrus-bright CT ridge** (`ct_z ≥ 1.05`, `ct_s ≥ 0.90 × median(CT at peaks)`) where the primary predictor dropped (`≤ 0.25`). Dark wide air voids stay uncut while coordinated multi-ray `m7` dropouts are flagged cleanly.

![Discrete Burgers-Vector Loop Closure & CT Ghost Guard on Real PHerc0139 R1](docs/figures/fig1_burgers_loop_closure.png)

---

## Real-Scroll Benchmarks (v0.2.0 — 100% Blind Centerlines Across All 4 Scrolls)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json) (`τ = 0.75`). **Zero ground-truth meshes are read during inference or centerline estimation on any scroll.**

### 1. Pairwise Relative-Winding Accuracy vs Baselines (`τ = 0.75`)

| Region (Modality, Blind Centerline) | Method | Pairs | Exact Int Δw % ↑ | \|err\| < 0.5 % ↑ | Off-by-1+ % ↓ | MAE (wraps) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** (`ct+m7`, official affine umb) | `raw_1d_peaks` | 24,157 | 93.42% | 92.61% | 3.51% | 0.1991 |
| | `spacing_gate_1d` | 12,009 | 94.62% | 95.19% | 2.23% | 0.1556 |
| | `topology_only` (no CT ghost) | 22,380 | 95.90% | 95.21% | 0.93% | 0.1719 |
| | `drop_whole_ray` | 245 | 95.10% | 93.88% | 1.22% | 0.1872 |
| | **`curlwind v0.2.0`** | **13,790** | **96.71%** | **96.82%** | **0.51%** | **0.1517** |
| **PHerc0139 R2 pinch** (`ct-only`, official affine umb) | `raw_1d_peaks` | — | 53.93% | — | — | — |
| | **`curlwind v0.2.0`** | **8,598** | **64.13%** | — | — | — |
| **PHerc0139 R1 comp.** (`ct+m7`, official affine umb)* | `raw_1d_peaks` | 14,054 | 45.55% | 42.70% | 48.19% | 0.6552 |
| | `spacing_gate_1d` | 9,574 | 53.99% | 50.30% | 40.14% | 0.5879 |
| | `topology_only` (no CT ghost) | 12,401 | 45.95% | 43.00% | 47.21% | 0.6414 |
| | `drop_whole_ray` | 350 | 40.67% | 36.86% | 51.43% | 0.7277 |
| | **`curlwind v0.2.0`** | **7,645** | **61.51%** | **58.67%** | **32.67%** | **0.5005** |
| **PHerc0139 R1 comp.** (`ct-only`, official affine umb) | `raw_1d_peaks` | 14,469 | 62.71% | 62.71% | 21.86% | 0.4727 |
| | `spacing_gate_1d` | 10,453 | 64.15% | 64.20% | 21.32% | 0.4566 |
| | `topology_only` | 5,473 | 74.92% | 74.95% | 12.13% | 0.3586 |
| | **`curlwind v0.2.0`** | **5,029** | **75.51%** | **75.62%** | **12.01%** | **0.3540** |
| **PHerc1667 L2** (`ct+lasagna`, 0 `m7`, blind `L5` CT umb) | `grad_mag_integral` (legacy) | 23,806 | — | 26.26% | 59.01% | 1.1566 |
| | `raw_1d_peaks` | 23,806 | 90.09% | 89.92% | 8.82% | 0.2003 |
| | `spacing_gate_1d` | 6,965 | 98.45% | 98.16% | 1.02% | 0.1230 |
| | `topology_only` (no CT ghost) | 17,874 | 98.68% | 98.57% | 1.01% | 0.1229 |
| | `drop_whole_ray` | 6,786 | 99.38% | 99.32% | 0.59% | 0.1149 |
| | **`curlwind v0.2.0`** | **15,004** | **99.08%** | **98.97%** | **0.71%** | **0.1204** |

*\*Why `PHerc0139 R1` raw accuracy is lower than `v0.1.0`: under the true official affine umbilicus (`r=[595, 810]`), all 6 compressed wraps (`w025–w030`, 14,054 pairs — 3.2× more than `v0.1.0`'s cropped window) fall inside evaluation, revealing frequent `m7` sheet mergers (e.g., `4.2 vx` gap). `curlwind v0.2.0` lifts this much harder window by **+16.0 pts** over raw and **+7.5 pts** over 1D spacing.*

### 2. Blind Defect Detection (No Ground Truth)

| Region | Bad-Edge Rate | 1D Spacing AUROC | Pure Burgers AUROC | `curlwind v0.2.0` AUROC | Combined Flag Precision / Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PHerc0139 R2 pinch` (`ct+m7`) | 4.21% | 0.4864 | **0.7161** | 0.5898 | 8.15% / 34.08%* |
| `PHerc0139 R1 comp.` (`ct+m7`) | 32.95% | 0.5474 | 0.5103 | **0.6752** | **69.12%** / 47.42% |
| `PHerc0139 R1 comp.` (`ct-only`) | 27.50% | 0.5180 | 0.6350 | 0.6328 | 45.47% / 39.00% |
| `PHerc1667 L2` (`ct+lasagna`) | 4.84% | 0.7648 | 0.8606 | **0.8771** | 29.62% / **58.01%** |

*\*Note: `CT ghost-sheet guard` is deliberately conservative on dense regions — on `R2` it flags extra bright inter-wrap CT ridges (lowering combined flag precision to 8.15% vs pure Burgers `|B|>0`'s 86.6% in `v0.1.0`), trading some coverage (22,380 → 13,790 pairs) to cut `off-by-1+` nearly in half (`0.93%` → `0.51%`). Pass `enable_ct_ghost_guard=False` when maximum recall on clean regions is preferred.*

![PHerc0139 Quantitative Ablations](docs/figures/fig2_pherc0139_benchmarks.png)

![PHerc1667 Zero-Curl Air-Gap Preservation](docs/figures/fig3_pherc1667_lasagna.png)

### 3. End-to-End Downstream Global Winding-Field Fit (`spiral-fitting` Huber Loss, `δ = 0.25`)

| Region | Method | MAE (wraps) ↓ | \|err\| ≤ 0.25 ↑ | \|err\| ≤ 0.50 ↑ |
| :--- | :--- | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** | `raw_1d_radial_only` | 0.8672 | 18.7% | 36.0% |
| | `raw_1d_plus_raw_same` | 0.3241 | 51.3% | 75.5% |
| | `spacing_gate_1d_plus_raw_same` | **0.2381** | **62.7%** | **89.0%** |
| | `curlwind_full` | 0.2535 | 56.6% | 86.9% |
| **PHerc0139 R1 comp.** | `raw_1d_radial_only` | 0.8565 | 18.4% | 36.2% |
| | `raw_1d_plus_raw_same` | 0.4492 | 22.4% | 57.2% |
| | `spacing_gate_1d_plus_raw_same` | 0.4712 | 22.1% | 54.7% |
| | **`curlwind_full`** | **0.4173** | **25.0%** | **61.7%** |
| **PHerc1667 L2 (`ct+lasagna`)** | `raw_1d_radial_only` | 1.3026 | 9.7% | 21.9% |
| | `raw_1d_plus_raw_same` | 0.1593 | 79.4% | **95.0%** |
| | `spacing_gate_1d_plus_raw_same` | 0.3098 | 41.7% | 85.6% |
| | **`curlwind_full`** | **0.1549** | **80.8%** | 94.9% |

![Downstream Global Winding-Field Fit](docs/figures/fig4_downstream_winding_fit.png)

### 4. Cross-Scroll Generalization (`PHerc0211` & Blind `PHerc0332`)

- **`PHerc0211` (First Letters, 9.362 µm, 3 modalities on the same slab)**: zero-curl edge rate = **98.89%** (`ct+m7`, 5,581 crossings), **97.49%** (`ct+lasagna`, 6,238 crossings), **73.17%** (`ct-only`, 5,579 crossings). Blind cross-modality agreement jumped from `79.99%` (`v0.1.0`) to **`95.69%`** (11,114 / 11,615 shared pairs)!
- **`PHerc0332` (2.399 µm L2, unannotated blind scroll, `ct+m7`)**: 3,373 certified rays, 12,832 crossings, **88.50% zero-curl**, **536.8 rays/s** on CPU, native `winding_inference_crossings` v1 store verified (`valid: True`, `num_inward_rays: 0`).

![Cross-Scroll Generalization: PHerc0211 & PHerc0332](docs/figures/fig5_generalization_pherc0211_0332.png)

---

## Quickstart & CLI

```bash
pip install -e ".[dev]"
pytest -v                       # 12/12 unit + contract tests

# End-to-end streaming extraction from S3 -> verified villa store + VC3D pcls.json
curlwind extract \
  --ct PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2 \
  --lasagna PHerc1667/representations/predictions/lasagna/20251217075048-lasagna-20260419180421-L2/PHerc1667-20251217075048-lasagna-20260724.lasagna.json \
  --pyramid-l5 PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/5 \
  --z0 3984 --z1 4018 --dz 2 --theta0 1.39 --theta1 1.74 --dtheta 0.0055 \
  --r0 860 --r1 1185 --coord-scale 4.0 --max-rays-per-shard 1000 \
  --out outputs/my_pherc1667

# Verify any exported winding_inference_crossings v1 store
curlwind verify outputs/my_pherc1667/crossings_store
```

Drop directly into `ScrollPrize/villa/spiral-fitting/fit_spiral.py`:

```json
{
  "dense_spacing_mode": "winding_model",
  "winding_inference": "/path/to/outputs/my_pherc1667/crossings_store"
}
```

---

## Honest Limitations

- **CT ghost-sheet guard precision vs recall**: On `PHerc0139 R2` (clean region), the CT ghost guard flags bright non-recto debris/lumen ridges as potential dropouts (cutting `R2` combined flag precision vs pure Burgers, and letting `spacing_gate_1d_plus_raw_same` slightly edge `curlwind_full` on `R2` downstream fit: MAE `0.2381` vs `0.2535`). Set `enable_ct_ghost_guard=False` if maximizing clean-region coverage over catastrophic-error protection.
- **Severe `m7` sheet mergers in `PHerc0139 R1`**: Under the true official umbilicus window (14,054 pairs), `curlwind` improves exact Δw from `45.55%` → `61.51%`, but `32.67%` off-by-1+ errors remain because tight `4–6 vx` mergers fuse two wraps into a single peak with no interior CT trough left to detect.
- **Local slabs & CPU surrogate fit**: Benchmarks evaluate representative slabs across 4 scrolls (not full 20,000+ slice whole-scroll volumes); `winding_inference_crossings` v1 compatibility is verified byte-for-byte against `winding_supervision.py` and a CPU Huber surrogate, not yet inside a full GPU `fit_spiral.py` PyTorch/Triton run.

## License

MIT License © 2026 Lishishui.
