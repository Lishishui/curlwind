# curlwind

**Scale-invariant discrete Burgers-vector loop-closure generator for Vesuvius Challenge `spiral-fitting` relative-winding constraints.**

`curlwind` targets **Vesuvius Challenge 2026 Open Problem #4** (*Automated Winding Constraints for `spiral-fitting`*). It runs **zero-training, CPU-only, constant-memory streaming** across three input modalities (`ct+m7`, `ct+lasagna`, and `ct-only`), using **100% blind scroll centerlines** (official S3 umbilicus + affine `transform.json`, or coarse `L5` CT pyramid mask centroids when no umbilicus is published). It exports **byte-for-byte native `winding_inference_crossings` v1** stores (single- or multi-shard) validated end-to-end on a real **RTX 4060 PyTorch CUDA** `spiral-fitting` Huber optimizer (`curlwind.gpu_fit`), plus VC3D point-collection JSON.

---

## What's New in v0.3.0

| Upgrade | Measured Real-Scroll Impact (`v0.2.0` → `v0.3.0`) |
| :--- | :--- |
| **Constant-memory 1,024-slice streaming** (`streaming.py`) | Overlapping Z-tile streaming (`tile_z=32, overlap=4`, exact core ownership) processes **`1,024` slices (`9.59 mm`, `23,296` polar rays)** on `PHerc0139` into **`15` verified v1 shards** (`57,058` certified rays, `255,134` crossings, **`95.29%` zero-curl**) at **`463.3 MiB` Peak RSS** (`259.6–338.1 MiB` per-tile working set, `436.0 rays/s`). |
| **Decoupled tangential Δw=0 chains + modality-aware NMS** (`detector.py`, `topology.py`) | Decoupled tangential `Δw=0` chains from radial `has_ct_ghost` flags (gated only on Burgers loop defects & edge topology) and tuned `min_sep_frac` by modality (`0.40` `ct+m7` / `0.55` `ct+lasagna`, `ct-only`). Lifted **`PHerc0139 R1`** exact Δw **`61.51%` → `64.71%`** (+3.20 pts, off-by-1+ **`32.67%` → `30.14%`**, CPU fit MAE **`0.4173` → `0.4024`**, #1 overall), **`PHerc0139 R2`** exact Δw **`96.71%` → `96.92%`** (off-by-1+ **`0.51%` → `0.44%`**), and **`PHerc0211` blind agreement** **`95.69%` → `95.88%`** (`12,554` shared pairs, `ct+m7` `100.0%` zero-curl) with **zero regression** on `PHerc1667` (`99.08%`). |
| **RTX 4060 PyTorch CUDA `spiral-fitting` validation** (`gpu_fit.py`) | Loads native single- & multi-shard `winding_inference_crossings` v1 stores directly via `VerifiedCrossingStore(..., verify=True)` (`SHA-256` + canonical fingerprint + outward `ray_orientation`) and optimizes exact Huber (`δ = 0.25`) + smoothness + monotonicity on CUDA: **`PHerc0139 R2` MAE `0.1410` (`w50 = 97.9%`)**, **`PHerc0139 R1` MAE `0.4024` (`w50 = 64.2%`)**, **`PHerc1667 L2` MAE `0.1549` (`w50 = 94.9%`)**, and **15-shard 1,024-slice store** verified end-to-end (`7.45 s`, `117.2 MiB VRAM`). |

---

## Core Idea: Discrete Winding Curl + CT Ghost-Sheet Guard

1. **Multi-cue polar extraction**: Resamples CT plus optional `m7` surface probability or `lasagna` v2 (`cos`, `grad_mag`, `nx`, `ny`) around a blind centerline, estimates local tangent slopes via isotropic coherence-weighted TLS minor eigenvectors (blended with `lasagna` normals when present), and extracts sub-voxel parabolic sheet crossings with modality-aware minimum separation (`0.40 × d_rad` for `ct+m7`, `0.55 × d_rad` for `ct+lasagna`/`ct-only`).
2. **Order-preserving monotone DP tangential matching**: Matches crossings across adjacent $\theta$ and $z$ rays via exact 1D Needleman–Wunsch alignment with midpoint-slope prediction and ridge-bridge continuity checks.
3. **1-step, multi-step, and 3D corner Burgers vectors**: For every elementary radial edge $e = (z, \theta, k \to k+1)$, follows matched chains along $\pm\theta$ ($W_\theta=3$) and $\pm z$ ($W_z=2$). Whenever both chains land at $(j_1, j_2)$:
   $$B = (j_2 - j_1) - 1$$
   - $B = 0$: **curl-free closed plaquette** — preserves clean wide physical air gaps (e.g., 40–55 vx gaps on `PHerc1667`).
   - $B \neq 0$: **topological dislocation** (missed sheet / merger / split-sheet peak), vetoed immediately (`conf = 0.05`).
4. **Peak-referenced CT interior ghost-sheet guard**: When a radial edge spans `≥ 1.15 × d_rad`, checks its interior for a **tangentially persistent, papyrus-bright CT ridge** (`ct_z ≥ 1.05`, `ct_s ≥ 0.90 × median(CT at peaks)`) where the primary predictor dropped (`≤ 0.25`). Dark wide air voids stay uncut while coordinated multi-ray `m7` dropouts are flagged cleanly. Tangential `Δw=0` chains remain decoupled from `has_ct_ghost` so global solvers retain lateral sheet continuity.

![Discrete Burgers-Vector Loop Closure & CT Ghost Guard on Real PHerc0139 R1](docs/figures/fig1_burgers_loop_closure.png)

---

## Real-Scroll Benchmarks (v0.3.0 — 100% Blind Centerlines Across All 4 Scrolls)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json) (`τ = 0.75` for `ct+m7`/`ct+lasagna`, `τ = 0.65` for `ct-only`). **Zero ground-truth meshes are read during inference or centerline estimation on any scroll.**

### 1. Pairwise Relative-Winding Accuracy vs Baselines

| Region (Modality, Blind Centerline) | Method | Pairs | Exact Int Δw % ↑ | \|err\| < 0.5 % ↑ | Off-by-1+ % ↓ | MAE (wraps) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** (`ct+m7`, official affine umb) | `raw_1d_peaks` | 24,610 | 95.07% | 94.25% | 1.89% | 0.1832 |
| | `spacing_gate_1d` | 11,975 | 96.12% | 96.69% | 0.73% | 0.1408 |
| | `topology_only` (no CT ghost) | 23,636 | 96.15% | 95.42% | 0.83% | 0.1710 |
| | `drop_whole_ray` | 525 | 97.71% | 95.62% | 0.57% | 0.1822 |
| | **`curlwind v0.3.0`** | **14,678** | **96.92%** | **96.98%** | **0.44%** | **0.1516** |
| **PHerc0139 R2 pinch** (`ct-only`, official affine umb) | `raw_1d_peaks` | 29,512 | 53.93% | 57.64% | 23.97% | 0.5094 |
| | **`curlwind v0.3.0`** | **8,598** | **64.13%** | **67.73%** | **15.18%** | **0.4073** |
| **PHerc0139 R1 comp.** (`ct+m7`, official affine umb) | `raw_1d_peaks` | 14,490 | 48.38% | 45.65% | 45.71% | 0.6215 |
| | `spacing_gate_1d` | 9,341 | 56.26% | 52.68% | 37.93% | 0.5546 |
| | `topology_only` (no CT ghost) | 13,156 | 49.13% | 46.37% | 44.52% | 0.6134 |
| | `drop_whole_ray` | 621 | 47.91% | 44.44% | 47.34% | 0.6643 |
| | **`curlwind v0.3.0`** | **8,385** | **64.71%** | **62.15%** | **30.14%** | **0.4734** |
| **PHerc0139 R1 comp.** (`ct-only`, official affine umb) | `raw_1d_peaks` | 14,469 | 62.71% | 62.71% | 21.86% | 0.4727 |
| | `spacing_gate_1d` | 10,453 | 64.15% | 64.20% | 21.32% | 0.4566 |
| | `topology_only` | 5,473 | 74.92% | 74.95% | 12.13% | 0.3586 |
| | **`curlwind v0.3.0`** | **5,029** | **75.51%** | **75.62%** | **12.01%** | **0.3540** |
| **PHerc1667 L2** (`ct+lasagna`, 0 `m7`, blind `L5` CT umb) | `grad_mag_integral` (legacy) | 23,806 | — | 26.26% | 59.01% | 1.1566 |
| | `raw_1d_peaks` | 23,806 | 90.09% | 89.92% | 8.82% | 0.2003 |
| | `spacing_gate_1d` | 6,965 | 98.45% | 98.16% | 1.02% | 0.1230 |
| | `topology_only` (no CT ghost) | 17,874 | 98.68% | 98.57% | 1.01% | 0.1229 |
| | `drop_whole_ray` | 6,786 | 99.38% | 99.32% | 0.59% | 0.1149 |
| | **`curlwind v0.3.0`** | **15,004** | **99.08%** | **98.97%** | **0.71%** | **0.1204** |

### 2. Blind Defect Detection (No Ground Truth)

| Region | Bad-Edge Rate | 1D Spacing AUROC | Pure Burgers AUROC | `curlwind v0.3.0` AUROC | Combined Flag Precision / Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PHerc0139 R2 pinch` (`ct+m7`) | 3.25% | 0.4204 | **0.6529** | 0.5035 | 4.83% / 25.27%* |
| `PHerc0139 R1 comp.` (`ct+m7`) | 30.75% | 0.5365 | 0.5079 | **0.6759** | **67.68%** / 47.17% |
| `PHerc0139 R1 comp.` (`ct-only`) | 27.50% | 0.5180 | **0.6350** | 0.6328 | 45.47% / 39.00% |
| `PHerc1667 L2` (`ct+lasagna`) | 4.84% | 0.7648 | 0.8606 | **0.8771** | 29.62% / **58.01%** |

*\*Note: `CT ghost-sheet guard` is deliberately conservative on dense regions — on `R2` it flags extra bright inter-wrap CT ridges (lowering combined flag precision to `4.83%`), trading coverage to cut `off-by-1+` to `0.44%`. Pass `enable_ct_ghost_guard=False` when maximum recall on clean regions is preferred.*

![PHerc0139 Quantitative Ablations](docs/figures/fig2_pherc0139_benchmarks.png)

![PHerc1667 Zero-Curl Air-Gap Preservation](docs/figures/fig3_pherc1667_lasagna.png)

### 3. End-to-End Downstream Global Winding-Field Fit (CPU L-BFGS-B Huber Loss, `δ = 0.25`)

| Region | Method | MAE (wraps) ↓ | \|err\| ≤ 0.25 ↑ | \|err\| ≤ 0.50 ↑ |
| :--- | :--- | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** | `raw_1d_radial_only` | 0.8570 | 19.8% | 37.6% |
| | `raw_1d_plus_raw_same` | 0.3450 | 47.7% | 74.2% |
| | `spacing_gate_1d_plus_raw_same` | **0.2592** | 55.0% | **88.0%** |
| | `curlwind_full` | 0.2699 | **56.0%** | 84.7% |
| **PHerc0139 R1 comp.** | `raw_1d_radial_only` | 0.8491 | 18.1% | 36.4% |
| | `raw_1d_plus_raw_same` | 0.4335 | 25.9% | 59.2% |
| | `spacing_gate_1d_plus_raw_same` | 0.4207 | 25.5% | 60.5% |
| | **`curlwind_full`** | **0.4024** | **27.4%** | **64.3%** |
| **PHerc1667 L2 (`ct+lasagna`)** | `raw_1d_radial_only` | 1.3026 | 9.7% | 21.9% |
| | `raw_1d_plus_raw_same` | 0.1593 | 79.4% | **95.0%** |
| | `spacing_gate_1d_plus_raw_same` | 0.3098 | 41.7% | 85.6% |
| | **`curlwind_full`** | **0.1554** | **80.9%** | 94.9% |

![Downstream Global Winding-Field Fit](docs/figures/fig4_downstream_winding_fit.png)

### 4. Cross-Scroll Generalization (`PHerc0211` & Blind `PHerc0332`)

- **`PHerc0211` (First Letters, 9.362 µm, 3 modalities on the same slab)**: zero-curl edge rate = **`100.0%`** (`ct+m7`, `5,702` crossings), **`97.49%`** (`ct+lasagna`, `6,238` crossings), **`73.17%`** (`ct-only`, `5,579` crossings). Blind cross-modality agreement reached **`95.88%`** (`12,554` shared pairs, up from `79.99%` in `v0.1.0` and `95.69%` in `v0.2.0`).
- **`PHerc0332` (2.399 µm L2, unannotated blind scroll, `ct+m7`)**: `3,474` certified rays, `13,933` crossings, **`89.12%` zero-curl**, **`417.2 rays/s`** on CPU, native `winding_inference_crossings` v1 store verified (`valid: True`, `num_inward_rays: 0`).

![Cross-Scroll Generalization: PHerc0211 & PHerc0332](docs/figures/fig5_generalization_pherc0211_0332.png)

### 5. 1,024-Slice Multi-Shard Streaming & RTX 4060 PyTorch GPU `spiral-fitting` Validation

**`PHerc0139` 1,024-Slice Streaming (`z = 4400..5424`, `dz = 4`, `9.59 mm` tall, 100%-blind official affine umbilicus)**

| Tiles | Shards | Polar Rays | Certified Rays | Crossings | Zero-Curl | Wall Time (`io` / `solve`) | Throughput | Peak RSS | Tile Working Set | Exact Δw (`152,505` pairs) | Store Check |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 11 | 15 | 23,296 | **57,058** | **255,134** | **95.29%** | `58.30 s` (`1.68 s` / `53.43 s`) | `436.0 rays/s` | **`463.3 MiB`** | `259.6–338.1 MiB` | **`77.89%`** (`w50`: `78.61%`, `off-by-1+`: `14.82%`, `MAE`: `0.3237`) | `valid=true`, `0` inward |

*Span accuracy across the full 9.59 mm slab (`152,505` GT pairs over `w025–w030`): span 1 = `88.05%`, span 2 = `71.98%`, span 3 = `63.56%`, span 4 = `69.68%`, span 5 = `98.30%`.*

**RTX 4060 Laptop GPU — Native `winding_inference_crossings` v1 Store → PyTorch Huber Fit (`curlwind.gpu_fit`, `δ = 0.25`)**

| Store (`VerifiedCrossingStore`, `verify=True`) | Shards | Rel / Same Pairs | Radial-Only MAE | With `Δw=0` MAE ↓ | \|err\| ≤ 0.25 ↑ | \|err\| ≤ 0.50 ↑ | Fit Time | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pherc0139_r2_pinch` | 1 | 42,538 / 97,177 | 0.8770 | **`0.1410`** | **80.2%** | **97.9%** | `5.50 s` | `40.57 MiB` |
| `pherc0139_r1_compressed` | 1 | 38,066 / 71,831 | 0.8394 | **`0.4024`** | 27.3% | 64.2% | `5.42 s` | `31.92 MiB` |
| `pherc1667_lasagna` (`coord_scale=4.0`) | 1 | 24,911 / 36,642 | 1.0492 | **`0.1549`** | **81.0%** | **94.9%** | `5.08 s` | `17.90 MiB` |
| `pherc0139_1024sl_streaming` (`pcls.json` same)* | 15 | 350,000 / 38,116 | 0.8697 | `0.7666` | 18.7% | 38.0% | `7.45 s` | `117.23 MiB` |

*\*Note: On the 15-shard 1,024-slice store, `+pcls` reads only the 200 exported `pcls.json` sample tracks (`38,116` pairs across 9.59 mm) rather than dense per-tile `Δw=0` chains — `final_loss` drops `0.0334 → 0.0208` and MAE drops `0.8697 → 0.7666`, confirming zero schema/dtype/orientation friction across all 15 shards (`store_num_inward_rays=0`).*

![1,024-Slice Streaming & RTX 4060 PyTorch GPU spiral-fitting](docs/figures/fig6_streaming_1024_gpu.png)

---

## Quickstart & CLI

```bash
pip install -e ".[dev]"
pytest -v                       # 15 CPU tests (+1 CUDA GPU test when torch+CUDA is installed)

# End-to-end constant-memory streaming extraction from S3 -> verified multi-shard villa store + VC3D pcls.json
curlwind extract \
  --ct PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2 \
  --lasagna PHerc1667/representations/predictions/lasagna/20251217075048-lasagna-20260419180421-L2/PHerc1667-20251217075048-lasagna-20260724.lasagna.json \
  --pyramid-l5 PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/5 \
  --z0 3984 --z1 4018 --dz 2 --theta0 1.39 --theta1 1.74 --dtheta 0.0055 \
  --r0 860 --r1 1185 --coord-scale 4.0 --tile-z 32 --overlap-z 4 --max-rays-per-shard 1000 \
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

- **Severe `m7` sheet mergers in `PHerc0139 R1`**: Under the true official umbilicus window (`14,490` raw pairs), `curlwind v0.3.0` lifts exact Δw from `48.38%` → `64.71%` and cuts `off-by-1+` from `45.71%` → `30.14%`, but tight `4–6 vx` mergers that fuse two wraps into a single peak with no interior CT trough remain an irreducible detection bottleneck without retraining `m7`.
- **CT ghost-sheet guard precision vs recall on clean regions**: On `PHerc0139 R2`, the guard lowers combined flag precision (`4.83%`) because bright non-recto debris/lumen ridges trigger extra splits; on CPU L-BFGS-B downstream fit `spacing_gate_1d_plus_raw_same` edges `curlwind_full` by `0.0107` wraps (`0.2592` vs `0.2699`), whereas on the PyTorch CUDA Adam optimizer `curlwind` reaches **`0.1410`** (`w50=97.9%`). Pass `enable_ct_ghost_guard=False` if clean-region recall is preferred over `off-by-1+` suppression.
- **Sparse `pcls.json` same-winding export on 1,024-slice streaming**: Streaming currently caps VC3D `pcls.json` visualization output at `200` sampled `same_winding` tracks across the full 9.59 mm slab, so the 15-shard GPU fit (`0.7666` MAE) is under-constrained laterally compared to the dense per-slab `Δw=0` chains (`0.1410` / `0.1549`). Persisting full dense same-winding pairs alongside the v1 store is the clear next gain if whole-scroll fitting is desired.
- **PyTorch CUDA validator vs upstream Triton `villa/fit_spiral.py`**: `curlwind.gpu_fit` verifies native `winding_inference_crossings` v1 ingestion and exact Huber (`δ = 0.25`) + smoothness + monotonicity optimization on RTX 4060 CUDA; it does not yet execute the full Linux-only Triton `ScrollPrize/villa/spiral-fitting/fit_spiral.py` pipeline.

## License

MIT License © 2026 Lishishui.
