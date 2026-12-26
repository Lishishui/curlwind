# curlwind

**Scale-invariant discrete Burgers-vector loop-closure generator for Vesuvius Challenge `spiral-fitting` relative-winding constraints.**

`curlwind` targets **Vesuvius Challenge 2026 Open Problem #4** (*Automated Winding Constraints for `spiral-fitting`*). It runs **zero-training, CPU-only, constant-memory streaming** across three input modalities (`ct+m7`, `ct+lasagna`, and `ct-only`), using **100% blind scroll centerlines** (official S3 umbilicus + affine `transform.json`, or coarse `L5` CT pyramid mask centroids when no umbilicus is published). It exports **byte-for-byte native `winding_inference_crossings` v1** stores (verified unmodified by `ScrollPrize/villa/spiral-fitting/winding_supervision.py::WindingInferenceStore`), **VC3D `PointCollections.cpp` v1 JSON** (`vc_pointcollections_json_version: "1"` + RFC-4122 UUIDs), and **tile-bridged dense `Δw=0` same-winding pairs** (`same_winding_pairs.npz`), validated on a real **RTX 4060 PyTorch CUDA** optimizer in both `all_pairs` and official `villa_split` (`[3, 15]` + `Δw=1`, `huber_delta=0.5`) modes.

---

## What's New in v0.5.0 (Scroll 1 Head-to-Head vs 7-GPU Neural & Official `villa` RK4 Fit)

`v0.5.0` adds a **5th real scroll benchmark (`PHercParis4` / Scroll 1)** comparing zero-training CPU `curlwind` directly against **Vesuvius Challenge's own 7-GPU neural `winding_inference/` store (`77.8 GPU-hr` + `4,610`-patch seed)**, runs inside the **unmodified official `ScrollPrize/villa` (`54e1f07`) diffeomorphic RK4 `SpiralAndTransform`** on RTX 4060 CUDA (`FIT_SPIRAL_TRITON=0`), adds blind harmonic-debiased **`spiral_outward_sense` (`CW`/`ACW`)** estimation, and adds a **direct-to-polar coarse `lasagna` sampler** (`sample_lasagna_to_polar`, ~`90×` less RAM than dense Cartesian upsampling).

### 1. `PHercParis4` (Scroll 1, `z=[15308, 15564)`, `r=[150, 1550]`): Head-to-Head vs Official 7-GPU Neural Store

All stores are scored identically (`tol_perp=12 vx`, `tol_z=12 vx`) on **2,281 human-annotated `relative_windings.json` pairs** (`145` GT points, `max Δw = 50`).

| Method | GT Pairs Covered ↑ | Exact Int Δw % ↑ | ±1 Wrap % ↑ | MAE (wraps) ↓ | Scale Ratio (`Δw_pred/Δw_gt`) | `villa [3,15]` Coverage | Compute Cost & Bootstrap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Official 7-GPU Neural** (`winding_model_3d_large_11`) | 101 / 2,281 (4.4%) | **95.0%** | **100.0%** | **0.188** | 0.964 | 28 / 1,046 (2.7%) | **77.8 GPU-hr** (`7×` GPUs) + `4,610`-patch checkpoint |
| **`curlwind v0.5.0` (`ct+lasagna`)** | **598 / 2,281 (26.2%, `5.9×`)** | 82.9% | **100.0%** | 0.274 | **0.996** | **401 / 1,046 (38.3%, `14.3×`)** | **248 s CPU**, 0 patches, 0 training (94.2% zero-curl) |
| **`curlwind v0.5.0` (`ct+m7`)** | 356 / 2,281 (15.6%) | 74.7% | **100.0%** | 0.324 | 0.993 | 221 / 1,046 (21.1%) | **254 s CPU**, 0 patches, 0 training (97.8% zero-curl) |
| **`curlwind v0.5.0` (`ct-only`)** | 166 / 2,281 (7.3%) | 62.7% | 98.8% | 0.475 | 0.902 | 58 / 1,046 (5.5%) | **309 s CPU**, pure CT only (84.8% zero-curl) |
| **`lasagna grad_mag` line integral** | 2,281 / 2,281 (100%) | 11.0% | 25.8% | 3.965 | **1.251** | — | PR #3100 failure mode (+25.1% overcount bias) |

![PHercParis4 Scroll 1 Head-to-Head vs Official 7-GPU Neural Store](docs/figures/fig7_phercparis4_vs_neural.png)

### 2. Unmodified Official `ScrollPrize/villa` (`54e1f07`) Diffeomorphic RK4 `SpiralAndTransform` (RTX 4060 CUDA)

Every method shares identical unmodified `SpiralAndTransform(flow_integration_solver='rk4', steps=3)`, `iter_lasagna_losses(backend='dense')` normals, `get_symmetric_dirichlet_loss`, seed `42`, and matched `Adam` hyperparameters (`dr` lr=`2e-3`, others `2e-4`, `800` steps, `FIT_SPIRAL_TRITON=0`).

- **`PHercParis4` (Scroll 1)** — wrong default `dr_init = 16.0` vs human GT median `26.33 vx`, evaluated on **2,281 held-out GT pairs**:
  - `grad_mag_dense` (PR #3100 mode): `dr=16.38` (stuck), GT **`MAE = 8.194`**, scale ratio **`1.531`**, exact `5.3%`, `sym=0.152` (`51.1 s`)
  - Official 7-GPU Neural store: `dr=16.71`, GT `MAE = 5.203`, scale ratio `1.329`, exact `14.2%`, `sym=0.163` (`61.7 s`)
  - **`curlwind v0.5.0`**: **`dr=19.66`**, GT **`MAE = 2.347`** (**`3.49×`** better than `grad_mag`, **`2.22×`** faster/lower error than 7-GPU neural in 800 steps), scale ratio **`1.117`**, exact **`24.8%`**, `sym=0.160` (`61.0 s`)
- **`PHerc0211` (First Letters 2026 — NO official neural store exists!)** — wrong `dr_init = 14.0`, blind zero-patch fit, evaluated on held-out official `crop1711`:
  - `grad_mag_dense`: `dr=14.49`, `crop1711` single-sheet spread **`σ = 6.049` / `IQR = 6.646` wraps**, `mesh_MAE = 153.65 vx`, `ink_9um r = 0.099` (`49.0 s`)
  - **`curlwind v0.5.0`**: **`dr=16.82`**, `crop1711` single-sheet spread **`σ = 4.154` (`-31.3%`) / `IQR = 4.425` (`-33.4%`) wraps**, `mesh_MAE = 146.70 vx`, `ink_9um r = 0.026` (`58.6 s`)

![Unmodified Official ScrollPrize/villa RK4 SpiralAndTransform on RTX 4060 CUDA](docs/figures/fig8_official_villa_rk4.png)

### 3. Honest Limitations & Scope Notes (`v0.5.0`)

- **Blind zero-patch `PHerc0211` `ink_9um` renders**: The `crop1711` mesh fidelity gate achieves `r = 0.757` against official `ink_9um` letters, but neither blind zero-patch 800-step RK4 fit lands on the single-micron wrap (`mesh_MAE = 147–154 vx`, `r = 0.026–0.099`). `curlwind` fixes winding *spacing* and tightens single-sheet constancy (`-31.3%`), not the global radial-crush phase offset that requires patch anchors in full `villa` runs.
- **Blind `spiral_outward_sense` (`CW`/`ACW`)**: Harmonic-debiased WLS matches official `ScrollPrize/villa` sign convention exactly (`CW` / `ACW`, verified by round-trip unit test against `SpiralAndTransform`) and recovers `PHerc0211` cleanly (**`CW`, `z=18.0`, `93.1%` ring agreement**) and `PHercParis4 ct-only` (**`CW`, `z=3.1`**, matching the official README). Under severe radial crushing (`PHercParis4` `same_windings` `cid=93` varies `346 vx` over `176°` vs `~19 vx` pitch, an `18:1` nuisance ratio), `ct+lasagna`/`ct+m7` honestly abstain (`UNKNOWN`) rather than guessing; `PHerc0139_R2`/`PHerc0332` also abstain (`UNKNOWN`), and `PHerc1667`'s coarse blind pyramid centerline yields an unreliable saturated magnitude (`-451.89`).
- **800-step `PHercParis4` RK4 gap vs 7-GPU neural store**: Both stores used the exact same unmodified `WindingInferenceStore`, shell ROI, optimizer, and step budget. The 2.22× lower MAE of `curlwind` in 800 steps reflects its uniform ray coverage across `r=[150, 1550]` compared to the global 7-GPU store's broader radial distribution (and its `dr_per_winding=16.0` neural cache source).

---

## What's New in v0.4.0 (Official Compliance, Bugfixes & Dense Streaming `Δw=0`)

| Upgrade / Bugfix | Measured Real-Scroll & Compliance Impact (`v0.3.0` → `v0.4.0`) |
| :--- | :--- |
| **VC3D `PointCollections.cpp` v1 schema fix + validator** (`export_villa.py`) | Added required `"vc_pointcollections_json_version": "1"`, RFC-4122 collection UUIDs, `color`, `creation_time`, and explicit `"wind_a": null` on same-winding points + `validate_vc3d_point_collections()` (previously VC3D `loadFromJSON()` rejected missing version). |
| **Official `ScrollPrize/villa` verification & dual-sampler mode** (`export_villa.py`, `gpu_fit.py`) | All **5/5** exported stores load unmodified into official `ScrollPrize/villa/spiral-fitting/winding_supervision.py::WindingInferenceStore(..., "cuda", verify=True)`! Added `num_eligible_delta3_rays` reporting and `loss_mode="villa_split"` (`sample_relative(3, 15)` + `sample_adjacent()`, `huber_delta=0.5`). |
| **Tile-0 starvation fix + dense streaming `Δw=0` pairs** (`streaming.py`, `topology.py`) | Replaced Tile-0 greedy track collection with round-robin sampling across all tiles and streamed core-owned tile-bridged `Δw=0` pairs (`z_core_range`) to `same_winding_pairs.npz` (`1,239,396` raw → `500,000` saved on `1,024sl`). Slashed **`PHerc0139 1,024sl` 15-shard GPU fit MAE `0.7666 → 0.5472` (`all_pairs`) / `0.5409` (`villa_split`, `-29.4%`!)** and lifted **`w50` `38.0% → 52.7%`**, while staying at **`496.3 MiB` Peak RSS** (`588.3 rays/s`). |
| **Exact cylindrical arc slope & full-circle wrap fix** (`polar.py`, `topology.py`, `cli.py`) | Fixed `(1/r) ∂f/∂θ` arc derivative in `estimate_local_slopes` (removing `r/r_mid` radial bias), fixed full-circle `theta_wraps=True` chaining across `Nt - 1 -> 0` in `build_same_winding_pairs`, and fixed CLI streaming short-circuit + modality-aware `lasagna_cos_sign` guide selection. Lifted `PHerc1667` exact Δw **`99.08% → 99.11%`** and `PHerc0332` throughput **`417.2 → 628.6 rays/s`**. |

---

## Core Idea: Discrete Winding Curl + CT Ghost-Sheet Guard

1. **Multi-cue polar extraction**: Resamples CT plus optional `m7` surface probability or `lasagna` v2 (`cos`, `grad_mag`, `nx`, `ny`) around a blind centerline, estimates local tangent slopes via isotropic coherence-weighted TLS minor eigenvectors using exact `(1/r) ∂f/∂θ` arc derivatives (blended with `lasagna` normals when present), and extracts sub-voxel parabolic sheet crossings with modality-aware minimum separation (`0.40 × d_rad` for `ct+m7`, `0.55 × d_rad` for `ct+lasagna`/`ct-only`).
2. **Order-preserving monotone DP tangential matching**: Matches crossings across adjacent $\theta$ and $z$ rays via exact 1D Needleman–Wunsch alignment with midpoint-slope prediction and ridge-bridge continuity checks.
3. **1-step, multi-step, and 3D corner Burgers vectors**: For every elementary radial edge $e = (z, \theta, k \to k+1)$, follows matched chains along $\pm\theta$ ($W_\theta=3$) and $\pm z$ ($W_z=2$). Whenever both chains land at $(j_1, j_2)$:
   $$B = (j_2 - j_1) - 1$$
   - $B = 0$: **curl-free closed plaquette** — preserves clean wide physical air gaps (e.g., 40–55 vx gaps on `PHerc1667`).
   - $B \neq 0$: **topological dislocation** (missed sheet / merger / split-sheet peak), vetoed immediately (`conf = 0.05`).
4. **Peak-referenced CT interior ghost-sheet guard**: When a radial edge spans `≥ 1.15 × d_rad`, checks its interior for a **tangentially persistent, papyrus-bright CT ridge** (`ct_z ≥ 1.05`, `ct_s ≥ 0.90 × median(CT at peaks)`) where the primary predictor dropped (`≤ 0.25`). Dark wide air voids stay uncut while coordinated multi-ray `m7` dropouts are flagged cleanly. Tangential `Δw=0` chains remain decoupled from `has_ct_ghost` so global solvers retain lateral sheet continuity.

![Discrete Burgers-Vector Loop Closure & CT Ghost Guard on Real PHerc0139 R1](docs/figures/fig1_burgers_loop_closure.png)

---

## Real-Scroll Benchmarks (v0.4.0 — 100% Blind Centerlines Across All 4 Scrolls)

All metrics are copied verbatim from [`benchmarks/results.json`](benchmarks/results.json) (`τ = 0.75` for `ct+m7`/`ct+lasagna`, `τ = 0.65` for `ct-only`). **Zero ground-truth meshes are read during inference or centerline estimation on any scroll.**

### 1. Pairwise Relative-Winding Accuracy vs Baselines

| Region (Modality, Blind Centerline) | Method | Pairs | Exact Int Δw % ↑ | \|err\| < 0.5 % ↑ | Off-by-1+ % ↓ | MAE (wraps) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** (`ct+m7`, official affine umb) | `raw_1d_peaks` | 24,615 | 95.07% | 94.26% | 1.90% | 0.1832 |
| | `spacing_gate_1d` | 12,056 | 96.05% | 96.62% | 0.75% | 0.1413 |
| | `topology_only` (no CT ghost) | 23,641 | 96.15% | 95.43% | 0.83% | 0.1710 |
| | `drop_whole_ray` | 525 | 97.71% | 95.81% | 0.57% | 0.1827 |
| | **`curlwind v0.4.0`** | **14,720** | **96.92%** | **97.00%** | **0.44%** | **0.1517** |
| **PHerc0139 R2 pinch** (`ct-only`, official affine umb) | `raw_1d_peaks` | 29,411 | 54.18% | 57.94% | 23.76% | 0.5068 |
| | **`curlwind v0.4.0`** | **8,664** | **63.83%** | **67.45%** | **15.48%** | **0.4095** |
| **PHerc0139 R1 comp.** (`ct+m7`, official affine umb) | `raw_1d_peaks` | 14,490 | 48.38% | 45.65% | 45.71% | 0.6215 |
| | `spacing_gate_1d` | 9,341 | 56.19% | 52.63% | 37.99% | 0.5551 |
| | `topology_only` (no CT ghost) | 13,156 | 49.13% | 46.37% | 44.51% | 0.6134 |
| | `drop_whole_ray` | 621 | 47.91% | 44.44% | 47.34% | 0.6642 |
| | **`curlwind v0.4.0`** | **8,404** | **64.59%** | **62.07%** | **30.26%** | **0.4742** |
| **PHerc0139 R1 comp.** (`ct-only`, official affine umb) | `raw_1d_peaks` | 14,471 | 62.73% | 62.76% | 21.85% | 0.4723 |
| | `spacing_gate_1d` | 10,438 | 64.23% | 64.21% | 21.36% | 0.4564 |
| | `topology_only` | 5,464 | 74.81% | 74.98% | 12.19% | 0.3586 |
| | **`curlwind v0.4.0`** | **5,027** | **75.37%** | **75.55%** | **12.04%** | **0.3546** |
| **PHerc1667 L2** (`ct+lasagna`, 0 `m7`, blind `L5` CT umb) | `grad_mag_integral` (legacy) | 23,797 | — | 26.25% | 59.02% | 1.1571 |
| | `raw_1d_peaks` | 23,797 | 90.04% | 89.87% | 8.88% | 0.2007 |
| | `spacing_gate_1d` | 6,957 | 98.47% | 98.17% | 1.01% | 0.1229 |
| | `topology_only` (no CT ghost) | 17,833 | 98.67% | 98.56% | 1.01% | 0.1229 |
| | `drop_whole_ray` | 6,722 | 99.37% | 99.32% | 0.60% | 0.1149 |
| | **`curlwind v0.4.0`** | **14,949** | **99.11%** | **99.00%** | **0.68%** | **0.1201** |

### 2. Blind Defect Detection (No Ground Truth)

| Region | Bad-Edge Rate | 1D Spacing AUROC | Pure Burgers AUROC | `curlwind v0.4.0` AUROC | Combined Flag Precision / Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PHerc0139 R2 pinch` (`ct+m7`) | 3.24% | 0.4222 | **0.6516** | 0.5044 | 4.86% / 25.36%* |
| `PHerc0139 R1 comp.` (`ct+m7`) | 30.76% | 0.5358 | 0.5079 | **0.6774** | **67.85%** / 47.17% |
| `PHerc0139 R1 comp.` (`ct-only`) | 27.28% | 0.5155 | **0.6331** | 0.6309 | 45.00% / 38.58% |
| `PHerc1667 L2` (`ct+lasagna`) | 4.87% | 0.7673 | 0.8597 | **0.8767** | 29.76% / **58.28%** |

*\*Note: `CT ghost-sheet guard` is deliberately conservative on dense regions — on `R2` it flags extra bright inter-wrap CT ridges (lowering combined flag precision to `4.86%`), trading coverage to cut `off-by-1+` to `0.44%`. Pass `enable_ct_ghost_guard=False` when maximum recall on clean regions is preferred.*

![PHerc0139 Quantitative Ablations](docs/figures/fig2_pherc0139_benchmarks.png)

![PHerc1667 Zero-Curl Air-Gap Preservation](docs/figures/fig3_pherc1667_lasagna.png)

### 3. End-to-End Downstream Global Winding-Field Fit (CPU L-BFGS-B Huber Loss, `δ = 0.25`)

| Region | Method | MAE (wraps) ↓ | \|err\| ≤ 0.25 ↑ | \|err\| ≤ 0.50 ↑ |
| :--- | :--- | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** | `raw_1d_radial_only` | 0.8613 | 19.8% | 37.6% |
| | `raw_1d_plus_raw_same` | 0.3448 | 47.7% | 74.3% |
| | `spacing_gate_1d_plus_raw_same` | **0.2603** | 55.6% | **87.5%** |
| | `curlwind_full` | 0.2655 | **55.7%** | 85.3% |
| **PHerc0139 R1 comp.** | `raw_1d_radial_only` | 0.8491 | 18.1% | 36.4% |
| | `raw_1d_plus_raw_same` | 0.4346 | 24.1% | 59.3% |
| | `spacing_gate_1d_plus_raw_same` | 0.4320 | 24.2% | 58.8% |
| | **`curlwind_full`** | **0.4097** | **26.4%** | **63.3%** |
| **PHerc1667 L2 (`ct+lasagna`)** | `raw_1d_radial_only` | 1.2803 | 9.6% | 21.8% |
| | `raw_1d_plus_raw_same` | 0.1595 | 79.4% | **95.0%** |
| | `spacing_gate_1d_plus_raw_same` | 0.3197 | 39.4% | 83.7% |
| | **`curlwind_full`** | **0.1553** | **80.9%** | **95.0%** |

![Downstream Global Winding-Field Fit](docs/figures/fig4_downstream_winding_fit.png)

### 4. Cross-Scroll Generalization (`PHerc0211` & Blind `PHerc0332`)

- **`PHerc0211` (First Letters, 9.362 µm, 3 modalities on the same slab)**: zero-curl edge rate = **`100.0%`** (`ct+m7`, `5,705` crossings), **`97.49%`** (`ct+lasagna`, `6,245` crossings), **`73.25%`** (`ct-only`, `5,599` crossings). Blind cross-modality agreement reached **`95.87%`** (`12,058 / 12,578` shared pairs).
- **`PHerc0332` (2.399 µm L2, unannotated blind scroll, `ct+m7`)**: `3,470` certified rays (`1,657` eligible for official `delta>=3`), `13,893` crossings, **`89.11%` zero-curl**, **`628.6 rays/s`** on CPU, verified unmodified by official `villa/spiral-fitting/winding_supervision.py::WindingInferenceStore`.

![Cross-Scroll Generalization: PHerc0211 & PHerc0332](docs/figures/fig5_generalization_pherc0211_0332.png)

### 5. 1,024-Slice Multi-Shard Streaming & RTX 4060 PyTorch GPU `spiral-fitting` Validation

**`PHerc0139` 1,024-Slice Streaming (`z = 4400..5424`, `dz = 4`, `9.59 mm` tall, 100%-blind official affine umbilicus)**

| Tiles | Shards | Certified Rays (`delta>=3`) | Crossings | Dense `Δw=0` Pairs (raw / saved) | Zero-Curl | Wall (`io` / `solve`) | Throughput | Peak RSS (Tile WS) | Exact Δw (`152,565` pairs) | Official Checks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 11 | 15 | **57,078** (`29,241`, `51.23%`) | **255,133** | `1,239,396` / `500,000` | **95.28%** | `43.19 s` (`1.02 s` / `39.60 s`) | **`588.3 rays/s`** | **`496.3 MiB`** (`267.0–374.2 MiB`) | **`77.90%`** (`w50`: `78.62%`, `off-by-1+`: `14.82%`, `MAE`: `0.3237`) | `WindingInferenceStore` OK; `pcls.json` v1 `valid=true` |

*Span accuracy across the full 9.59 mm slab (`152,565` GT pairs over `w025–w030`): span 1 = `88.06%`, span 2 = `71.99%`, span 3 = `63.57%`, span 4 = `69.70%`, span 5 = `98.34%`.*

**RTX 4060 Laptop GPU — Native `winding_inference_crossings` v1 Store → PyTorch Huber Fit (`curlwind.gpu_fit`)**

| Store (`5/5` pass official `WindingInferenceStore`) | Shards (`delta>=3` rays) | Dense `Δw=0` | Radial-Only MAE | `all_pairs` (`δ=0.25`) MAE (`w50`) | Official `villa_split` `[3,15]+Δ1` (`δ=0.5`) MAE (`w50`) | Time / Peak VRAM (`villa_split`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pherc0139_r2_pinch` | 1 (`2,199`, `36.1%`) | `97,198` | 0.8757 | **`0.1410`** (`97.9%`) | **`0.1770`** (`97.5%`) | `4.86 s` / `101.37 MiB` |
| `pherc0139_r1_compressed` | 1 (`1,831`, `45.2%`) | `71,831` | 0.8394 | **`0.4024`** (`64.2%`) | **`0.3990`** (`63.8%`) | `4.67 s` / `94.79 MiB` |
| `pherc1667_lasagna` (`coord_scale=4.0`) | 1 (`1,232`, `66.3%`) | `36,621` | 1.0479 | **`0.1545`** (`95.0%`) | **`0.1566`** (`95.0%`) | `4.50 s` / `84.42 MiB` |
| `pherc0139_1024sl_streaming` (`same_winding_pairs.npz`) | 15 (`29,241`, `51.2%`) | `500,000` | 0.8699 | **`0.5472`** (`52.2%`) | **`0.5409`** (`52.7%`) | `9.03 s` / `253.16 MiB` |

![1,024-Slice Streaming, Dense Δw=0 Chains & RTX 4060 PyTorch spiral-fitting](docs/figures/fig6_streaming_1024_gpu.png)

---

## Quickstart & CLI

```bash
pip install -e ".[dev]"
pytest -v                       # 19 CPU tests (+2 CUDA GPU tests when torch+CUDA is installed)

# End-to-end constant-memory streaming extraction -> verified multi-shard v1 store + VC3D v1 pcls.json + same_winding_pairs.npz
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

- **Severe `m7` sheet mergers in `PHerc0139 R1`**: Under the true official umbilicus window (`14,490` raw pairs), `curlwind v0.4.0` lifts exact Δw from `48.38%` → `64.59%` and cuts `off-by-1+` from `45.71%` → `30.26%`, but tight `4–6 vx` mergers that fuse two wraps into a single peak with no interior CT trough remain an irreducible detection bottleneck without retraining `m7` (tightening the CT ghost guard globally was tested and hurt `R1` exact Δw by `-5.5` to `-8.9` pts).
- **CT ghost-sheet guard precision vs recall on clean regions**: On `PHerc0139 R2`, the guard lowers combined flag precision (`4.86%`) because bright non-recto debris/lumen ridges trigger extra splits; on CPU L-BFGS-B downstream fit `spacing_gate_1d_plus_raw_same` edges `curlwind_full` by `0.0052` wraps (`0.2603` vs `0.2655`), whereas on PyTorch CUDA Adam `curlwind` reaches **`0.1410`** (`all_pairs`) / **`0.1770`** (`villa_split`). Pass `enable_ct_ghost_guard=False` if clean-region recall is preferred over `off-by-1+` suppression.
- **1,024-slice GPU fit accuracy (`0.5409` MAE)**: Adding tile-bridged dense `Δw=0` pairs slashed the 15-shard 9.59 mm fit MAE from `0.7666` → **`0.5409`** (`w50` `38.0% → 52.7%`). Further gains on the tall slab are bounded by the embedded `R1` compressed-merger band (`z≈5152..5216`, `0.3990` MAE alone) and coarse `17×24×18` surrogate grid budget.
- **PyTorch CUDA validator vs upstream Triton `villa/fit_spiral.py`**: All **5/5** stores load unmodified in official `ScrollPrize/villa/spiral-fitting/winding_supervision.py::WindingInferenceStore` (`cuda`, `verify=True`), and `curlwind.gpu_fit` validates both `all_pairs` and official `villa_split` (`[3, 15]` + `Δw=1`, `huber_delta=0.5`) on RTX 4060 CUDA; the full Linux-only Triton `fit_spiral.py` loop was not executed on Windows.

## License

MIT License © 2026 Lishishui.
