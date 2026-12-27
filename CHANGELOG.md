# Changelog

All notable changes and verified benchmark milestones for `curlwind` are documented here.

---

## v0.6.2 (Full-Radius `r≤3250`, 30,000-Step `fit_spiral.py` CLI & Radial Diagnostics)

`v0.6.2` closes the `r>1550` 0-ray gap identified in `v0.6.1`, executes the **full production-budget `30,000`-step unmodified `ScrollPrize/villa` (`54e1f07`) `fit_spiral.py` CLI** benchmark, and diagnoses the inner-core `r<600` (`cid=16`) error concentration honestly across all four conditions.

- **Full-radius `PHercParis4` (`r=[150, 3250]`, `ct+lasagna`) extraction** ([`benchmarks/results_phercparis4_full_radius.json`](benchmarks/results_phercparis4_full_radius.json), [`notebooks/colab_plan_a_full_radius_30k.ipynb`](notebooks/colab_plan_a_full_radius_30k.ipynb)):
  - **`curlwind_full_r`**: **`243,795` rays / `1,202,327` crossings**, **`59,618` rays (`24.45%`) at `r>1550`**, `r_min=151.7`, `r_p95=2294.9`, **`r_max=3231.6`** (`49.31%` eligible `Δw>=3`).
  - **`merged_full_r_50_50`** (`curlwind merge --balance --z-range 15308 15564`): **`67,270` rays / `746,667` crossings**, **`26,314` rays (`39.12%`) at `r>1550`**, `r_max=3217.6` (`74.57%` eligible `Δw>=3`). Both verified unmodified in official `WindingInferenceStore(..., device="cuda", verify=True)`.
  - **GT coverage vs official 7-GPU neural store**: `r≤1550` (`n=2,281`) union **`607` (`26.61%`)** (`off=101`, `cw=599`, `shared=93`); `r>1550` (`n=148`) union **`31` (`20.95%`)** (`off=20`, `cw=16`, **`shared=5`: both `100%` exact, `cw MAE=0.141` vs `off MAE=0.244`**); `ALL` (`n=2,429`) union **`638` (`26.27%`)**; equal-ray-budget (`N=36,720`, 3 seeds) **`9.43% ± 2.43%` vs `4.98%` (`1.89×`)**.
- **Engineering upgrades**: `curlwind merge --z-range Z0 Z1` axial ROI filtering (`src/curlwind/export_villa.py`, `cli.py`), per-z `map_coordinates` in `resample_to_polar` (`~36×` lower peak RAM, bit-exact match `max_abs_diff=0.0`), early raw-tile freeing + live chunk/tile streaming progress (`streaming.py`, `io_s3.py`), local Zarr v2 directory support in `S3ZarrVolume`, Ubuntu 22.04 `c-blosc2 v2.15.2` fallback in `scripts/setup_villa_wsl2.sh`, and `eval_by_radius` + `median_abs_err` + `n_err_gt_4` in `benchmarks/run_fit_spiral_wsl2.py`.
- **Unit tests**: **40/40** (`36 passed, 4 skipped` CPU / `8/8` CUDA+`villa` & `v0.6.2`).

### 1. Controlled 6-Condition × 3-Seed `10,000`-Step Ablation ([`benchmarks/results_fit_spiral_cli.json`](benchmarks/results_fit_spiral_cli.json))

All 5 `winding_model` conditions share identical `object_store_digest` (`44a11b0d...`); **`0.0` `nonfinite_grad_steps`** across all `18` runs (`180,000` iterations, `lr=3e-5`, zero patches/PCLs/fibers/tracks):

| Condition (`10,000` steps, **3 seeds**) | `r≤1550` MAE / Exact | `r>1550` MAE | `ALL` MAE / P95 | `ALL` Exact / ±1 / Ratio | `Δw≥16` MAE / Exact / ±1 | `shell_err` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | `1.391±0.036` / `26.16%` | **`0.475±0.015`** | `1.335±0.033` / **`3.405`** | `28.35%` / `45.07%` / `1.086` | `2.145` / `5.9%` / `15.7%` | `0.953` |
| **`official_7gpu_neural`** | `1.375±0.027` / `31.46%` | `0.654±0.022` | `1.331±0.024` / `4.256` | `32.99%` / `50.51%` / `1.060` | `2.203` / `4.7%` / `14.1%` | `0.789` |
| **`curlwind_v051`** (`r≤1550`) | `1.440±0.041` / `29.75%` | `1.016±0.002` | `1.414±0.038` / `4.630` | `30.57%` / `49.91%` / `1.059` | `2.218` / `8.7%` / `20.6%` | **`0.747`** |
| **`curlwind_full_r`** (CPU-only, `r≤3250`) | `1.369±0.053` / `31.07%` | `0.682±0.010` *(−32.9%)* | `1.327±0.049` / `4.525` | `32.98%` / `53.60%` / `1.051` | `2.085` / **`10.4%`** / **`28.3%`** | `0.769` |
| **`merged_50_50`** (`Official+v051`) | `1.363±0.033` / **`32.70%`** | `0.688±0.020` | `1.322±0.030` / `4.611` | **`34.20%`** / `53.37%` / `1.051` | `2.124` / `8.7%` / `23.0%` | `0.845` |
| **`merged_full_r_50_50`** (`Official+full r`) | **`1.327±0.037`** / `32.11%` | `0.669±0.019` | **`1.286±0.034`** / `4.399` | `34.05%` / **`54.58%`** / **`1.049`** | **`2.044`** / `8.5%` / `26.6%` | `0.837` |

### 2. Full Production-Budget `30,000`-Step Unmodified `fit_spiral.py` CLI (`seed=0`, zero patches)

| Condition (`30,000` steps, `s=0`) | `dr_final` | `ALL` MAE / MED / P95 | `ALL` Exact / ±1 / Ratio | `r>1550` MAE / Exact | `Δw≥16` MAE / P95 / Exact | `\|err\|>4` (`cid=16`) | `shell_err` / `sym_dir` | Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | **`18.858`** | **`0.837`** / **`0.642`** / **`2.503`** | `42.65%` / **`66.45%`** / **`1.018`** | `0.537` / **`70.95%`** | **`1.079`** / **`2.681`** / `30.1%` | **`0`** | `1.051` / **`1.620`** | `1,192.6 s` |
| **`official_7gpu_neural`** | `17.085` | `1.322` / `0.885` / `4.888` | `34.95%` / `53.60%` / `1.050` | `0.541` / `58.11%` | `2.116` / `6.504` / `7.8%` | `167` | `0.684` / `2.116` | `1,397.5 s` |
| **`merged_full_r_50_50`** | `17.086` | `1.405` / `0.771` / `6.273` | `37.26%` / `60.02%` / `1.037` | **`0.535`** / `62.16%` | `2.170` / `8.382` / `14.4%` | `224` | **`0.572`** / `2.129` | `1,502.9 s` |
| **`curlwind_full_r`** (CPU-only) | `17.218` | `1.541` / `0.648` / `7.970` | **`42.86%`** / `62.70%` / `1.028` | `0.589` / `62.16%` | `2.296` / `10.880` / **`34.8%`** | `249` | `0.579` / `1.870` | `1,405.4 s` |

---

## v0.6.1 (3-Seed `fit_spiral.py` CLI, First-Class `curlwind merge`, Direct Polar CLI & C++ `pcls.json` Check)

- **3-seed unmodified `ScrollPrize/villa` (`54e1f07`) `fit_spiral.py` CLI benchmark** (`12 × 10,000` steps, default `lr=3e-5`, seeds `0, 1, 2`, zero patches/PCLs/fibers/tracks, native Linux Triton `3.6.0`, **`0.0` `nonfinite_grad_steps` across all `120,000` iterations**).
  - **`merged_50_50` (`Official 7-GPU + curlwind`)** leads exact (`32.70% ± 0.45%` `r≤1550` / `34.20% ± 0.44%` `ALL`), `±1` (`51.83% ± 1.84%` / `53.37% ± 1.70%`), scale ratio (`1.054` / `1.051`), and mean MAE (`1.363±0.033` / `1.322±0.030`, overlapping std with `official_7gpu_neural`'s `1.375±0.027` / `1.331±0.024`).
  - **Root cause of standalone `curlwind_v051`'s `ALL` gap (`1.414 ± 0.038`)**: `0` rays outside `r=1550` (`r>1550` MAE `1.016±0.002`; resolved in `v0.6.2`).
- **Direct polar lasagna wired into CLI & streaming** (`src/curlwind/cli.py`, `streaming.py`, `polar.py`, `io_s3.py`): replaced dense Cartesian `load_lasagna_slab(...)` with `90×`-less-RAM `sample_lasagna_to_polar(...)` (plus local manifest/zarr support and `lasagna_polar` input in `resample_to_polar`).
- **First-class `merge_winding_inference_stores` API & `curlwind merge` CLI** (`src/curlwind/export_villa.py`, `cli.py`): balances (`--balance`) or weights (`--weights`) native `winding_inference_crossings` v1 stores without upsampling, preserving `seed_winding`, CSR alignment, SHA-256 checksums, and canonical manifest fingerprint.
- **Compiled C++ `vc_object_store` verification of `pcls.json`**: `outputs/pherc0139_1024sl_streaming/pcls.json` ingests **`700/700` collections with `0` problems**.
- Added optional `[bench]` extra (`psutil>=5.9`) in `pyproject.toml`; tests: **36/36** (CUDA+`villa`) / **32 passed, 4 skipped** (CPU).

| Condition (`10,000` steps, **3 seeds**, `lr=3e-5`) | `dr_final` | `r≤1550` MAE / P95 (`n=2,281`) | `r≤1550` Exact / ±1 / Ratio | `r>1550` MAE (`n=148`) | `ALL` MAE / P95 (`n=2,429`) | `ALL` Exact / ±1 / Ratio | `shell_err` (vx) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | `16.731±0.005` | `1.391±0.036` / **`3.437±0.058`** | `26.16±0.70%` / `42.39±0.79%` / `1.087` | **`0.475±0.015`** | `1.335±0.033` / **`3.405±0.057`** | `28.35±0.59%` / `45.07±0.70%` / `1.086` | `0.953±0.050` |
| **`official_7gpu_neural`** | `16.316±0.007` | `1.375±0.027` / `4.339±0.267` | `31.46±0.77%` / `48.66±0.68%` / `1.062` | `0.654±0.022` | `1.331±0.024` / `4.256±0.260` | `32.99±0.72%` / `50.51±0.64%` / `1.060` | `0.789±0.022` |
| **`merged_50_50`** (`Official+curlwind`) | `16.321±0.007` | **`1.363±0.033`** / `4.707±0.093` | **`32.70±0.45%`** / **`51.83±1.84%`** / **`1.054`** | `0.688±0.020` | **`1.322±0.030`** / `4.611±0.089` | **`34.20±0.44%`** / **`53.37±1.70%`** / **`1.051`** | `0.845±0.027` |
| **`curlwind v0.5.1`** (CPU-only) | `16.328±0.003` | `1.440±0.041` / `4.689±0.266` | `29.75±0.68%` / `48.90±0.98%` / `1.062` | `1.016±0.002` | `1.414±0.038` / `4.630±0.267` | `30.57±0.57%` / `49.91±0.91%` / `1.059` | **`0.747±0.079`** |

---

## v0.6.0 (Unmodified Official `fit_spiral.py` CLI + C++ `vc_object_store` + Linux Triton)

Initial single-seed (`seed=0`, `10,000` steps, default `lr=3e-5`, zero patches/PCLs/fibers/tracks) end-to-end execution of unmodified `ScrollPrize/villa` (`54e1f07`) `spiral-fitting/fit_spiral.py` inside WSL2 Ubuntu 24.04 (`Python 3.14.11`), compiling real C++ **`vc_object_store`**, **`vc_reader`**, and **`vc_spiral`** (`45/45` official smoke tests pass) alongside **PyTorch `2.11.0+cu128`** and native **Linux Triton `3.6.0`** on RTX 4060 Laptop GPU (8 GB): `35,759,113` trainable params, `~2.3 GiB` VRAM, `1.35–1.36 GiB` Peak RSS, `21.4 it/s`, `0.0` `nonfinite_grad_steps`. *(Superseded by 3-seed `v0.6.1` and full-radius `v0.6.2`.)*

| Condition (`fit_spiral.py` CLI, `s=0`) | `dr_final` | `r≤1550` MAE / P95 | `r≤1550` Exact / ±1 / Ratio | `ALL` MAE / P95 | `ALL` Exact / ±1 / Ratio | `shell_err` (vx) | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | `16.738` | `1.439` / **`3.517`** | `25.3%` / `41.3%` / `1.094` | `1.379` / **`3.485`** | `27.7%` / `44.1%` / `1.091` | `0.938` | `398.7 s` |
| **`official_7gpu_neural`** | `16.308` | **`1.365`** / `4.025` | `30.5%` / `47.7%` / `1.067` | **`1.322`** / `3.947` | `32.1%` / `49.6%` / `1.064` | `0.778` | `478.5 s` |
| **`merged_50_50`** (Official+`curlwind`) | `16.313` | `1.390` / `4.670` | **`32.2%`** / **`49.9%`** / **`1.059`** | `1.348` / `4.542` | **`33.6%`** / **`51.5%`** / **`1.055`** | `0.842` | `472.1 s` |
| **`curlwind v0.5.1`** (CPU-only store) | `16.332` | `1.406` / `4.362` | `28.9%` / `47.7%` / `1.064` | `1.382` / `4.306` | `29.9%` / `48.8%` / `1.061` | **`0.774`** | `470.0 s` |

---

## v0.5.1 (Confound-Controlled Comparisons, Hardened `CW`/`ACW`, 3-Seed `LazyMomentAdamW` RK4)

- Added [`scripts/fetch_villa_official.py`](scripts/fetch_villa_official.py) fetching pinned unmodified `ScrollPrize/villa` (`54e1f07`) pure-PyTorch modules with SHA-256 verification.
- Hardened blind `estimate_spiral_outward_sense` (`CW`/`ACW`/`UNKNOWN`) with axial z-block bootstrap SE, `min_ring_agreement >= 0.70`, and physical pitch range `[0.3 × d_ref, 3.0 × d_ref]`: **0/5 false positives** across 5 real scrolls (`PHerc0211 = CW`, `z=19.3, agree=0.93`; `PHercParis4`, `PHerc1667`, `PHerc0139_R2`, `PHerc0332` cleanly abstain `UNKNOWN`).
- Verified `grad_mag` unit decoding verbatim against `villa/config.py` + `losses.py` L1132 (`0.25 / 1000 × 4.0 = 0.001` windings/L2-vx); `1.251` scale ratio (`11.0%` exact int, `MAE = 3.965`) is intrinsic to `grad_mag`.
- 3-seed unmodified `SpiralAndTransform` + `LazyMomentAdamW` cold-start RK4 (`2,000` steps, `r_max=3200`, no `outer_shell`, `dr_init=16.0` vs GT `26.33`): `merged` 50/50 cuts held-out MAE **−30.7%** (`7.318±0.048` → `5.075±0.047`, exact `14.6% → 20.3%`); standalone `curlwind v0.5.1` reaches `3.875±0.031`.
- Documented honest `PHerc0211` blind zero-patch 800-step RK4 limit (`crop1711` spread `σ: 6.049 → 4.154`, `mesh_MAE = 147–154 vx`, `ink_9um r = 0.026–0.099`).

---

## v0.5.0 (Superseded by v0.5.1)

Initial release adding the `PHercParis4` (Scroll 1) benchmark, unmodified `ScrollPrize/villa` RK4 validation, blind `spiral_outward_sense` (`CW`/`ACW`), and `sample_lasagna_to_polar`. Its single-seed 800-step RK4, density-unmatched coverage, and naive-SE `CW`/`ACW` claims were superseded and corrected in `v0.5.1`.

---

## v0.4.0 (Official Compliance, Bugfixes & Dense Streaming `Δw=0`)

- **VC3D `PointCollections.cpp` v1 schema fix + validator** (`export_villa.py`): added `"vc_pointcollections_json_version": "1"`, RFC-4122 UUIDs, `color`, `creation_time`, explicit `"wind_a": null`, and `validate_vc3d_point_collections()`.
- **Official `ScrollPrize/villa` verification & dual-sampler mode** (`export_villa.py`, `gpu_fit.py`): 5/5 exported stores load unmodified in `WindingInferenceStore(..., "cuda", verify=True)`; added `villa_split` loss mode (`[3, 15]` + `Δw=1`, `huber_delta=0.5`).
- **Tile-0 starvation fix + dense streaming `Δw=0` pairs** (`streaming.py`, `topology.py`): round-robin sampling + tile-bridged `same_winding_pairs.npz` (`1,239,396` raw → `500,000` saved on `1,024sl`), slashing `PHerc0139 1,024sl` 15-shard GPU fit MAE `0.7666 → 0.5409` (`villa_split`, `-29.4%`), `Peak RSS = 496.3 MiB`, `588.3 rays/s`.
- **Exact cylindrical arc slope & full-circle wrap fix** (`polar.py`, `topology.py`, `cli.py`): lifted `PHerc1667` exact Δw `99.08% → 99.11%` and `PHerc0332` throughput `417.2 → 628.6 rays/s`.
