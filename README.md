# curlwind

**Scale-invariant discrete Burgers-vector loop-closure generator for Vesuvius Challenge `spiral-fitting` relative-winding constraints.**

`curlwind` targets **Vesuvius Challenge 2026 Open Problem #4** (*Automated Winding Constraints for `spiral-fitting`*). It runs **zero-training, CPU-only, constant-memory streaming** across three input modalities (`ct+m7`, `ct+lasagna`, and `ct-only`), using **100% blind scroll centerlines** (official S3 umbilicus + affine `transform.json`, or coarse `L5` CT pyramid mask centroids when no umbilicus is published). It exports **byte-for-byte native `winding_inference_crossings` v1** stores (verified unmodified by `ScrollPrize/villa/spiral-fitting/winding_supervision.py::WindingInferenceStore`), **VC3D `PointCollections.cpp` v1 JSON** (`vc_pointcollections_json_version: "1"` + RFC-4122 UUIDs), and **tile-bridged dense `Δw=0` same-winding pairs** (`same_winding_pairs.npz`), validated on a real **RTX 4060 PyTorch CUDA** optimizer in both `all_pairs` and official `villa_split` (`[3, 15]` + `Δw=1`, `huber_delta=0.5`) modes.

---

## What's New in v0.6.2 (Full-Radius `r≤3250`, 30,000-Step `fit_spiral.py` CLI & Radial Diagnostics)

`v0.6.2` closes the `r>1550` 0-ray gap identified in `v0.6.1`, executes the **full production-budget `30,000`-step unmodified `ScrollPrize/villa` (`54e1f07`) `fit_spiral.py` CLI** benchmark, and diagnoses the inner-core `r<600` (`cid=16`) error concentration honestly across all four conditions.

- **Full-radius `PHercParis4` (`r=[150, 3250]`, `ct+lasagna`) extraction** ([`benchmarks/results_phercparis4_full_radius.json`](benchmarks/results_phercparis4_full_radius.json), [`notebooks/colab_plan_a_full_radius_30k.ipynb`](notebooks/colab_plan_a_full_radius_30k.ipynb)):
  - **`curlwind_full_r`**: **`243,795` rays / `1,202,327` crossings**, **`59,618` rays (`24.45%`) at `r>1550`**, `r_min=151.7`, `r_p95=2294.9`, **`r_max=3231.6`** (`49.31%` eligible `Δw>=3`).
  - **`merged_full_r_50_50`** (`curlwind merge --balance --z-range 15308 15564`): **`67,270` rays / `746,667` crossings**, **`26,314` rays (`39.12%`) at `r>1550`**, `r_max=3217.6` (`74.57%` eligible `Δw>=3`). Both verified unmodified in official `WindingInferenceStore(..., device="cuda", verify=True)`.
  - **GT coverage vs official 7-GPU neural store**: `r≤1550` (`n=2,281`) union **`607` (`26.61%`)** (`off=101`, `cw=599`, `shared=93`); `r>1550` (`n=148`) union **`31` (`20.95%`)** (`off=20`, `cw=16`, **`shared=5`: both `100%` exact, `cw MAE=0.141` vs `off MAE=0.244`**); `ALL` (`n=2,429`) union **`638` (`26.27%`)**; equal-ray-budget (`N=36,720`, 3 seeds) **`9.43% ± 2.43%` vs `4.98%` (`1.89×`)**.
- **Engineering upgrades**: `curlwind merge --z-range Z0 Z1` axial ROI filtering (`src/curlwind/export_villa.py`, `cli.py`), per-z `map_coordinates` in `resample_to_polar` (`~36×` lower peak RAM, bit-exact match `max_abs_diff=0.0`), early raw-tile freeing + live chunk/tile streaming progress (`streaming.py`, `io_s3.py`), local Zarr v2 directory support in `S3ZarrVolume`, Ubuntu 22.04 `c-blosc2 v2.15.2` fallback in `scripts/setup_villa_wsl2.sh`, and `eval_by_radius` + `median_abs_err` + `n_err_gt_4` in `benchmarks/run_fit_spiral_wsl2.py`. Unit tests: **40/40** (`36 passed, 4 skipped` CPU / `6/6` CUDA+`villa` & `v0.6.2`).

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

At `10k` steps, expanding `curlwind` to full radius cuts outer `r>1550` MAE by **`−32.9%`** (`1.016 → 0.682`), bringing standalone CPU-only `curlwind_full_r` to parity with the `77.8 GPU-hr` official 7-GPU neural store on `ALL` MAE (`1.327` vs `1.331`) and exact % (`32.98%` vs `32.99%`) while beating it on `±1` (`+3.09` pts), while **`merged_full_r_50_50`** achieves the **lowest `ALL` MAE (`1.286±0.034`)**, **highest `±1` (`54.58%`)**, and **tightest scale ratio (`1.049`)**.

### 2. Full Production-Budget `30,000`-Step Unmodified `fit_spiral.py` CLI (`seed=0`, zero patches, [`benchmarks/results_fit_spiral_cli_30k.json`](benchmarks/results_fit_spiral_cli_30k.json))

| Condition (`30,000` steps, `s=0`) | `dr_final` | `ALL` MAE / MED / P95 | `ALL` Exact / ±1 / Ratio | `r>1550` MAE / Exact | `Δw≥16` MAE / P95 / Exact | `\|err\|>4` (`cid=16`) | `shell_err` / `sym_dir` | Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | **`18.858`** | **`0.837`** / **`0.642`** / **`2.503`** | `42.65%` / **`66.45%`** / **`1.018`** | `0.537` / **`70.95%`** | **`1.079`** / **`2.681`** / `30.1%` | **`0`** | `1.051` / **`1.620`** | `1,192.6 s` |
| **`official_7gpu_neural`** | `17.085` | `1.322` / `0.885` / `4.888` | `34.95%` / `53.60%` / `1.050` | `0.541` / `58.11%` | `2.116` / `6.504` / `7.8%` | `167` | `0.684` / `2.116` | `1,397.5 s` |
| **`merged_full_r_50_50`** | `17.086` | `1.405` / `0.771` / `6.273` | `37.26%` / `60.02%` / `1.037` | **`0.535`** / `62.16%` | `2.170` / `8.382` / `14.4%` | `224` | **`0.572`** / `2.129` | `1,502.9 s` |
| **`curlwind_full_r`** (CPU-only) | `17.218` | `1.541` / `0.648` / `7.970` | **`42.86%`** / `62.70%` / `1.028` | `0.589` / `62.16%` | `2.296` / `10.880` / **`34.8%`** | `249` | `0.579` / `1.870` | `1,405.4 s` |

**Radial breakdown at `30,000` steps (`r_min` of pair, MAE / MED / P95):**

| Condition | `[0, 600)` (`n=1,247`, core) | `[600, 1000)` (`n=611`) | `[1000, 1550)` (`n=423`) | `[1550, 3250]` (`n=148`) |
| :--- | :---: | :---: | :---: | :---: |
| **`grad_mag`** | **`0.847`** / `0.650` / **`2.64`** | `0.805` / `0.691` / **`1.80`** | `0.958` / `0.717` / `2.85` | **`0.537`** / `0.311` / `2.04` |
| **`official_7gpu_neural`** | `1.917` / `1.452` / `6.08` | `0.903` / `0.828` / `1.99` | `0.445` / **`0.309`** / `1.45` | `0.541` / `0.406` / **`1.66`** |
| **`merged_full_r_50_50`** | `2.119` / `1.135` / `8.18` | `0.832` / `0.773` / `1.97` | **`0.435`** / `0.324` / **`1.30`** | **`0.535`** / `0.361` / `1.84` |
| **`curlwind_full_r`** | `2.402` / `1.024` / `10.57` | **`0.730`** / **`0.619`** / `1.85` | `0.505` / `0.380` / `1.35` | `0.589` / **`0.237`** / `2.33` |

**Honest scientific takeaway**:
- **Credit where due**: At `30,000` steps in this **zero-patch** setting, dense **`grad_mag`** breaks free (`dr=18.858`), achieving **`0.837` ALL MAE, `2.503` P95, and `0` outliers `>4` wraps** — clearly beating all three `winding_model` stores on mean MAE and worst-case tail!
- **Root cause shared by ALL three `winding_model` stores**: **100% of `|err| > 4.0` outliers** (`167` official, `224` merged, `249` `curlwind`) concentrate inside a single inner-core crushed collection **`cid=16` (`r < 600`)**, where `winding_model` over-counts wraps (`+0.99` to `+1.44` median bias) and pins `dr ≈ 17.09–17.22`.
- **Where `curlwind` genuinely shines outside the unanchored core**: In `[1000, 1550)`, **`merged_full_r_50_50` (`0.435`)** and **`curlwind_full_r` (`0.505`)** beat `grad_mag` (`0.958`) by **`~2×`**, in `[600, 1000)` `curlwind_full_r` leads (`0.730`), and overall `curlwind_full_r` reaches the **highest exact integer accuracy (`42.86%`, `34.8%` on `Δw≥16`)**, **`0.648` median error** (matching `grad_mag` `0.642`), and **`0.579` `shell_err`** (`0.572` merged vs `1.051` `grad_mag`). This points directly to combining discrete `winding_model` constraints with `grad_mag` or verified inner-core patch anchors in production runs.

![Full-Radius 10k Ablation & 30k-Step Radial Breakdown](docs/figures/fig10_full_radius_30k.png)

---

## What's New in v0.6.1 (3-Seed `fit_spiral.py` CLI, First-Class `curlwind merge`, Direct Polar CLI & C++ `pcls.json` Check)

- **3-seed unmodified `ScrollPrize/villa` (`54e1f07`) `fit_spiral.py` CLI benchmark** (`12 × 10,000` steps, default `lr=3e-5`, seeds `0, 1, 2`, zero patches/PCLs/fibers/tracks, native Linux Triton `3.6.0`, **`0.0` `nonfinite_grad_steps` across all `120,000` iterations**), with **in-ROI (`r≤1550`) vs out-of-ROI (`r>1550`)** and **hop-bucket** breakdowns:
  - **`merged_50_50` (`Official 7-GPU + curlwind`)** leads **exact integer accuracy (`32.70% ± 0.45%` `r≤1550` / `34.20% ± 0.44%` `ALL`)**, **`±1` accuracy (`51.83% ± 1.84%` / `53.37% ± 1.70%`)**, **scale ratio (`1.054 ± 0.004` / `1.051 ± 0.004`)**, and mean MAE (`1.363 ± 0.033` / `1.322 ± 0.030`, overlapping std with `official_7gpu_neural`'s `1.375 ± 0.027` / `1.331 ± 0.024`).
  - **`grad_mag`** retains the tightest **P95 tail (`3.437 ± 0.058` / `3.405 ± 0.057`)**, lowest **out-of-ROI `r>1550` MAE (`0.475 ± 0.015`)**, and lowest short-hop MAE (`Δw=1`: `0.240`, `Δw=2–5`: `0.475`).
  - **Root cause of standalone `curlwind_v051`'s `ALL` gap (`1.414 ± 0.038`)**: `curlwind` extracted `0` rays outside `r=1550`, giving **`r>1550` MAE `1.016 ± 0.002`** vs `0.654 ± 0.022` (official) and `0.475 ± 0.015` (`grad_mag`). Inside `r≤1550`, CPU-only `curlwind` hits **`1.440 ± 0.041` MAE, `29.75% ± 0.68%` exact, `48.90% ± 0.98%` ±1** (matching official `48.66%`) and lowest `shell_outer_error_mean` (**`0.747 ± 0.079 vx`**).
- **Direct polar lasagna wired into CLI & streaming** (`src/curlwind/cli.py`, `streaming.py`, `polar.py`, `io_s3.py`): replaced dense Cartesian `load_lasagna_slab(...)` calls with `90×`-less-RAM `sample_lasagna_to_polar(...)` (plus local manifest/zarr support and `lasagna_polar` input in `resample_to_polar`), verified by monkeypatch regression test.
- **First-class `merge_winding_inference_stores` API & `curlwind merge` CLI** (`src/curlwind/export_villa.py`, `cli.py`): balances (`--balance`) or weights (`--weights`) multiple native `winding_inference_crossings` v1 stores without upsampling, preserves `seed_winding` and CSR alignment, supports `--max-rays-per-shard`, and verifies SHA-256 + canonical manifest fingerprint (verified directly inside official `WindingInferenceStore(..., "cuda", verify=True)`).
- **Compiled C++ `vc_object_store` verification of `pcls.json`**: `outputs/pherc0139_1024sl_streaming/pcls.json` ingests **`700/700` collections with `0` problems** into real compiled `vc_object_store` (`ScrollPrize/villa 54e1f07`).
- Added optional `[bench]` extra (`psutil>=5.9`) in `pyproject.toml`; updated tests: **36/36** (CUDA+`villa`) / **32 passed, 4 skipped** (CPU).

| Condition (`10,000` steps, **3 seeds**, `lr=3e-5`) | `dr_final` | `r≤1550` MAE / P95 (`n=2,281`) | `r≤1550` Exact / ±1 / Ratio | `r>1550` MAE (`n=148`) | `ALL` MAE / P95 (`n=2,429`) | `ALL` Exact / ±1 / Ratio | `shell_err` (vx) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | `16.731±0.005` | `1.391±0.036` / **`3.437±0.058`** | `26.16±0.70%` / `42.39±0.79%` / `1.087` | **`0.475±0.015`** | `1.335±0.033` / **`3.405±0.057`** | `28.35±0.59%` / `45.07±0.70%` / `1.086` | `0.953±0.050` |
| **`official_7gpu_neural`** | `16.316±0.007` | `1.375±0.027` / `4.339±0.267` | `31.46±0.77%` / `48.66±0.68%` / `1.062` | `0.654±0.022` | `1.331±0.024` / `4.256±0.260` | `32.99±0.72%` / `50.51±0.64%` / `1.060` | `0.789±0.022` |
| **`merged_50_50`** (`Official+curlwind`) | `16.321±0.007` | **`1.363±0.033`** / `4.707±0.093` | **`32.70±0.45%`** / **`51.83±1.84%`** / **`1.054`** | `0.688±0.020` | **`1.322±0.030`** / `4.611±0.089` | **`34.20±0.44%`** / **`53.37±1.70%`** / **`1.051`** | `0.845±0.027` |
| **`curlwind v0.5.1`** (CPU-only) | `16.328±0.003` | `1.440±0.041` / `4.689±0.266` | `29.75±0.68%` / `48.90±0.98%` / `1.062` | `1.016±0.002` | `1.414±0.038` / `4.630±0.267` | `30.57±0.57%` / `49.91±0.91%` / `1.059` | **`0.747±0.079`** |

![3-Seed Unmodified Official fit_spiral.py CLI End-to-End](docs/figures/fig9_fit_spiral_cli_e2e.png)

*Note: `v0.6.0` below reports the initial single-seed (`seed=0`) run, now superseded by the 3-seed table above.*

---

## What's New in v0.6.0 (Unmodified Official `fit_spiral.py` CLI + C++ `vc_object_store` + Linux Triton)

`v0.6.0` completes the end-to-end integration test against the **completely unmodified official `ScrollPrize/villa` (`54e1f07`) `spiral-fitting/fit_spiral.py` CLI entrypoint** inside WSL2 Ubuntu 24.04 (`Python 3.14.11`), compiling and loading the real C++ **`vc_object_store`**, **`vc_reader`**, and **`vc_spiral`** extensions (`45/45` official smoke tests pass) alongside **PyTorch `2.11.0+cu128`**, native **Linux Triton `3.6.0`**, and `phercparis4_outer_shell.vcobj` tagged `spiral-outer-shell` on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)**.

- **Resource & stability verification**: `35,759,113` trainable parameters (full `voxel_res=16`, `2` flow stages, `outer_shell` + `lasagna normals` resident pool `678/1,010` bricks = `0.33 GiB`), **`~2.3 GiB` VRAM**, **`1.35–1.36 GiB` Peak RSS**, **`21.4 it/s` steady state** (`39.9–47.9 s / 1k` steps), **`0.0` `nonfinite_grad_steps`** across all `4 × 10,000` iterations.
- **Unmodified `WindingInferenceStore` ingestion**: `curlwind_v051` loads `186,349` rays / `1,006,153` crossings (`0` dropped, `0` inward rays flipped); `merged_50_50` loads `67,270` rays / `761,666` crossings; `official_7gpu_neural` loads `1,147,551` rays / `22,706,484` crossings. All three `winding_model` runs share the identical `object_store_digest` (`44a11b0d...`).

### `PHercParis4` (Scroll 1, `z=[15308, 15564)`, `10,000 / 30,000` steps, default `lr=3e-5`, seed `0`, zero patches/PCLs/fibers/tracks)

All numbers are copied verbatim from [`benchmarks/results_fit_spiral_cli.json`](benchmarks/results_fit_spiral_cli.json) and evaluated on **100% held-out Scroll 1 human GT `relative_windings.json`** (`r≤1550`: `2,281` pairs; `ALL radii`: `2,429` pairs):

| Condition (`fit_spiral.py` CLI) | `dr_final` (`GT=26.33`) | `r≤1550` MAE / P95 | `r≤1550` Exact / ±1 / Ratio | `ALL` MAE / P95 | `ALL` Exact / ±1 / Ratio | `shell_err` (vx) | `sym_dir` | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | `16.738` | `1.439` / **`3.517`** | `25.3%` / `41.3%` / `1.094` | `1.379` / **`3.485`** | `27.7%` / `44.1%` / `1.091` | `0.938` | `2.625` | `398.7 s` |
| **`official_7gpu_neural`** | `16.308` | **`1.365`** / `4.025` | `30.5%` / `47.7%` / `1.067` | **`1.322`** / `3.947` | `32.1%` / `49.6%` / `1.064` | `0.778` | `3.770` | `478.5 s` |
| **`merged_50_50`** (Official+`curlwind`) | `16.313` | `1.390` / `4.670` | **`32.2%`** / **`49.9%`** / **`1.059`** | `1.348` / `4.542` | **`33.6%`** / **`51.5%`** / **`1.055`** | `0.842` | `3.844` | `472.1 s` |
| **`curlwind v0.5.1`** (CPU-only store) | `16.332` | `1.406` / `4.362` | `28.9%` / `47.7%` / `1.064` | `1.382` / `4.306` | `29.9%` / `48.8%` / `1.061` | **`0.774`** | `2.961` | `470.0 s` |

**Honest takeaways (no cherry-picking)**:
- **`official_7gpu_neural`** achieves the lowest raw MAE (`1.365` / `1.322` wraps).
- **`merged_50_50`** achieves the **highest exact integer accuracy (`32.2%` / `33.6%`)**, **highest `±1` accuracy (`49.9%` / `51.5%`)**, and **tightest median scale ratio (`1.059` / `1.055`)**, while carrying a slightly heavier P95 tail (`4.670` / `4.542`).
- **`grad_mag`** maintains the tightest P95 tail (`3.517` / `3.485`) via uniform voxel sampling, but trails all three `winding_model` stores on exact % (`25.3%` / `27.7%`), `±1` (`41.3%` / `44.1%`), and scale ratio (`1.094` / `1.091`).
- **Zero-training CPU `curlwind v0.5.1`** lands within **`0.04–0.06` wraps MAE** of the `77.8 GPU-hr` 7-GPU neural model, ties it on `r≤1550` `±1` (`47.7%`), outperforms `grad_mag` on `r≤1550` MAE / exact % / `±1` / scale ratio, and reaches the lowest `shell_outer_error_mean` (`0.774 vx`) and `sym_dir` (`2.961`) among the `winding_model` runs.
- **Why `dr_final` stays near `16.3–16.7` while MAE reaches `1.32–1.44` (`ratio = 1.055–1.091`)**: under `outer_shell` guidance (`shell_outer_error_mean` drops from `672.9 → 0.77–0.94 vx`), the 2-stage diffeomorphic flow field and gap expander absorb the radial stretch from `16.0` to `~26.3 vx` even at `lr=3e-5` before the scalar `dr_per_winding` moves far.
- **Scope caveats**: Single seed (`seed=0`), `10,000 / 30,000` default training steps, and zero-patch / zero-PCL / zero-fiber / zero-track setup (isolating the dense winding-supervision term + `outer_shell` + `normals`). Reproduce with [`scripts/setup_villa_wsl2.sh`](scripts/setup_villa_wsl2.sh) and [`benchmarks/run_fit_spiral_wsl2.py`](benchmarks/run_fit_spiral_wsl2.py).

![Unmodified Official fit_spiral.py CLI End-to-End](docs/figures/fig9_fit_spiral_cli_e2e.png)

---

## What's New in v0.5.1 (Confound-Controlled Comparisons, Hardened `CW`/`ACW`, 3-Seed `LazyMomentAdamW` RK4)

`v0.5.1` replaces `v0.5.0`'s initial single-seed/unmatched-density headline comparisons with **fair, confound-controlled, reproducible evaluations** and hardens blind `spiral_outward_sense` against correlated-ring and off-center false positives:

- **One-command reproducibility**: added [`scripts/fetch_villa_official.py`](scripts/fetch_villa_official.py) fetching the pinned unmodified `ScrollPrize/villa` commit (`54e1f07`) pure-PyTorch modules (including `lazy_moment_adamw.py`) with SHA-256 verification into gitignored `_scratch/villa_official/`. Installed `psutil` + added stdlib Windows/POSIX fallback so Peak RSS is always measured (no `-1.0`).
- **Hardened blind `estimate_spiral_outward_sense` (`CW`/`ACW`/`UNKNOWN`)** (`polar.py`): axial z-block bootstrap SE (eliminating `√N_rings` correlated-ring inflation), `min_ring_agreement >= 0.70`, physical pitch range `[0.3 × d_ref, 3.0 × d_ref]`, and transparent `reject_reason`. **Zero false positives across all 5 real scrolls**: `PHerc0211` = **`CW`** (`z=19.3, agree=0.93`); `PHercParis4`, `PHerc1667`, `PHerc0139_R2`, `PHerc0332` all cleanly abstain (`UNKNOWN`), including regression tests for `PHercParis4 ct-only` (`0.52` agreement) and `PHerc1667` (`-451.89 vx` pyramid-center artifact).

### 1. `PHercParis4` (Scroll 1, `z=[15308, 15564)`, `r=[150, 1550]`): Fair Head-to-Head vs Official 7-GPU Neural Store

**Positioning**: On shared pairs, the official 7-GPU neural model (`77.8 GPU-hr` + `4,610`-patch seed) achieves **higher exact integer accuracy (`94.6%` vs `88.2%`–`91.8%`) and tighter P95 tail error (`0.50` vs `0.83–0.85` wraps)**. Zero-training CPU `curlwind` provides **complementary coverage** (`2.94×` higher coverage at equal ray count `N=36,720`, adding **505 new GT pairs** not covered by the neural store, and `100.0%` within `±1` wrap).

| Evaluation | Official 7-GPU Neural | `curlwind v0.5.1` (`ct+lasagna`) | `curlwind v0.5.1` (`ct+m7`) |
| :--- | ---: | ---: | ---: |
| **Shared Intersection (`∩ ct+lasagna`, `n=93`)** | **94.6% exact** / 100% ±1 / MAE **0.182** / p95 **0.502** | 88.2% exact / 100% ±1 / MAE 0.232 / p95 0.854 | — |
| **Shared Intersection (`∩ ct+m7`, `n=73`)** | **94.5% exact** / 100% ±1 / MAE 0.176 / p95 **0.519** | — | 91.8% exact / 100% ±1 / MAE **0.170** / p95 0.825 |
| **Equal-Ray-Budget Coverage (`N=36,720`, 3 seeds)** | 4.43% (`n=101`) | **13.04% ± 1.18%** (`2.94×` eq. N) | **6.78% ± 0.93%** (`1.53×` eq. N) |
| **Full-Store Complementary Coverage (`2,281` GT)** | 101 (`8` official-only) | 598 (`505` `curlwind`-only) | 356 (`283` `curlwind`-only) |
| **UNION (`Official ∪ curlwind`)** | — | **606 / 2,281 (26.6%)** | **384 / 2,281 (16.8%)** |

- **Verified `grad_mag` unit decoding**: `PHercParis4` `lasagna.json` sets `grad_mag_factor=0.25`, `grad_mag_encode_scale=1000.0`, `lasagna_scale=4.0` (matching `villa/config.py` and `losses.py` L1132 verbatim: `density_decode = 0.001` windings/L2-vx). Thus `lasagna grad_mag`'s **`1.251` scale ratio** (`11.0%` exact int, `MAE = 3.965`) is intrinsic to the `grad_mag` field, not a decoding bug.

![Fair Confound-Controlled PHercParis4 Comparison](docs/figures/fig7_phercparis4_vs_neural.png)

### 2. Unmodified Official `ScrollPrize/villa` (`54e1f07`) RK4 `SpiralAndTransform` + `LazyMomentAdamW` (3 Seeds, `r_max=3200`)

Uses unmodified `LazyMomentAdamW`, **exact `fit_spiral.py` L2469–2503 5 `param_groups`** (no `dr×10` hack), `ExponentialLR` (final factor `0.3`), `base_lr = 3e-4`, `2,000` steps, **untruncated `r_max = 3200`** (all official 7-GPU rays retained), `dr_init = 16.0` vs GT median `26.33 vx`, `3` random seeds (`0, 1, 2`), evaluated on **100% held-out human GT**:

| Condition (`2,000 / 30,000` steps, 3 seeds) | `dr_final` (`GT=26.33`) | `sym_dir` | `r≤1550` MAE (`n=2,281`) | `ALL radii` MAE (`n=2,429`) | `ALL` Scale Ratio | `ALL` Exact (`<0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag_dense`** | `16.41 ± 0.07` | 0.203 | `10.190 ± 0.109` | `9.695 ± 0.103` | `1.632 ± 0.008` | 9.0% |
| **`official_7gpu_neural`** (untruncated) | `17.32 ± 0.03` | 0.200 | `7.698 ± 0.053` | `7.318 ± 0.048` | `1.474 ± 0.005` | 14.6% |
| **`merged` (50% Official + 50% `curlwind`)** | `17.82 ± 0.01` | 0.197 | **`5.311 ± 0.047` (`−31.0%`)** | **`5.075 ± 0.047` (`−30.7%`)** | `1.305 ± 0.003` | **20.3%** |
| **`curlwind v0.5.1`** (standalone CPU) | `18.11 ± 0.01` | 0.186 | **`4.013 ± 0.033`** | **`3.875 ± 0.031`** | **`1.223 ± 0.004`** | 19.8% |

**Key practical takeaway**: Combining 50% zero-training CPU `curlwind` rays with 50% official 7-GPU neural rays in a native verified multi-shard `winding_inference_crossings` v1 store cuts 2,000-step cold-start error by **`−30.7%`** across all radii (`7.318 → 5.075`) and achieves the highest exact accuracy (`20.3%`).

![Unmodified Official ScrollPrize/villa RK4 + LazyMomentAdamW 3-Seed Benchmark](docs/figures/fig8_official_villa_rk4.png)

### 3. Honest Limitations & Scope Notes (`v0.5.1`)

- **Convergence horizon**: At `2,000` steps (vs `villa`'s `30,000`-step production budget), **none** of the 4 conditions have fully converged to `dr = 26.33` (`dr_final = 16.41–18.11`, `MAE = 3.88–9.70` wraps). These results measure **cold-start convergence speed & store complementarity**, not final converged accuracy surpassing the 7-GPU neural model.
- **Direct C++ `fit_spiral.py` run (resolved in `v0.6.0`)**: Originally in `v0.5.1`, benchmarks drove `SpiralAndTransform`, `LazyMomentAdamW`, and `WindingInferenceStore` directly with `FIT_SPIRAL_TRITON=0`. `v0.6.0` above executes the unmodified `fit_spiral.py` CLI end-to-end in WSL2 Ubuntu with compiled C++ `vc_object_store` + `vc_reader` + `vc_spiral` and native Linux Triton `3.6.0`.
- **`PHerc0211` blind zero-patch RK4 + `ink_9um` (moved from headline)**: In the `v0.5.0` blind zero-patch 800-step test (`dr_init=14.0`, no official neural store exists), `curlwind` reduced `crop1711` single-sheet spread (`σ: 6.049 → 4.154`), but **neither** blind fit landed on the exact papyrus wrap (`mesh_MAE = 147–154 vx`, `ink_9um r = 0.026–0.099` vs `crop1711` mesh gate `r = 0.757`). Global radial-crush phase requires patch anchors in full `villa` runs.
- **Blind `spiral_outward_sense` coverage**: Hardened `v0.5.1` eliminates false positives (0/5) by abstaining (`UNKNOWN`) on heavily crushed regions (`PHercParis4`, `PHerc0139_R2`, `PHerc0332`) and off-center pyramid axes (`PHerc1667`). Only cleaner circular scrolls (`PHerc0211`: `CW`, `z=19.3`, `93.1%`) return a confident call.

---

## What's New in v0.5.0 (Superseded by v0.5.1)

Initial release adding the `PHercParis4` (Scroll 1) benchmark, unmodified `ScrollPrize/villa` RK4 validation, blind `spiral_outward_sense` (`CW`/`ACW`), and `sample_lasagna_to_polar`. Its single-seed 800-step RK4, density-unmatched coverage, and naive-SE `CW`/`ACW` claims were **superseded and corrected in `v0.5.1` above**.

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
pytest -v                       # 32 CPU tests (+4 CUDA/villa tests when torch+CUDA & villa modules are present)

# Merge multiple native winding_inference_crossings v1 stores (balanced 50/50 or weighted)
curlwind merge --stores official_store curlwind_store --balance --seed 0 --out outputs/merged_50_50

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
- **End-to-end `fit_spiral.py` coverage**: All **5/5** `v0.4.0` stores load unmodified in official `ScrollPrize/villa/spiral-fitting/winding_supervision.py::WindingInferenceStore` (`cuda`, `verify=True`), and `v0.6.0`–`v0.6.2` execute the unmodified `fit_spiral.py` CLI with compiled C++ `vc_object_store` + `vc_reader` + `vc_spiral` and native Linux Triton `3.6.0` inside WSL2 Ubuntu (3-seed `10,000`-step ablation + full **`30,000`-step** zero-patch `seed=0` runs; multi-seed `30,000`-step runs *with* verified inner-core patch anchors remain future work).

## License

MIT License © 2026 Lishishui.
