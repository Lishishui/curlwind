# curlwind

[![CI](https://github.com/Lishishui/curlwind/actions/workflows/ci.yml/badge.svg)](https://github.com/Lishishui/curlwind/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.6.2-blue)](https://github.com/Lishishui/curlwind/releases/tag/v0.6.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Scale-invariant discrete Burgers-vector loop-closure generator for Vesuvius Challenge `spiral-fitting` relative-winding constraints.**

Targets **Vesuvius Challenge 2026 Open Problem #4** (*Automated Winding Constraints for `spiral-fitting`*):

- **Zero-training, CPU-only, constant-memory streaming** across three input modalities (`ct+m7`, `ct+lasagna`, and `ct-only`) using **100% blind scroll centerlines** (official S3 umbilicus + affine `transform.json`, or coarse `L5` CT pyramid centroids).
- **Drop-in native `ScrollPrize/villa` (`54e1f07`) compatibility**: exports byte-for-byte **`winding_inference_crossings` v1** stores (verified unmodified by `WindingInferenceStore(..., verify=True)`), first-class **`curlwind merge --balance --z-range`** multi-store merger, **VC3D `PointCollections.cpp` v1 JSON** (`700/700` clean ingest in compiled C++ `vc_object_store`), and tile-bridged dense `Δw=0` pairs.
- **Full-radius & full `30,000`-step end-to-end validation**: tested on unmodified official `fit_spiral.py` CLI with compiled C++ `vc_object_store` / `vc_reader` / `vc_spiral` and native Linux Triton `3.6.0` (0 nonfinite grad steps across `300,000+` total iterations; **`40/40` unit tests**).

> Full version history (`v0.4.0` → `v0.6.2`) lives in [`CHANGELOG.md`](CHANGELOG.md).

---

## Headline Benchmarks (`v0.6.2`, Unmodified `ScrollPrize/villa 54e1f07`)

![Full-Radius 10k Ablation & 30k-Step Radial Breakdown](docs/figures/fig10_full_radius_30k.png)

### 1. Full-Radius `PHercParis4` (`r=[150, 3250]`) — Store Coverage vs Official 7-GPU Neural Store

Extracted via [`notebooks/colab_plan_a_full_radius_30k.ipynb`](notebooks/colab_plan_a_full_radius_30k.ipynb) and scored in [`benchmarks/results_phercparis4_full_radius.json`](benchmarks/results_phercparis4_full_radius.json):

- **`curlwind_full_r`** (`ct+lasagna`, zero training): **`243,795` rays / `1,202,327` crossings**, **`59,618` rays (`24.45%`) at `r>1550`**, `r_max=3231.6`.
- **`merged_full_r_50_50`** (`curlwind merge --balance --z-range 15308 15564`): **`67,270` rays / `746,667` crossings**, **`26,314` rays (`39.12%`) at `r>1550`**.
- **Complementary GT coverage**: `r≤1550` (`n=2,281`) union **`607` (`26.61%`)** (`off=101`, `cw=599`, `shared=93`); `r>1550` (`n=148`) union **`31` (`20.95%`)** (`shared=5`: both `100%` exact, **`cw MAE=0.141` vs `off MAE=0.244`**); `ALL` (`n=2,429`) union **`638` (`26.27%`)**.
- **Shared intersection (`ALL`, `n=98`)**: Official 7-GPU leads exact integer % (`94.9%` vs `88.8%`; both `100%` within `±1`), while equal-ray-budget coverage (`N=36,720`, 3 seeds) favors `curlwind` **`9.43% ± 2.43%` vs `4.98%` (`1.89×`)**.

![Fair Confound-Controlled PHercParis4 Comparison](docs/figures/fig7_phercparis4_vs_neural.png)

### 2. Unmodified `fit_spiral.py` CLI — `10,000` Steps × 3 Seeds ([`benchmarks/results_fit_spiral_cli.json`](benchmarks/results_fit_spiral_cli.json))

All 5 `winding_model` conditions share identical `object_store_digest` (`44a11b0d...`); `0.0` `nonfinite_grad_steps` across `180,000` iterations (`lr=3e-5`, zero patches/PCLs/fibers/tracks):

| Condition (`10,000` steps, **3 seeds**) | `r≤1550` MAE / Exact | `r>1550` MAE | `ALL` MAE / P95 | `ALL` Exact / ±1 / Ratio | `Δw≥16` MAE / Exact / ±1 | `shell_err` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | `1.391±0.036` / `26.16%` | **`0.475±0.015`** | `1.335±0.033` / **`3.405`** | `28.35%` / `45.07%` / `1.086` | `2.145` / `5.9%` / `15.7%` | `0.953` |
| **`official_7gpu_neural`** | `1.375±0.027` / `31.46%` | `0.654±0.022` | `1.331±0.024` / `4.256` | `32.99%` / `50.51%` / `1.060` | `2.203` / `4.7%` / `14.1%` | `0.789` |
| **`curlwind_v051`** (`r≤1550`) | `1.440±0.041` / `29.75%` | `1.016±0.002` | `1.414±0.038` / `4.630` | `30.57%` / `49.91%` / `1.059` | `2.218` / `8.7%` / `20.6%` | **`0.747`** |
| **`curlwind_full_r`** (CPU-only, `r≤3250`) | `1.369±0.053` / `31.07%` | `0.682±0.010` *(−32.9%)* | `1.327±0.049` / `4.525` | `32.98%` / `53.60%` / `1.051` | `2.085` / **`10.4%`** / **`28.3%`** | `0.769` |
| **`merged_50_50`** (`Official+v051`) | `1.363±0.033` / **`32.70%`** | `0.688±0.020` | `1.322±0.030` / `4.611` | **`34.20%`** / `53.37%` / `1.051` | `2.124` / `8.7%` / `23.0%` | `0.845` |
| **`merged_full_r_50_50`** (`Official+full r`) | **`1.327±0.037`** / `32.11%` | `0.669±0.019` | **`1.286±0.034`** / `4.399` | `34.05%` / **`54.58%`** / **`1.049`** | **`2.044`** / `8.5%` / `26.6%` | `0.837` |

### 3. Full Production-Budget `30,000`-Step `fit_spiral.py` CLI (`seed=0`, zero patches, [`benchmarks/results_fit_spiral_cli_30k.json`](benchmarks/results_fit_spiral_cli_30k.json))

| Condition (`30,000` steps, `s=0`) | `dr_final` | `ALL` MAE / MED / P95 | `ALL` Exact / ±1 / Ratio | `Δw≥16` Exact | `\|err\|>4` (`cid=16`) | `shell_err` / `sym_dir` | Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`grad_mag`** (dense) | **`18.858`** | **`0.837`** / **`0.642`** / **`2.503`** | `42.65%` / **`66.45%`** / **`1.018`** | `30.1%` | **`0`** | `1.051` / **`1.620`** | `1,192.6 s` |
| **`official_7gpu_neural`** | `17.085` | `1.322` / `0.885` / `4.888` | `34.95%` / `53.60%` / `1.050` | `7.8%` | `167` | `0.684` / `2.116` | `1,397.5 s` |
| **`merged_full_r_50_50`** | `17.086` | `1.405` / `0.771` / `6.273` | `37.26%` / `60.02%` / `1.037` | `14.4%` | `224` | **`0.572`** / `2.129` | `1,502.9 s` |
| **`curlwind_full_r`** (CPU-only) | `17.218` | `1.541` / `0.648` / `7.970` | **`42.86%`** / `62.70%` / `1.028` | **`34.8%`** | `249` | `0.579` / `1.870` | `1,405.4 s` |

**Radial breakdown (`r_min` of pair, MAE / MED / P95):**

| Condition | `[0, 600)` (`n=1,247`, core) | `[600, 1000)` (`n=611`) | `[1000, 1550)` (`n=423`) | `[1550, 3250]` (`n=148`) |
| :--- | :---: | :---: | :---: | :---: |
| **`grad_mag`** | **`0.847`** / `0.650` / **`2.64`** | `0.805` / `0.691` / **`1.80`** | `0.958` / `0.717` / `2.85` | **`0.537`** / `0.311` / `2.04` |
| **`official_7gpu_neural`** | `1.917` / `1.452` / `6.08` | `0.903` / `0.828` / `1.99` | `0.445` / **`0.309`** / `1.45` | `0.541` / `0.406` / **`1.66`** |
| **`merged_full_r_50_50`** | `2.119` / `1.135` / `8.18` | `0.832` / `0.773` / `1.97` | **`0.435`** / `0.324` / **`1.30`** | **`0.535`** / `0.361` / `1.84` |
| **`curlwind_full_r`** | `2.402` / `1.024` / `10.57` | **`0.730`** / **`0.619`** / `1.85` | `0.505` / `0.380` / `1.35` | `0.589` / **`0.237`** / `2.33` |

**Honest takeaway**: At `30k` steps without patches, dense **`grad_mag`** wins overall MAE (`0.837`) and P95 (`2.503`) with `0` outliers `>4`. **100% of `|err| > 4` outliers** across ALL three `winding_model` stores (`167`/`224`/`249`) sit inside a single unanchored inner-core collection **`cid=16` (`r < 600`)**. Outside the core (`[1000, 1550)`), **`merged_full_r_50_50` (`0.435`)** and **`curlwind_full_r` (`0.505`)** cut error by **`~2×`** vs `grad_mag` (`0.958`), and `curlwind_full_r` leads exact integer accuracy (**`42.86%`**, **`34.8%`** on `Δw≥16`) and `shell_err` (**`0.579 vx`** vs `1.051 vx`).

### 4. Multi-Scroll Blind Benchmarks ([`benchmarks/results.json`](benchmarks/results.json))

| Scroll / Region (Modality, Blind Centerline) | Key Result (`curlwind v0.4.0+`) |
| :--- | :--- |
| **`PHerc0139 R2 pinch`** (`ct+m7`, affine umb) | **`96.92%`** exact Δw, **`0.44%`** off-by-1+ (vs `1.90%` raw); RTX 4060 fit `0.1410` (`all_pairs`) / `0.1770` (`villa_split`) |
| **`PHerc0139 R1 comp.`** (`ct+m7`, affine umb) | **`64.59%`** exact Δw (vs `48.38%` raw), `30.26%` off-by-1+ (vs `45.71%` raw) |
| **`PHerc0139` `1,024sl` (`9.59 mm`) streaming** | `57,078` rays / `255,133` crossings / `500k` `Δw=0` pairs, **`496.3 MiB` Peak RSS**, `588.3 rays/s`, `77.90%` exact Δw |
| **`PHerc1667 L2`** (`ct+lasagna`, 0 `m7`, blind `L5` umb) | **`99.11%`** exact Δw, **`0.68%`** off-by-1+ (vs `grad_mag` `26.25%` `<0.5`) |
| **`PHerc0211` First Letters** (3 modalities) | **`95.87%`** cross-modality agreement (`12,058 / 12,578` pairs); `100.0%` zero-curl (`ct+m7`), **`CW`** (`z=19.3`) |
| **`PHerc0332 L2`** (blind `ct+m7`) | `3,470` certified rays, **`89.11%`** zero-curl, **`628.6 rays/s`** on CPU |

---

## Core Idea: Discrete Winding Curl + CT Ghost-Sheet Guard

1. **Multi-cue polar extraction**: Per-z trilinear resampling (`~36×` lower peak RAM than full-box `float32`) + direct-to-polar `lasagna` v2 sampling (`~90×` lower RAM than dense Cartesian upsampling) + exact `(1/r) ∂f/∂θ` coherence-weighted TLS slope estimation.
2. **Order-preserving monotone DP tangential matching**: Exact 1D Needleman–Wunsch alignment across adjacent $\theta$ and $z$ rays with midpoint-slope prediction and ridge-bridge continuity checks.
3. **1-step, multi-step, and 3D corner Burgers vectors**: Following matched chains along $\pm\theta$ ($W_\theta=3$) and $\pm z$ ($W_z=2$) gives $B = (j_2 - j_1) - 1$; $B = 0$ preserves wide physical air voids while $B \neq 0$ vetoes dislocations immediately (`conf = 0.05`).
4. **Peak-referenced CT interior ghost-sheet guard**: Checks wide radial edges (`≥ 1.15 × d_rad`) for tangentially persistent papyrus-bright CT ridges missed by the primary predictor (`≤ 0.25`), while keeping `Δw=0` tangential chains decoupled.

![Discrete Burgers-Vector Loop Closure & CT Ghost Guard on Real PHerc0139 R1](docs/figures/fig1_burgers_loop_closure.png)

---

## Quickstart & CLI

```bash
pip install -e ".[dev]"
pytest -v                       # 36 passed, 4 skipped CPU (40/40 incl. CUDA+villa)

# Merge multiple native winding_inference_crossings v1 stores (balanced 50/50 + axial ROI filter)
curlwind merge --stores official_store curlwind_store --balance --z-range 15308 15564 --seed 0 --out outputs/merged_50_50

# Constant-memory streaming extraction -> verified multi-shard v1 store + VC3D v1 pcls.json + same_winding_pairs.npz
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

Additional figures (`fig2`–`fig6`, `fig8`, `fig9`) live in [`docs/figures/`](docs/figures/). Reproducibility scripts: [`scripts/fetch_villa_official.py`](scripts/fetch_villa_official.py), [`scripts/setup_villa_wsl2.sh`](scripts/setup_villa_wsl2.sh), [`scripts/colab_fetch_phercparis4.py`](scripts/colab_fetch_phercparis4.py), [`benchmarks/run_fit_spiral_wsl2.py`](benchmarks/run_fit_spiral_wsl2.py).

---

## Honest Limitations

- **Zero-patch `30,000`-step runs & unanchored inner core**: Multi-seed `30,000`-step runs *with* verified inner-core patch anchors (or hybrid `winding_model` + `grad_mag` weighting to suppress `cid=16` over-counting) remain future work.
- **Severe `m7` sheet mergers (`PHerc0139 R1`)**: Tight `4–6 vx` mergers that fuse two wraps into a single peak with no interior CT trough remain an irreducible detection bottleneck without retraining `m7` (`64.59%` exact vs `48.38%` raw).
- **CT ghost-sheet guard precision vs recall (`PHerc0139 R2`)**: Conservative guard flags bright non-recto debris ridges (`4.86%` combined flag precision) to push `off-by-1+` down to `0.44%`. Pass `enable_ct_ghost_guard=False` when clean-region recall is preferred.
- **Blind `spiral_outward_sense` abstention**: Hardened `CW`/`ACW` eliminates false positives (`0/5`) by abstaining (`UNKNOWN`) on heavily crushed regions (`PHercParis4`, `PHerc0139_R2`, `PHerc0332`) and off-center pyramid axes (`PHerc1667`).
- **Blind zero-patch `PHerc0211` RK4 + `ink_9um`**: Tightens sheet spread (`-31.3%`) but stays `~147–154 vx` off-wrap without patch anchors (`ink_9um r ≈ 0`).

## License

MIT License © 2026 Lishishui.
