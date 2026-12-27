# AGENTS.md — `curlwind` Handoff Guide

> Updated 2026-12-27 (`v0.6.1`). Read this before modifying `f:\ai\test\curlwind`.

## 1. Project Summary

- **Purpose**: Vesuvius Challenge 2026 Open Problem #4 (*Automated Winding Constraints for `spiral-fitting`*) — zero-training, CPU-only, constant-memory streaming, 100%-blind-centerline discrete Burgers-vector + CT ghost-sheet guard relative-winding generator, verified unmodified against official `ScrollPrize/villa/spiral-fitting/winding_supervision.py::WindingInferenceStore`, unmodified `ScrollPrize/villa` (`54e1f07`) `fit_spiral.py` CLI (WSL2 Ubuntu 24.04 + compiled C++ `vc_object_store`/`vc_reader`/`vc_spiral` + Linux Triton `3.6.0`), and `volume-cartographer/core/src/PointCollections.cpp` v1.
- **GitHub**: `https://github.com/Lishishui/curlwind` (MIT, `v0.6.1`).
- **Parent workspace boundary**: Operate only inside `f:\ai\test\curlwind\`. Reads `f:\ai\test\sheetlock\data_cache\` strictly read-only as fallback cache. Never commit `data_cache/`, `outputs/`, or `_scratch/`.

## 2. Key Modules & Scripts

| Path | Role |
| :--- | :--- |
| `scripts/setup_villa_wsl2.sh` | Portable WSL2 Ubuntu setup script building pinned `ScrollPrize/villa` (`54e1f07`) C++ `vc_reader`, `vc_object_store`, `vc_spiral`, PyTorch `2.11.0+cu128`, and Triton `3.6.0` (default `-j2` safe for 8 GiB VMs) |
| `scripts/plot_fig9_fit_spiral_cli.py` | Renders `docs/figures/fig9_fit_spiral_cli_e2e.png` from `benchmarks/results_fit_spiral_cli.json` |
| `scripts/fetch_villa_official.py` | One-command reproducible fetcher for pinned `ScrollPrize/villa` (`54e1f07`) pure-PyTorch modules (incl. `lazy_moment_adamw.py`) with SHA-256 verification into `_scratch/villa_official/` |
| `src/curlwind/io_s3.py` | S3 Zarr v2 reader, `lasagna` v2 decoder, direct-to-polar `sample_lasagna_to_polar` (`90×` less RAM), `load_transformed_umbilicus` (`3×4` affine), `estimate_umbilicus_from_pyramid` (`L5` blind centroid) |
| `src/curlwind/polar.py` | Cylindrical slab resampler, exact `(1/r) ∂f/∂θ` isotropic TLS minor-eigenvector slopes, `lasagna` normal blending, hardened `v0.5.1` blind `estimate_spiral_outward_sense` (z-block bootstrap SE, `ring_agreement >= 0.70`, `[0.3d, 3.0d]` physical pitch range, `reject_reason`) |
| `src/curlwind/detector.py` | Unified `ct+m7` / `ct+lasagna` / `ct-only` score, modality-aware `min_sep_frac` (`0.40` / `0.55`), FFT period estimator, sub-voxel parabolic peaks |
| `src/curlwind/topology.py` | Monotone DP matching, 1-step/multi-step/3D-corner Burgers vectors, CT interior ghost-sheet guard, scale-invariant certification (`τ=0.75`), decoupled `Δw=0` chains with `theta_wraps` seam-closing & `z_core_range` streaming ownership |
| `src/curlwind/streaming.py` | Overlapping Z-tile constant-memory streaming (`extract_streaming`), round-robin multi-tile `pcls.json` tracks, dense `same_winding_pairs.npz` export, multi-shard v1 export |
| `src/curlwind/export_villa.py` | Single-/multi-shard `winding_inference_crossings` v1 exporter, verifier (`VerifiedCrossingStore`, `seed_winding`), and `merge_winding_inference_stores` (`balance` / `weights` / `--max-rays-per-shard`); VC3D `PointCollections.cpp` v1 exporter & `validate_vc3d_point_collections` (700/700 verified in C++ `vc_object_store`) |
| `src/curlwind/gpu_fit.py` | PyTorch CUDA GPU `spiral-fitting` validator (`fit_winding_field_gpu_from_store`) supporting `loss_mode="all_pairs"` (`δ=0.25`) and official `"villa_split"` (`[3, 15]` + `Δw=1`, `δ=0.5`) plus `same_winding_npz` |
| `src/curlwind/cli.py` | `curlwind extract` (streaming & monolithic now both use direct polar `sample_lasagna_to_polar`), `curlwind merge` (`--balance` / `--weights`), and `curlwind verify` |
| `src/curlwind/winding_fit.py` | Downstream CPU L-BFGS-B Huber (`δ=0.25`) cylindrical winding-field fitter |
| `benchmarks/` | `run_real_benchmarks.py`, `run_streaming_1024.py`, `run_gpu_spiral_fit.py`, `run_phercparis4_benchmark.py`, `run_phercparis4_fair_eval.py`, `run_official_villa_rk4_v051.py`, `run_fit_spiral_wsl2.py`, `results_fit_spiral_cli.json`, `make_figures.py`, `make_figures_v050.py` (`docs/figures/fig1..fig9.png`) |
| `tests/` | 32 CPU tests + 4 CUDA/villa tests (`test_v030.py`, `test_v040.py`, `test_v050.py`, `test_v061.py`, `test_villa_contract.py`, `test_synthetic_topology.py`, `test_lasagna_decode.py`) |

## 3. Commands

- Fetch pinned official `villa` modules: `.venv\Scripts\python.exe scripts\fetch_villa_official.py`
- CPU tests: `.venv\Scripts\pytest.exe -v tests` (32 passed, 4 skipped)
- Full CUDA + official `villa` test suite: `$env:PYTHONPATH='src'; $env:FIT_SPIRAL_TRITON='0'; f:\ai\test\sheetlock\.venv\Scripts\python.exe -m pytest -v tests` (36 passed)
- Fair `PHercParis4` intersection / density-matched / 5-scroll sense eval: `.venv\Scripts\python.exe benchmarks\run_phercparis4_fair_eval.py`
- 3-seed official `villa` RK4 + `LazyMomentAdamW` sweep (`r_max=3200`, 4 conditions incl. 50/50 merged): `f:\ai\test\sheetlock\.venv\Scripts\python.exe benchmarks\run_official_villa_rk4_v051.py --steps 2000 --base-lr 3e-4 --seeds 0 1 2 --log-every 400`
- Regenerate `fig7`/`fig8`: `.venv\Scripts\python.exe benchmarks\make_figures_v050.py`
- WSL2 unmodified `fit_spiral.py` CLI (`v0.6.1`, 3 seeds `0, 1, 2` × `10,000` steps, `lr=3e-5`, `0` nonfinite grads, `21.4 it/s`, `~2.3 GiB` VRAM on RTX 4060, `pcls.json` `700/700` C++ `vc_object_store` OK): `merged_50_50` MAE **`1.363±0.033`** (`r≤1550`) / **`1.322±0.030`** (`ALL`), exact **`32.70%` / `34.20%`**, `±1` **`51.83%` / `53.37%`**, ratio **`1.054` / `1.051`**; `official_7gpu_neural` MAE `1.375±0.027` / `1.331±0.024`; `grad_mag` P95 **`3.437` / `3.405`**, `r>1550` **`0.475`**; `curlwind_v051` `r≤1550` `1.440±0.041`, `r>1550` `1.016±0.002` (0 rays `r>1550`), `shell_err` **`0.747 vx`**.
- Regenerate `fig9`: `.venv\Scripts\python.exe scripts\plot_fig9_fit_spiral_cli.py`
