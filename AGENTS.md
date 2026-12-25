# AGENTS.md — `curlwind` Handoff Guide

> Updated 2026-12-25 (`v0.2.0`). Read this before modifying `f:\ai\test\curlwind`.

## 1. Project Summary

- **Purpose**: Vesuvius Challenge 2026 Open Problem #4 (*Automated Winding Constraints for `spiral-fitting`*) — zero-training, CPU-only, 100%-blind-centerline discrete Burgers-vector + CT ghost-sheet guard relative-winding generator.
- **GitHub**: `https://github.com/Lishishui/curlwind` (MIT, `v0.2.0`).
- **Parent workspace boundary**: Operate only inside `f:\ai\test\curlwind\`. Reads `f:\ai\test\sheetlock\data_cache\` strictly read-only as fallback cache.

## 2. Key Modules

| Path | Role |
| :--- | :--- |
| `src/curlwind/io_s3.py` | S3 Zarr v2 reader, `lasagna` v2 decoder, `load_transformed_umbilicus` (`3×4` affine), `estimate_umbilicus_from_pyramid` (`L5` blind centroid) |
| `src/curlwind/polar.py` | Cylindrical slab resampler, isotropic TLS minor-eigenvector slopes, `lasagna` normal blending |
| `src/curlwind/detector.py` | Unified `ct+m7` / `ct+lasagna` / `ct-only` score, FFT period estimator, sub-voxel parabolic peaks |
| `src/curlwind/topology.py` | Monotone DP matching, 1-step/multi-step/3D-corner Burgers vectors, peak-referenced CT interior ghost-sheet guard, scale-invariant certification (`τ=0.75`), `build_same_winding_pairs` |
| `src/curlwind/export_villa.py` | Single-/multi-shard `winding_inference_crossings` v1 exporter & pure-NumPy verifier + VC3D `pcls.json` |
| `src/curlwind/cli.py` | `curlwind extract` and `curlwind verify` commands |
| `src/curlwind/winding_fit.py` | Downstream L-BFGS-B Huber (`δ=0.25`) cylindrical winding-field fitter |
| `benchmarks/` | `run_real_benchmarks.py` (100% blind centerlines across 4 scrolls -> `results.json`) & `make_figures.py` (`docs/figures/fig1..fig5.png`) |
| `tests/` | 12 unit & contract tests (`pytest -v`) |

## 3. Commands

- `.venv\Scripts\pytest.exe -v`
- `.venv\Scripts\python.exe benchmarks\run_real_benchmarks.py`
- `.venv\Scripts\python.exe benchmarks\make_figures.py`
- `.venv\Scripts\curlwind.exe verify outputs\stores\pherc1667_lasagna`
