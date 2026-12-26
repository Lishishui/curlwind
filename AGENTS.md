# AGENTS.md — `curlwind` Handoff Guide

> Updated 2026-12-26 (`v0.3.0`). Read this before modifying `f:\ai\test\curlwind`.

## 1. Project Summary

- **Purpose**: Vesuvius Challenge 2026 Open Problem #4 (*Automated Winding Constraints for `spiral-fitting`*) — zero-training, CPU-only, constant-memory streaming, 100%-blind-centerline discrete Burgers-vector + CT ghost-sheet guard relative-winding generator, validated on RTX 4060 PyTorch CUDA.
- **GitHub**: `https://github.com/Lishishui/curlwind` (MIT, `v0.3.0`).
- **Parent workspace boundary**: Operate only inside `f:\ai\test\curlwind\`. Reads `f:\ai\test\sheetlock\data_cache\` strictly read-only as fallback cache. Never commit `data_cache/`, `outputs/`, or `_scratch/`.

## 2. Key Modules

| Path | Role |
| :--- | :--- |
| `src/curlwind/io_s3.py` | S3 Zarr v2 reader, `lasagna` v2 decoder, `load_transformed_umbilicus` (`3×4` affine), `estimate_umbilicus_from_pyramid` (`L5` blind centroid) |
| `src/curlwind/polar.py` | Cylindrical slab resampler, isotropic TLS minor-eigenvector slopes, `lasagna` normal blending |
| `src/curlwind/detector.py` | Unified `ct+m7` / `ct+lasagna` / `ct-only` score, modality-aware `min_sep_frac` (`0.40` / `0.55`), FFT period estimator, sub-voxel parabolic peaks |
| `src/curlwind/topology.py` | Monotone DP matching, 1-step/multi-step/3D-corner Burgers vectors, peak-referenced CT interior ghost-sheet guard, scale-invariant certification (`τ=0.75`), decoupled tangential `Δw=0` chains (`build_same_winding_pairs`, `extract_same_winding_tracks`) |
| `src/curlwind/streaming.py` | Overlapping Z-tile constant-memory streaming (`extract_streaming`), exact core ownership, per-tile `WorkingSetSize` telemetry, multi-shard v1 export |
| `src/curlwind/export_villa.py` | Single-/multi-shard `winding_inference_crossings` v1 exporter & pure-NumPy verifier (`VerifiedCrossingStore`) + VC3D `pcls.json` |
| `src/curlwind/gpu_fit.py` | PyTorch CUDA GPU `spiral-fitting` validator (`fit_winding_field_gpu_from_store`) optimizing exact Huber (`δ=0.25`) + smoothness + monotonicity directly from verified v1 stores |
| `src/curlwind/cli.py` | `curlwind extract` (supports `--tile-z`, `--overlap-z`) and `curlwind verify` commands |
| `src/curlwind/winding_fit.py` | Downstream CPU L-BFGS-B Huber (`δ=0.25`) cylindrical winding-field fitter |
| `benchmarks/` | `run_real_benchmarks.py` (4-scroll blind benchmark), `run_streaming_1024.py` (1,024-slice `PHerc0139` streaming), `run_gpu_spiral_fit.py` (RTX 4060 CUDA v1 store validation), `make_figures.py` (`docs/figures/fig1..fig6.png`) |
| `tests/` | 15 CPU tests (`test_v030.py`, `test_synthetic_topology.py`, etc.) + 1 CUDA GPU test (`test_gpu_fit_native_store_roundtrip`) |

## 3. Commands

- CPU tests: `.venv\Scripts\pytest.exe -v tests`
- CUDA GPU test (via `sheetlock`'s CUDA venv): `f:\ai\test\sheetlock\.venv\Scripts\python.exe -m pytest -v tests\test_v030.py -k gpu`
- 4-scroll benchmark: `.venv\Scripts\python.exe benchmarks\run_real_benchmarks.py`
- 1,024-slice streaming benchmark: `.venv\Scripts\python.exe benchmarks\run_streaming_1024.py`
- RTX 4060 GPU `spiral-fitting` validation: `$env:PYTHONPATH='src;.'; f:\ai\test\sheetlock\.venv\Scripts\python.exe benchmarks\run_gpu_spiral_fit.py`
- Regenerate all 6 figures: `.venv\Scripts\python.exe benchmarks\make_figures.py`
- Verify exported store: `.venv\Scripts\curlwind.exe verify outputs\stores\pherc0139_1024sl_streaming`
