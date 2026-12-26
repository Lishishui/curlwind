# AGENTS.md — `curlwind` Handoff Guide

> Updated 2026-12-26 (`v0.5.0`). Read this before modifying `f:\ai\test\curlwind`.

## 1. Project Summary

- **Purpose**: Vesuvius Challenge 2026 Open Problem #4 (*Automated Winding Constraints for `spiral-fitting`*) — zero-training, CPU-only, constant-memory streaming, 100%-blind-centerline discrete Burgers-vector + CT ghost-sheet guard relative-winding generator, verified unmodified against official `ScrollPrize/villa/spiral-fitting/winding_supervision.py::WindingInferenceStore`, unmodified `ScrollPrize/villa` (`54e1f07`) diffeomorphic RK4 `SpiralAndTransform`, and `volume-cartographer/core/src/PointCollections.cpp` v1.
- **GitHub**: `https://github.com/Lishishui/curlwind` (MIT, `v0.5.0`).
- **Parent workspace boundary**: Operate only inside `f:\ai\test\curlwind\`. Reads `f:\ai\test\sheetlock\data_cache\` strictly read-only as fallback cache. Never commit `data_cache/`, `outputs/`, or `_scratch/`.

## 2. Key Modules

| Path | Role |
| :--- | :--- |
| `src/curlwind/io_s3.py` | S3 Zarr v2 reader, `lasagna` v2 decoder, direct-to-polar `sample_lasagna_to_polar` (`90×` less RAM), `load_transformed_umbilicus` (`3×4` affine), `estimate_umbilicus_from_pyramid` (`L5` blind centroid) |
| `src/curlwind/polar.py` | Cylindrical slab resampler, exact `(1/r) ∂f/∂θ` isotropic TLS minor-eigenvector slopes, `lasagna` normal blending, blind harmonic-debiased `estimate_spiral_outward_sense` (`CW`/`ACW`/`UNKNOWN`, `SpiralSenseEstimate`) |
| `src/curlwind/detector.py` | Unified `ct+m7` / `ct+lasagna` / `ct-only` score, modality-aware `min_sep_frac` (`0.40` / `0.55`), FFT period estimator, sub-voxel parabolic peaks |
| `src/curlwind/topology.py` | Monotone DP matching, 1-step/multi-step/3D-corner Burgers vectors, CT interior ghost-sheet guard, scale-invariant certification (`τ=0.75`), decoupled `Δw=0` chains with `theta_wraps` seam-closing & `z_core_range` streaming ownership |
| `src/curlwind/streaming.py` | Overlapping Z-tile constant-memory streaming (`extract_streaming`), round-robin multi-tile `pcls.json` tracks, dense `same_winding_pairs.npz` export, multi-shard v1 export |
| `src/curlwind/export_villa.py` | Single-/multi-shard `winding_inference_crossings` v1 exporter & verifier (`VerifiedCrossingStore`, optional `spiral_outward_sense` metadata, `num_eligible_delta3_rays`), VC3D `PointCollections.cpp` v1 exporter & `validate_vc3d_point_collections` |
| `src/curlwind/gpu_fit.py` | PyTorch CUDA GPU `spiral-fitting` validator (`fit_winding_field_gpu_from_store`) supporting `loss_mode="all_pairs"` (`δ=0.25`) and official `"villa_split"` (`[3, 15]` + `Δw=1`, `δ=0.5`) plus `same_winding_npz` |
| `src/curlwind/cli.py` | `curlwind extract` (immediate streaming branch, `--tile-z`, `--overlap-z`, modality-aware guide, blind `spiral_outward_sense` summary) and `curlwind verify` |
| `src/curlwind/winding_fit.py` | Downstream CPU L-BFGS-B Huber (`δ=0.25`) cylindrical winding-field fitter |
| `benchmarks/` | `run_real_benchmarks.py`, `run_streaming_1024.py`, `run_gpu_spiral_fit.py`, `run_phercparis4_benchmark.py`, `run_official_villa_rk4_fit.py`, `make_figures.py`, `make_figures_v050.py` (`docs/figures/fig1..fig8.png`) |
| `tests/` | 26 CPU tests + 3 CUDA/villa tests (`test_v030.py`, `test_v040.py`, `test_v050.py`, `test_villa_contract.py`, `test_synthetic_topology.py`, `test_lasagna_decode.py`) |

## 3. Commands

- CPU tests: `.venv\Scripts\pytest.exe -v tests` (26 passed, 3 skipped)
- Full CUDA + official `villa` test suite (via `sheetlock`'s CUDA venv): `$env:PYTHONPATH='src'; $env:FIT_SPIRAL_TRITON='0'; f:\ai\test\sheetlock\.venv\Scripts\python.exe -m pytest -v tests` (29 passed)
- 4-scroll benchmark: `.venv\Scripts\python.exe benchmarks\run_real_benchmarks.py`
- `PHercParis4` vs 7-GPU neural benchmark: `.venv\Scripts\python.exe benchmarks\run_phercparis4_benchmark.py`
- Unmodified official `villa` RK4 `SpiralAndTransform` CUDA benchmark: `f:\ai\test\sheetlock\.venv\Scripts\python.exe benchmarks\run_official_villa_rk4_fit.py`
- 1,024-slice streaming benchmark: `.venv\Scripts\python.exe benchmarks\run_streaming_1024.py`
- RTX 4060 GPU validation: `$env:PYTHONPATH='src;.'; f:\ai\test\sheetlock\.venv\Scripts\python.exe benchmarks\run_gpu_spiral_fit.py`
- Regenerate figures: `.venv\Scripts\python.exe benchmarks\make_figures.py` and `benchmarks\make_figures_v050.py`
- Verify exported store: `.venv\Scripts\curlwind.exe verify outputs\stores\pherc0139_1024sl_streaming`
