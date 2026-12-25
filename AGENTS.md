# AGENTS.md — `curlwind` Handoff Guide

> Updated 2026-12-25. Read this before modifying `f:\ai\test\curlwind`.

## 1. Project Summary

- **Purpose**: Vesuvius Challenge 2026 Open Problem #4 (*Automated Winding Constraints for `spiral-fitting`*) — zero-training, CPU-only, scale-invariant discrete Burgers-vector loop-closure generator for relative-winding rays & same-winding chains.
- **GitHub target**: `https://github.com/Lishishui/curlwind` (MIT, `v0.1.0`).
- **Parent workspace boundary**: Operate only inside `f:\ai\test\curlwind\`. Reads `f:\ai\test\sheetlock\data_cache\` strictly read-only as a fallback cache; never modifies `sheetlock/`.

## 2. Key Modules & Files

| Path | Role |
| :--- | :--- |
| `src/curlwind/io_s3.py` | S3 Zarr v2 reader (fallback caches), exact `lasagna` v2 uint8 decoder (`(u-128)/127`, `grad_mag`), `tifxyz`, umbilicus |
| `src/curlwind/polar.py` | Cylindrical slab resampler, isotropic TLS minor-eigenvector slopes, `lasagna` normal blending |
| `src/curlwind/detector.py` | Unified `ct+m7` / `ct+lasagna` / `ct-only` score, FFT autocorrelation period estimator, sub-voxel parabolic peaks |
| `src/curlwind/topology.py` | Monotone DP matching (`theta`, `z`), 1-step/multi-step/3D-corner Burgers vectors, scale-invariant certification (`τ=0.75`), defect-guided splitting, `build_same_winding_pairs` |
| `src/curlwind/export_villa.py` | Byte-for-byte `winding_inference_crossings` v1 exporter & pure-NumPy verifier + VC3D point collections JSON |
| `src/curlwind/winding_fit.py` | Downstream L-BFGS-B Huber (`δ=0.25`) cylindrical winding-field fitter |
| `benchmarks/run_real_benchmarks.py` | Reproducible 4-scroll benchmark (`PHerc0139`, `PHerc1667`, `PHerc0211`, `PHerc0332`) -> `benchmarks/results.json` |
| `benchmarks/make_figures.py` | Generates `docs/figures/fig1..fig5.png` (180 dpi) |
| `tests/` | 9 tests (`pytest -v`) |

## 3. Environment & Verification Commands

- Python venv: `.venv\Scripts\python.exe` (uv-managed Python 3.13)
- Run tests: `.venv\Scripts\pytest.exe -v`
- Run benchmarks: `.venv\Scripts\python.exe benchmarks\run_real_benchmarks.py`
- Generate figures: `.venv\Scripts\python.exe benchmarks\make_figures.py`
- Verify exported store: `.venv\Scripts\curlwind.exe verify outputs\stores\pherc1667_lasagna`
- Git local identity: `Lishishui` / `188437942+Lishishui@users.noreply.github.com`

## 4. Key Technical Decisions

1. **Scale-invariant Burgers-first confidence**: Hard 1D spacing gates (`rho < 0.58` or `> 1.55`) falsely split clean 45 vx air gaps on `PHerc1667` (hurting downstream fits). `curlwind` uses `B = (j2 - j1) - 1 == 0` as the primary invariant so zero-curl air gaps remain uncut, applying spacing guard only when closure is incomplete (`cfrac < 0.99`) and spacing is extreme.
2. **Smooth linear umbilicus + interpolated GT**: Per-slice centroids from sparse `w025` vertices jittered by ~45 vx in `z`; benchmarks fit a linear centerline over the slab `z` window and evaluate against `LinearNDInterpolator` GT wrap radii.
3. **Exact `villa` compatibility**: `export_villa.py` matches `ScrollPrize/villa/spiral-fitting/winding_supervision.py` canonical JSON SHA-256 digest, per-array checksums, `zyx` order, and outward `ray_orientation`.
4. **Ignored artifacts**: `.venv/`, `data_cache/`, `outputs/`, `pytest-of-*/` are gitignored and must never be committed.
