# curlwind

**Scale-invariant discrete Burgers-vector loop-closure generator for Vesuvius Challenge `spiral-fitting` relative-winding constraints.**

`curlwind` targets **Vesuvius Challenge 2026 Open Problem #4** (*Automated Winding Constraints for `spiral-fitting`*). It runs **zero-training, CPU-only** at **690–1,310 rays/s** across three input modalities (`ct+m7`, `ct+lasagna`, and `ct-only`), pinpoints sheet mergers, compressed dropouts, and split-sheet double-counts **without ground truth**, splits rays cleanly at topological defects instead of discarding whole rays or chopping valid wide air gaps, and exports **byte-for-byte native `winding_inference_crossings` v1** stores directly consumable by `ScrollPrize/villa/spiral-fitting/winding_supervision.py` alongside VC3D point collections.

---

## Core Idea: Discrete Winding Curl (Burgers Vector)

1D peak-picking along polar rays $(z, \theta, r)$ fails silently whenever a sheet disappears in a compressed region or splits into a double peak: the off-by-1 error corrupts every multi-wrap pair crossing the defect. Conversely, naive 1D spacing gates (`|r_{k+1} - r_k| / d_local`) **falsely shatter clean physical air gaps** (such as the 40–55 vx gaps on `PHerc1667`), severing long-range connectivity needed by global winding solvers.

`curlwind` resolves both failure modes using topological loop closure on the cylindrical lattice $(z, \theta, r)$:

1. **Multi-cue polar extraction**: Resamples CT plus optional `m7` surface probability or `lasagna` v2 (`cos`, `grad_mag`, `nx`, `ny`), estimates local tangent slopes via isotropic coherence-weighted TLS minor eigenvectors (blended with `lasagna` normals when present), and extracts sub-voxel parabolic sheet crossings.
2. **Order-preserving monotone DP tangential matching**: Matches crossings across adjacent $\theta$ and $z$ rays via exact 1D Needleman–Wunsch alignment with midpoint-slope prediction and ridge-bridge continuity checks (enforcing non-crossing order).
3. **1-step, multi-step, and 3D corner Burgers vectors**: For every elementary radial edge $e = (z, \theta, k \to k+1)$, follows matched chains along $\pm\theta$ (up to $W_\theta=3$ steps) and $\pm z$ (up to $W_z=2$ steps). On every neighbor ray where both endpoint chains land at $(j_1, j_2)$:
   $$B = (j_2 - j_1) - 1$$
   - $B = 0$: **curl-free closed plaquette** — even across a 45-voxel wide physical air gap.
   - $B \neq 0$: **topological dislocation** (missed sheet / merger / split-sheet peak), vetoed immediately (`conf = 0.05`) without ground truth.
   - 3D $(\theta, z)$ corner commutativity checks 4-ray squares for non-commuting sheet jumps.
4. **Defect-guided ray splitting & same-winding chains**: Splits each ray only at defective edges (retaining contiguous certified sub-rays with ascending relative levels `0, 1, ..., L-1`) and extracts zero-curl same-winding tangential chains (`Δw = 0`).

![Discrete Burgers-Vector Loop Closure on Real PHerc0139 R1](docs/figures/fig1_burgers_loop_closure.png)

---

## Real-Scroll Benchmarks (4 Herculaneum Scrolls, 3 Modalities)

All benchmarks run **100% blind to ground-truth meshes** during inference (meshes are used solely to evaluate accuracy and, for `PHerc0139`/`PHerc1667`, to define a smooth linear scroll centerline when no umbilicus JSON is published). Every reported metric comes verbatim from [`benchmarks/results.json`](benchmarks/results.json).

### 1. Pairwise Relative-Winding Accuracy vs Baselines (`τ = 0.75`)

| Region (Modality) | Method | Pairs | Exact Int Δw % ↑ | \|err\| < 0.5 % ↑ | Off-by-1+ % ↓ | Long Δw ≥ 3 % ↑ | MAE (wraps) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** (`ct+m7`) | `raw_1d_peaks` | 20,701 | 92.44% | 91.61% | 4.43% | 87.79% | 0.2122 |
| | `spacing_gate_1d` | 12,165 | 93.81% | 94.16% | 3.49% | 86.95% | 0.1739 |
| | `drop_whole_ray` | 5,942 | 94.45% | 93.23% | 1.46% | 89.25% | 0.2110 |
| | **`curlwind` (ours)** | **18,628** | **95.80%** | **95.02%** | **0.90%** | **92.04%** | **0.1740** |
| **PHerc0139 R2 pinch** (`ct-only`) | `raw_1d_peaks` | 24,151 | 56.99% | 61.04% | 21.55% | 39.90% | 0.4741 |
| | **`curlwind` (ours)** | **7,145** | **63.75%** | **68.66%** | **15.16%** | **25.10%** | **0.4005** |
| **PHerc0139 R1 comp.** (`ct+m7`) | `raw_1d_peaks` | 4,453 | 76.15% | 76.29% | 21.51% | 52.43% | 0.3420 |
| | `spacing_gate_1d` | 3,452 | 81.96% | 82.13% | 15.85% | 70.33% | 0.2904 |
| | `drop_whole_ray` | 1,427 | 77.86% | 78.00% | 19.13% | 40.69% | 0.3300 |
| | **`curlwind` (ours)** | **3,600** | **83.43%** | **83.42%** | **14.78%** | **54.99%** | **0.2796** |
| **PHerc0139 R1 comp.** (`ct-only`) | `raw_1d_peaks` | 4,593 | 66.60% | 66.43% | 18.22% | 43.54% | 0.4381 |
| | **`curlwind` (ours)** | **1,523** | **80.04%** | **81.09%** | **7.88%** | **40.45%** | **0.2958** |
| **PHerc1667 L2** (`ct+lasagna`, 0 `m7`) | `grad_mag_integral` (legacy) | 23,745 | — | 26.24% | 58.90% | 3.41% | 1.1535 |
| | `raw_1d_peaks` | 23,745 | 90.83% | 90.60% | 8.09% | 86.93% | 0.1948 |
| | `spacing_gate_1d` | 7,514 | 98.17% | 97.66% | 1.17% | 96.88% | 0.1257 |
| | `drop_whole_ray` | 9,440 | 98.30% | 98.27% | 1.39% | 97.53% | 0.1223 |
| | **`curlwind` (ours)** | **17,177** | **98.58%** | **98.37%** | **1.06%** | **97.67%** | **0.1242** |

At higher confidence (`τ = 0.92`), `curlwind` reaches **99.42% exact Δw (0.34% off-by-1+, 14,903 pairs)** on `PHerc1667` and **95.96% exact Δw (0.65% off-by-1+, 17,876 pairs)** on `PHerc0139 R2`.

### 2. Blind Topological Defect Detection (No Ground Truth)

| Region | Bad-Edge Rate | 1D Spacing AUROC | Burgers Topology AUROC | `curlwind` AUROC | `\|B\| > 0` Flag Precision |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `PHerc0139 R2 pinch` (`ct+m7`) | 4.98% | 0.4885 | **0.7635** | 0.6966 | **86.62%** (142 flagged) |
| `PHerc0139 R1 comp.` (`ct+m7`) | 12.13% | 0.6509 | 0.6891 | **0.7138** | **96.30%** (108 flagged) |
| `PHerc1667 L2` (`ct+lasagna`) | 4.50% | 0.7438 | 0.8708 | **0.8823** | **55.33%** (300 flagged, 57.2% recall) |

![PHerc0139 Quantitative Ablations](docs/figures/fig2_pherc0139_benchmarks.png)

![PHerc1667 Zero-Curl Air-Gap Preservation](docs/figures/fig3_pherc1667_lasagna.png)

### 3. End-to-End Downstream Global Winding-Field Fit (`spiral-fitting` Huber Loss, `δ = 0.25`)

Using a smooth cylindrical winding field $W(z, \theta, r)$ fitted by L-BFGS-B on the exact Huber relative-winding pair loss from `villa/spiral-fitting/winding_supervision.py` (plus balanced same-winding tangential strip constraints `L_rel + 1.5 * L_same`), evaluated after subtracting one global scalar offset $W_0$:

| Region | Method | MAE (wraps) ↓ | P95 (wraps) ↓ | \|err\| ≤ 0.25 ↑ | \|err\| ≤ 0.50 ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **PHerc0139 R2 pinch** | `raw_1d_radial_only` | 0.6562 | 1.6006 | 23.2% | 41.2% |
| | `raw_1d_plus_raw_same` | 0.2603 | 0.6029 | 54.8% | 88.0% |
| | `spacing_gate_1d_plus_raw_same` | 0.2569 | 0.6511 | 55.9% | 85.0% |
| | **`curlwind_full`** | **0.2259** | **0.5205** | **58.2%** | **94.2%** |
| **PHerc0139 R1 comp.** | `raw_1d_radial_only` | 0.9549 | 2.4808 | 20.9% | 37.4% |
| | `raw_1d_plus_raw_same` | 0.3324 | 0.7816 | 43.2% | 75.3% |
| | `spacing_gate_1d_plus_raw_same` | 0.4569 | 1.2053 | 34.9% | 63.8% |
| | **`curlwind_full`** | **0.2868** | **0.7073** | **51.8%** | **81.9%** |
| **PHerc1667 L2 (`ct+lasagna`)** | `raw_1d_radial_only` | 1.2864 | 3.0450 | 10.6% | 22.3% |
| | `raw_1d_plus_raw_same` | **0.1622** | **0.4879** | 77.8% | **95.3%** |
| | `spacing_gate_1d_plus_raw_same` | 0.2682 | 0.5926 | 48.7% | 89.5% |
| | **`curlwind_full`** | 0.1660 | 0.5243 | **78.5%** | 94.5% |

![Downstream Global Winding-Field Fit](docs/figures/fig4_downstream_winding_fit.png)

### 4. Cross-Scroll Generalization (`PHerc0211` & Blind `PHerc0332`)

- **`PHerc0211` (First Letters scroll, 9.362 µm, 3 modalities on the same physical slab)**: zero-curl edge rate = **98.89%** (`ct+m7`, 6,172 crossings), **97.49%** (`ct+lasagna`, 6,482 crossings), **73.17%** (`ct-only`, 5,579 crossings). Blind cross-modality agreement between independent `ct+m7` and `ct+lasagna` certified pairs = **79.99%** (19,584 / 24,483 shared pairs).
- **`PHerc0332` (2.399 µm L2, unannotated blind scroll, `ct+m7`)**: 2,600 certified rays, 14,700 crossings, **88.50% zero-curl**, **691.1 rays/s** on CPU (1.53 s total), native `winding_inference_crossings` v1 store verified (`num_inward_rays = 0`).

![Cross-Scroll Generalization: PHerc0211 & PHerc0332](docs/figures/fig5_generalization_pherc0211_0332.png)

### Throughput & Native `villa/spiral-fitting` Store Verification

| Benchmark | Slab `(Nz, Nθ, Nr)` | CPU Time | Throughput | Certified Rays | Crossings | `villa` Store Valid |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `PHerc0139 R2` (`ct+m7`) | `(16, 107, 421)` | 1.64 s | 1,047 rays/s | 2,999 | 21,006 | `True` (0 inward) |
| `PHerc0139 R1` (`ct+m7`) | `(16, 88, 421)` | 1.18 s | 1,197 rays/s | 2,226 | 15,023 | `True` (0 inward) |
| `PHerc1667 L2` (`ct+lasagna`) | `(17, 65, 651)` | 0.84 s | 1,313 rays/s | 1,565 | 9,405 | `True` (0 inward) |
| `PHerc0332 L2` (`ct+m7`) | `(12, 88, 761)` | 1.53 s | 691 rays/s | 2,600 | 14,700 | `True` (0 inward) |

---

## Quickstart & `villa/spiral-fitting` Integration

```bash
pip install -e ".[dev]"
pytest -v                       # 9/9 unit + villa contract tests
python benchmarks/run_real_benchmarks.py
python benchmarks/make_figures.py
curlwind verify outputs/stores/pherc1667_lasagna
```

Exported stores conform byte-for-byte to `ScrollPrize/villa/spiral-fitting/winding_supervision.py` (`artifact_type: "winding_inference_crossings"`, `format_version: 1`, `coordinate_order: "zyx"`, SHA-256 per-array checksums, canonical JSON manifest `fingerprint`, outward `ray_orientation == +1.0`), so they drop directly into `fit_spiral.py`:

```json
{
  "dense_spacing_mode": "winding_model",
  "winding_inference": "/path/to/outputs/stores/pherc1667_lasagna"
}
```

VC3D point-collection JSON files (`*_pcls.json`, containing both relative-winding `wind_a` rays and same-winding tracks without `wind_a`) are exported alongside each store.

---

## Honest Limitations

- **Wide coordinated dropouts**: If `m7` or `lasagna` misses the same sheet coherently across *every* ray inside the Burgers window (`W_θ=3`, `W_z=2`), the local Burgers curl vanishes (`B=0`) and the missed sheet passes undetected — reflected directly in `PHerc0139 R1`'s remaining `14.78%` off-by-1+ error rate.
- **Extreme `ct-only` haze**: Without `m7` or `lasagna`, raw CT peak picking degrades sharply; while `curlwind` improves exact Δw (+6.8 pts on R2, +13.4 pts on R1), `ct-only` long-range span accuracy drops when rays split frequently around noisy ridges.
- **Radial-only vs two-component fitting**: Relative radial pairs alone leave a $f(z, \theta)$ surface-phase nullspace; `curlwind` addresses this by emitting both certified radial rays and zero-curl same-winding chains.
- **Not yet tested inside full GPU `fit_spiral.py`**: Compatibility is verified byte-for-byte against `winding_supervision.py` (exact manifest/digest/checksum/`ray_orientation` port) and our CPU L-BFGS-B Huber surrogate, not yet end-to-end inside a full `villa` PyTorch/Triton GPU scroll run.
- **Minor `PHerc1667` fit gap**: In `PHerc1667` downstream fit, `raw_1d_plus_raw_same` slightly edges `curlwind_full` on `MAE` (`0.1622` vs `0.1660`) and `≤0.50` (`95.3%` vs `94.5%`), while `curlwind_full` leads on `≤0.25` (`78.5%` vs `77.8%`) and cuts pairwise `off-by-1+` errors by `7.6×` (`8.09%` → `1.06%`).

---

## Repository Layout

- `src/curlwind/io_s3.py` — Pure-Python chunked S3 Zarr v2 reader (uncompressed + Blosc zstd/lz4), `lasagna` v2 decoder, umbilicus & `tifxyz` loaders (no C++ `vc_reader` required).
- `src/curlwind/polar.py` — Cylindrical slab resampler & isotropic coherence-weighted TLS minor-eigenvector slopes.
- `src/curlwind/detector.py` — Multi-cue ridge score (`ct+m7`, `ct+lasagna`, `ct-only`), local period estimator, sub-voxel parabolic peak extraction.
- `src/curlwind/topology.py` — Needleman–Wunsch DP tangential matcher, discrete 1-step/multi-step/3D-corner Burgers field, scale-invariant certification, defect-guided splitting, same-winding track/pair builders.
- `src/curlwind/export_villa.py` — Native `winding_inference_crossings` v1 exporter, pure-NumPy contract verifier, VC3D point-collection JSON exporter.
- `src/curlwind/winding_fit.py` — Downstream L-BFGS-B cylindrical winding-field fitter (Huber loss `δ = 0.25`).
- `benchmarks/` — Reproducible 4-scroll benchmark suite (`run_real_benchmarks.py`, `results.json`) and figure generator (`make_figures.py`).
- `tests/` — 9 unit & contract tests (synthetic tilted scrolls, wide air-gap invariance, injected dropouts/spurious peaks, `lasagna` decoding, SHA-256 & fingerprint tamper checks).

## License

MIT License © 2026 Lishishui.
