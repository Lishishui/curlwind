"""Generate 6 high-DPI real-data figures for curlwind README and submission."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.run_real_benchmarks import (
    PHERC0139_TF_KEY,
    PHERC0139_UMB_KEY,
    PHERC1667_PYRAMID_L5,
    build_gt_ray_table,
)
from curlwind.detector import extract_ray_crossings
from curlwind.io_s3 import (
    S3ZarrVolume,
    estimate_umbilicus_from_pyramid,
    load_lasagna_slab,
    load_tifxyz,
    load_transformed_umbilicus,
    load_umbilicus,
)
from curlwind.polar import estimate_local_slopes, resample_to_polar
from curlwind.topology import (
    build_same_winding_pairs,
    certify_and_split_rays,
    compute_burgers_field,
)
from curlwind.winding_fit import evaluate_winding_field, fit_winding_field

FIG_DIR = ROOT / "docs" / "figures"
RESULTS_JSON = ROOT / "benchmarks" / "results.json"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.7,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "savefig.dpi": 180,
})

C_RAW = "#6b7280"
C_SPAC = "#d97706"
C_CW = "#0f766e"
C_DEF = "#dc2626"
C_GM = "#7c3aed"
C_GT = "#2563eb"


def _load_pherc0139():
    ct = S3ZarrVolume("PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0")
    m7 = S3ZarrVolume(
        "PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0"
    )
    meshes = {
        w: load_tifxyz(f"PHerc0139/segments/{s}/mesh/{s.split('-')[0]}-on-20250728140407-9.362um.tifxyz")
        for w, s in [
            (25, "20250108000000-w025_2025010863"),
            (26, "20250108000001-w026_2025010854"),
            (27, "20250108000002-w027_2025010845"),
            (28, "20250108000003-w028_2025010836"),
            (29, "20250108000004-w029_2025010827"),
            (30, "20250108000005-w030_2025010818"),
        ]
    }
    return ct, m7, meshes


def fig1_burgers_loop_closure(ct139, m7139, meshes139):
    """Real PHerc0139_R1 compressed region: CT+m7, Burgers defects, raw vs split rays."""
    z_vals = np.arange(5152, 5216, 4, dtype=np.float64)
    z0, z1, y0, y1, x0, x1 = int(z_vals[0]) - 2, int(z_vals[-1]) + 3, 3968, 4352, 2688, 3328
    umb = load_transformed_umbilicus(PHERC0139_UMB_KEY, PHERC0139_TF_KEY)
    slab = resample_to_polar(
        ct139.read_box(z0, z1, y0, y1, x0, x1),
        (z0, y0, x0),
        umb,
        z_values=z_vals,
        theta_start=1.14,
        theta_end=1.86,
        dtheta=0.008,
        r_start=595.0,
        r_end=810.0,
        dr=0.5,
        m7_box=m7139.read_box(z0, z1, y0, y1, x0, x1).astype(np.float32) / 255.0,
    )
    estimate_local_slopes(slab, source_field=slab.m7)
    gt = build_gt_ray_table(meshes139, slab)
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)
    cw_rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)

    iz = 6  # mid-slab z=5176
    ct_img = slab.ct[iz].T  # (Nr, Nt)
    m7_img = slab.m7[iz].T
    extent = [float(slab.thetas[0]), float(slab.thetas[-1]), float(slab.rs[0]), float(slab.rs[-1])]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), constrained_layout=True)

    # Panel (a): CT + m7 overlay + GT wrap curves
    ax = axes[0]
    ax.imshow(ct_img, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=15, vmax=185)
    ax.imshow(m7_img, origin="lower", aspect="auto", extent=extent, cmap="Blues", alpha=0.28, vmin=0.2, vmax=1.0)
    # Plot GT wraps
    for w in range(25, 31):
        xs_w, ys_w = [], []
        for it in range(slab.shape[1]):
            gr, gw = gt[iz][it]
            m = gw == w
            if np.any(m):
                xs_w.append(slab.thetas[it])
                ys_w.append(gr[m][0])
        if xs_w:
            ax.plot(xs_w, ys_w, color="#facc15", lw=1.1, alpha=0.9)
    ax.set_title("(a) PHerc0139 R1: CT + m7 + GT w025–w030")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (voxels, 9.36 µm/vx)")
    ax.grid(False)

    # Panel (b): Burgers defects (|B| > 0) & DP tangential chains on CT
    ax = axes[1]
    ax.imshow(ct_img, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=15, vmax=185)
    # Clean theta DP matches (green thin lines) and defect radial edges (red thick segments)
    for it in range(slab.shape[1] - 1):
        fwd = bf.match_t_fwd[iz][it]
        r1 = cv.r_cross[iz][it]
        r2 = cv.r_cross[iz][it + 1]
        for k, j in enumerate(fwd):
            if j >= 0:
                ax.plot(
                    [slab.thetas[it], slab.thetas[it + 1]],
                    [r1[k], r2[j]],
                    color="#14b8a6",
                    lw=0.65,
                    alpha=0.7,
                )
    def_x, def_y = [], []
    gh_x, gh_y = [], []
    for it in range(slab.shape[1]):
        rp = cv.r_cross[iz][it]
        hd = bf.has_burgers_1step[iz][it] | bf.has_burgers_multi[iz][it] | bf.has_corner_defect[iz][it]
        hg = bf.has_ct_ghost[iz][it]
        for k in range(hd.size):
            th = slab.thetas[it]
            if hd[k]:
                ax.plot([th, th], [rp[k], rp[k + 1]], color=C_DEF, lw=1.5, alpha=0.88)
                def_x.append(th)
                def_y.append(0.5 * (rp[k] + rp[k + 1]))
            elif hg[k]:
                ax.plot([th, th], [rp[k], rp[k + 1]], color="#f97316", lw=1.3, alpha=0.72)
                gh_x.append(th)
                gh_y.append(0.5 * (rp[k] + rp[k + 1]))
    if def_x:
        ax.scatter(def_x, def_y, s=14, marker="x", color="#fef08a", linewidths=0.9, zorder=5)
    ax.set_title("(b) Burgers |B|>0 & CT Ghost-Sheet Guard")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (voxels)")
    ax.legend(
        handles=[
            Line2D([0], [0], color="#14b8a6", lw=1.2, label="DP tangential matches"),
            Line2D([0], [0], color=C_DEF, lw=1.8, marker="x", ms=4, mfc="#fef08a", mec="#fef08a", label="|B|>0 defect edge"),
            Line2D([0], [0], color="#f97316", lw=1.6, label="CT ghost-sheet guard"),
        ],
        loc="lower right",
        facecolor="white",
        framealpha=0.88,
    )
    ax.grid(False)

    # Panel (c): Certified split rays (every 2nd ray for clarity)
    ax = axes[2]
    ax.imshow(ct_img, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=15, vmax=185)
    palette = ["#10b981", "#06b6d4", "#a855f7", "#f59e0b", "#ec4899"]
    sub_count = {}
    for r in cw_rays:
        if r.iz != iz or (r.it % 2 != 0):
            continue
        k_idx = sub_count.get(r.it, 0)
        sub_count[r.it] = k_idx + 1
        col = palette[k_idx % len(palette)]
        ax.plot([r.theta, r.theta], [r.r_crossings[0], r.r_crossings[-1]], color=col, lw=1.9, alpha=0.9)
        ax.scatter([r.theta] * len(r.r_crossings), r.r_crossings, s=7, color=col, zorder=4)
    ax.set_title("(c) curlwind Certified Sub-Rays (Split at Defects)")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (voxels)")
    ax.grid(False)

    fig.suptitle(
        "Discrete Burgers-Vector Loop Closure on Real PHerc0139 R1 (Compressed Hazy Region, z=5176)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig1_burgers_loop_closure.png")
    plt.close(fig)


def fig2_pherc0139_benchmarks(res):
    """Quantitative bars, span curves, Precision-Coverage sweep, and defect AUROC on PHerc0139."""
    r2 = res["pherc0139"]["R2_pinch_ct+m7"]
    r1 = res["pherc0139"]["R1_compressed_ct+m7"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), constrained_layout=True)

    # Panel (a): Within-0.50 wrap accuracy vs span on R2 & R1
    ax = axes[0]
    spans = [1, 2, 3, 4, 5]
    for data, ls, lbl_suf in ((r2, "-", "R2 pinch"), (r1, "--", "R1 comp")):
        for mode, col, nm in (
            ("raw_1d_peaks", C_RAW, "raw 1D"),
            ("spacing_gate_1d", C_SPAC, "1D spacing"),
            ("curlwind", C_CW, "curlwind"),
        ):
            ys = [data["modes"][mode]["by_span"].get(str(s), {}).get("within_050_pct", np.nan) for s in spans]
            ax.plot(spans, ys, marker="o", ls=ls, color=col, lw=1.8, ms=4.5, label=f"{nm} ({lbl_suf})")
    ax.set_title("(a) Pair Accuracy vs Wrap Span (|err| < 0.5)")
    ax.set_xlabel("Predicted winding separation Δw")
    ax.set_ylabel("Accuracy within 0.5 wraps (%)")
    ax.set_xticks(spans)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 124)
    ax.legend(ncol=2, fontsize=6.6, loc="upper center", framealpha=0.94, facecolor="white")

    # Panel (b): Precision-Coverage trade-off (threshold sweep)
    ax = axes[1]
    for data, col, marker, nm in (
        (r2, C_CW, "o", "R2 pinch (curlwind)"),
        (r1, "#0284c7", "s", "R1 comp (curlwind)"),
    ):
        sw = data["threshold_sweep"]
        xs = [p["n_pairs"] for p in sw]
        ys = [p["off_by_1_plus_pct"] for p in sw]
        ax.plot(xs, ys, marker=marker, color=col, lw=2.0, ms=5.5, label=nm)
        for p in sw:
            if p["threshold"] == 0.40:
                ax.annotate(
                    "τ=0.40",
                    (p["n_pairs"], p["off_by_1_plus_pct"]),
                    xytext=(8, -10) if "R2" in nm else (10, -2),
                    textcoords="offset points",
                    fontsize=6.8,
                    color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6),
                )
            elif p["threshold"] == 0.92:
                ax.annotate(
                    "τ=0.92",
                    (p["n_pairs"], p["off_by_1_plus_pct"]),
                    xytext=(-34, -12) if "R2" in nm else (-6, 11),
                    textcoords="offset points",
                    fontsize=6.8,
                    color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6),
                )
    # Mark baselines
    ax.scatter([r2["modes"]["raw_1d_peaks"]["n_pairs"]], [r2["modes"]["raw_1d_peaks"]["off_by_1_plus_pct"]],
               color=C_RAW, marker="D", s=48, zorder=6, label="raw 1D (R2 / R1)")
    ax.scatter([r1["modes"]["raw_1d_peaks"]["n_pairs"]], [r1["modes"]["raw_1d_peaks"]["off_by_1_plus_pct"]],
               color=C_RAW, marker="D", s=48, zorder=6)
    ax.scatter([r2["modes"]["spacing_gate_1d"]["n_pairs"]], [r2["modes"]["spacing_gate_1d"]["off_by_1_plus_pct"]],
               color=C_SPAC, marker="^", s=52, zorder=6, label="1D spacing (R2 / R1)")
    ax.scatter([r1["modes"]["spacing_gate_1d"]["n_pairs"]], [r1["modes"]["spacing_gate_1d"]["off_by_1_plus_pct"]],
               color=C_SPAC, marker="^", s=52, zorder=6)
    ax.set_title("(b) Catastrophic Error (≥1 wrap) vs Coverage")
    ax.set_xlabel("Certified relative-winding pairs")
    ax.set_ylabel("Off-by-1+ error rate (%) ↓")
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel (c): Defect detection AUROC (NO ground truth used at inference)
    ax = axes[2]
    cats = ["R2 pinch\n(AUROC)", "R1 comp\n(AUROC)"]
    x = np.arange(len(cats))
    w = 0.25
    s_vals = [r2["defect_detection"]["auroc_spacing_only"], r1["defect_detection"]["auroc_spacing_only"]]
    t_vals = [r2["defect_detection"]["auroc_topology_only"], r1["defect_detection"]["auroc_topology_only"]]
    c_vals = [r2["defect_detection"]["auroc_curlwind"], r1["defect_detection"]["auroc_curlwind"]]
    b1 = ax.bar(x - w, s_vals, w, color=C_SPAC, label="1D spacing only")
    b2 = ax.bar(x, t_vals, w, color="#0284c7", label="Burgers topology only")
    b3 = ax.bar(x + w, c_vals, w, color=C_CW, label="curlwind (combined)")
    ax.axhline(0.5, color="#9ca3af", ls=":", lw=1.0, label="random (0.50)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    # Annotate Burgers precision in-plot (upper-right open space, leaving bars uncovered)
    ax.text(0.97, 0.95,
            f"Burgers+CT ghost precision:\nR2 = {r2['defect_detection']['burgers_flagged_precision_pct']:.1f}%  |  "
            f"R1 = {r1['defect_detection']['burgers_flagged_precision_pct']:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#ecfdf5", edgecolor=C_CW, lw=0.9))
    ax.set_title("(c) Blind Defect Detection (No Ground Truth)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("AUROC ↑")
    ax.set_ylim(0.35, 1.05)
    ax.legend(fontsize=7.0, loc="upper left", framealpha=0.92, facecolor="white")

    fig.suptitle("PHerc0139 Quantitative Ablations (ct+m7, Real Ground-Truth Wraps w025–w030)",
                 fontsize=12.0, fontweight="bold")
    fig.savefig(FIG_DIR / "fig2_pherc0139_benchmarks.png")
    plt.close(fig)


def fig3_pherc1667_lasagna(res):
    """PHerc1667 (ct+lasagna, ZERO m7): wide air gap preservation + baseline comparison."""
    d = res["pherc1667"]["bottom_ct+lasagna"]
    ct_vol = S3ZarrVolume("PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2")
    meshes = {
        w: load_tifxyz(f"PHerc1667/segments/{s}", coord_scale=0.25)
        for w, s in [
            (28, "20251208130119-w028_20251208130119156_flatboi/mesh/20251208130119-on-20251217075048-2.399um.tifxyz"),
            (29, "20251212185248-w029_20251212185248662_flatboi/mesh/20251212185248-on-20251217075048-2.399um.tifxyz"),
            (30, "20251220020000-w030_2025122002_flatboi/mesh/20251220020000-on-20251217075048-2.399um.tifxyz"),
            (31, "20251223230000-w031_2025122323_flatboi/mesh/20251223230000-on-20251217075048-2.399um.tifxyz"),
            (32, "20260105050000-w032_2026010505_flatboi/mesh/20260105050000-on-20251217075048-2.399um.tifxyz"),
            (33, "20260110010000-w033_2026011001_flatboi/mesh/20260110010000-on-20251217075048-2.399um.tifxyz"),
            (34, "20260115160000-w034_2026011516_flatboi/mesh/20260115160000-on-20251217075048-2.399um.tifxyz"),
            (35, "20260116230000-w035_2026011623_flatboi/mesh/20260116230000-on-20251217075048-2.399um.tifxyz"),
        ]
    }
    z_vals = np.arange(3984, 4018, 2, dtype=np.float64)
    z0, z1, y0, y1, x0, x1 = 3980, 4020, 2600, 2980, 1300, 1700
    umb = estimate_umbilicus_from_pyramid(
        PHERC1667_PYRAMID_L5, float(z_vals[0]), float(z_vals[-1]), z_scale=8.0, xy_scale=8.0
    )
    las = load_lasagna_slab(
        "PHerc1667/representations/predictions/lasagna/20251217075048-lasagna-20260419180421-L2/PHerc1667-20251217075048-lasagna-20260724.lasagna.json",
        ct_vol.shape, z0, z1, y0, y1, x0, x1,
    )
    slab = resample_to_polar(
        ct_vol.read_box(z0, z1, y0, y1, x0, x1),
        (z0, y0, x0),
        umb,
        z_values=z_vals,
        theta_start=1.39,
        theta_end=1.74,
        dtheta=0.0055,
        r_start=860.0,
        r_end=1185.0,
        dr=0.5,
        lasagna=las,
    )
    estimate_local_slopes(slab, source_field=slab.las_cos)
    cv = extract_ray_crossings(slab, modality="ct+lasagna", lasagna_cos_sign=1.0)
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)
    sp_rays = certify_and_split_rays(cv, bf, mode="spacing_gate_1d", spacing_threshold=0.45)
    cw_rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)

    iz = 8
    extent = [float(slab.thetas[0]), float(slab.thetas[-1]), float(slab.rs[0]), float(slab.rs[-1])]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), constrained_layout=True)

    # Panel (a): 1D spacing fragments wide air gaps
    ax = axes[0]
    ax.imshow(slab.ct[iz].T, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=10, vmax=175)
    ax.imshow(np.clip(slab.las_cos[iz].T, 0, 1), origin="lower", aspect="auto", extent=extent, cmap="YlGn", alpha=0.20)
    pal = ["#f59e0b", "#ef4444", "#8b5cf6", "#3b82f6"]
    cnt = {}
    for r in sp_rays:
        if r.iz != iz or (r.it % 2 != 0):
            continue
        k = cnt.get(r.it, 0)
        cnt[r.it] = k + 1
        c = pal[k % len(pal)]
        ax.plot([r.theta, r.theta], [r.r_crossings[0], r.r_crossings[-1]], color=c, lw=1.7)
        ax.scatter([r.theta] * len(r.r_crossings), r.r_crossings, s=6, color=c)
    ax.set_title("(a) 1D Spacing Splits Clean Wide Air Gaps")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (L2 voxels, 9.60 µm/vx)")
    ax.grid(False)

    # Panel (b): Scale-invariant Burgers keeps clean air gaps intact!
    ax = axes[1]
    ax.imshow(slab.ct[iz].T, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=10, vmax=175)
    ax.imshow(np.clip(slab.las_cos[iz].T, 0, 1), origin="lower", aspect="auto", extent=extent, cmap="YlGn", alpha=0.20)
    cnt2 = {}
    pal2 = ["#10b981", "#06b6d4", "#facc15"]
    for r in cw_rays:
        if r.iz != iz or (r.it % 2 != 0):
            continue
        k = cnt2.get(r.it, 0)
        cnt2[r.it] = k + 1
        c = pal2[k % len(pal2)]
        ax.plot([r.theta, r.theta], [r.r_crossings[0], r.r_crossings[-1]], color=c, lw=1.8)
        ax.scatter([r.theta] * len(r.r_crossings), r.r_crossings, s=6, color=c)
    ax.set_title("(b) curlwind (B=0) Bridges Clean Air Gaps Intact")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (L2 voxels)")
    ax.grid(False)

    # Panel (c): Quantitative comparison vs legacy grad_mag_integral & baselines
    ax = axes[2]
    labels = ["grad_mag\nintegral", "raw 1D\npeaks", "1D spacing\ngate", "curlwind\n(τ=0.75)"]
    colors = [C_GM, C_RAW, C_SPAC, C_CW]
    gm = d["modes"]["grad_mag_integral"]
    w050 = [
        gm["within_050_pct"],
        d["modes"]["raw_1d_peaks"]["within_050_pct"],
        d["modes"]["spacing_gate_1d"]["within_050_pct"],
        d["modes"]["curlwind"]["within_050_pct"],
    ]
    lr3 = [
        gm["long_range_ge3_pct"],
        d["modes"]["raw_1d_peaks"]["long_range_ge3_pct"],
        d["modes"]["spacing_gate_1d"]["long_range_ge3_pct"],
        d["modes"]["curlwind"]["long_range_ge3_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, w050, w, color=colors, edgecolor="#111827", linewidth=0.5, label="All pairs |err| < 0.5")
    b2 = ax.bar(x + w / 2, lr3, w, color=colors, alpha=0.52, hatch="//", edgecolor="#111827", linewidth=0.5, label="Long-range Δw ≥ 3")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.text(0.5, 0.97,
            f"curlwind certified: {d['modes']['curlwind']['n_pairs']:,} pairs "
            f"(vs 1D spacing {d['modes']['spacing_gate_1d']['n_pairs']:,}, whole-ray {d['modes']['drop_whole_ray']['n_pairs']:,})",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor=C_CW, lw=0.8))
    ax.set_title("(c) PHerc1667 Pairwise Accuracy (ZERO m7)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy within 0.5 wraps (%)")
    ax.set_ylim(0, 128)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=7.2)

    fig.suptitle("PHerc1667 (2.399 µm L2, ct+lasagna, w028–w035): Zero-Curl Air-Gap Preservation",
                 fontsize=12.0, fontweight="bold")
    fig.savefig(FIG_DIR / "fig3_pherc1667_lasagna.png")
    plt.close(fig)


def fig4_downstream_winding_fit(res, ct139, m7139, meshes139):
    """End-to-end downstream Global Winding-Field Fit (exact spiral-fitting Huber loss)."""
    # Compute visual iso-winding contours on PHerc0139_R2 using curlwind_full
    z_vals = np.arange(2848, 2912, 4, dtype=np.float64)
    z0, z1, y0, y1, x0, x1 = int(z_vals[0]) - 2, int(z_vals[-1]) + 3, 2560, 3260, 2176, 2720
    umb = load_transformed_umbilicus(PHERC0139_UMB_KEY, PHERC0139_TF_KEY)
    slab = resample_to_polar(
        ct139.read_box(z0, z1, y0, y1, x0, x1),
        (z0, y0, x0),
        umb,
        z_values=z_vals,
        theta_start=-3.02,
        theta_end=-2.05,
        dtheta=0.008,
        r_start=405.0,
        r_end=625.0,
        dr=0.5,
        m7_box=m7139.read_box(z0, z1, y0, y1, x0, x1).astype(np.float32) / 255.0,
    )
    estimate_local_slopes(slab, source_field=slab.m7)
    gt = build_gt_ray_table(meshes139, slab)
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)
    cw_rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)

    # Fit curlwind_full
    pa, pb, tg = [], [], []
    for r in cw_rays:
        L = r.r_crossings.size
        st, ct = np.sin(r.theta), np.cos(r.theta)
        for i in range(L):
            for j in range(i + 1, min(L, i + 9)):
                ri, rj = float(r.r_crossings[i]), float(r.r_crossings[j])
                pa.append([r.z, r.y0 + ri * st, r.x0 + ri * ct])
                pb.append([r.z, r.y0 + rj * st, r.x0 + rj * ct])
                tg.append(float(int(r.levels[j] - r.levels[i])))
    rp = np.stack([np.asarray(pa, np.float32), np.asarray(pb, np.float32)], axis=1)
    rt = np.asarray(tg, np.float32)
    sp, stg = build_same_winding_pairs(cv, bf, threshold=0.75, certified=True)
    pts_all = np.concatenate([rp, sp], axis=0)
    tgt_all = np.concatenate([rt, stg], axis=0)
    pw = np.concatenate([np.full(len(rt), 1.0 / len(rt)), np.full(len(stg), 1.5 / len(stg))])
    mdl = fit_winding_field(
        pts_all, tgt_all, umb,
        z_range=(float(slab.zs[0]), float(slab.zs[-1])),
        theta_range=(float(slab.thetas[0]), float(slab.thetas[-1])),
        r_range=(float(slab.rs[0]), float(slab.rs[-1])),
        gz=5, gt=24, gr=16,
        lam_smooth_t=0.03, lam_smooth_z=0.03, lam_smooth_r=0.03, lam_mono_r=5.0,
        max_iter=200, pair_weights=pw,
    )
    # Offset on GT purely for visualization overlay alignment
    gt_pts, gt_w = [], []
    iz = 8
    for it in range(slab.shape[1]):
        gr, gw = gt[iz][it]
        for rv, wv in zip(gr, gw):
            gt_pts.append([slab.zs[iz], slab.cy[iz] + rv * np.sin(slab.thetas[it]), slab.cx[iz] + rv * np.cos(slab.thetas[it])])
            gt_w.append(wv)
    ev = evaluate_winding_field(mdl, np.asarray(gt_pts), np.asarray(gt_w))
    off = ev["global_offset"]

    # Evaluate dense field on iz
    tt, rr = np.meshgrid(slab.thetas, slab.rs)
    qpts = np.stack([
        np.full(tt.size, slab.zs[iz]),
        (slab.cy[iz] + rr * np.sin(tt)).ravel(),
        (slab.cx[iz] + rr * np.cos(tt)).ravel(),
    ], axis=1)
    w_pred = (mdl.predict_zyx(qpts) + off).reshape(tt.shape)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), constrained_layout=True)

    # Panel (a): Iso-winding contours vs GT wraps on PHerc0139_R2 CT
    ax = axes[0]
    extent = [float(slab.thetas[0]), float(slab.thetas[-1]), float(slab.rs[0]), float(slab.rs[-1])]
    ax.imshow(slab.ct[iz].T, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=20, vmax=195)
    ax.contour(slab.thetas, slab.rs, w_pred, levels=[25, 26, 27, 28, 29, 30], colors="#14b8a6", linewidths=1.5)
    for w in range(25, 31):
        xs_w, ys_w = [], []
        for it in range(slab.shape[1]):
            gr, gw = gt[iz][it]
            m = gw == w
            if np.any(m):
                xs_w.append(slab.thetas[it])
                ys_w.append(gr[m][0])
        if xs_w:
            ax.plot(xs_w, ys_w, color="#facc15", lw=1.0, ls="--", alpha=0.9)
    ax.set_title("(a) PHerc0139 R2: Fitted Iso-Contours vs GT")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (voxels)")
    ax.legend(
        handles=[
            Line2D([0], [0], color="#14b8a6", lw=1.6, label="curlwind_full iso-winding"),
            Line2D([0], [0], color="#facc15", lw=1.2, ls="--", label="GT w025–w030"),
        ],
        loc="lower right",
        facecolor="white",
        framealpha=0.88,
    )
    ax.grid(False)

    # Panel (b): Held-out Winding MAE (wraps) across all 3 GT regions
    regions = [
        ("PHerc0139\nR2 pinch", res["pherc0139"]["R2_pinch_ct+m7"]["downstream_winding_fit"]),
        ("PHerc0139\nR1 comp", res["pherc0139"]["R1_compressed_ct+m7"]["downstream_winding_fit"]),
        ("PHerc1667\nlasagna", res["pherc1667"]["bottom_ct+lasagna"]["downstream_winding_fit"]),
    ]
    methods = [
        ("raw_1d_radial_only", "#9ca3af", "raw 1D (radial only)"),
        ("raw_1d_plus_raw_same", C_RAW, "raw 1D + raw same"),
        ("spacing_gate_1d_plus_raw_same", C_SPAC, "1D spac + raw same"),
        ("curlwind_full", C_CW, "curlwind full"),
    ]
    ax = axes[1]
    x = np.arange(len(regions))
    bw = 0.20
    for mi, (mk, col, lbl) in enumerate(methods):
        vals = [rg[1][mk]["mae_wraps"] for rg in regions]
        bars = ax.bar(x + (mi - 1.5) * bw, vals, bw, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_title("(b) Global Winding-Field MAE (wraps ↓)")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regions])
    ax.set_ylabel("Held-out MAE (wraps)")
    ax.set_ylim(0, max(rg[1]["raw_1d_radial_only"]["mae_wraps"] for rg in regions) * 1.18)
    ax.legend(fontsize=6.9, loc="upper left")

    # Panel (c): % GT wrap points within 0.50 wraps
    ax = axes[2]
    for mi, (mk, col, lbl) in enumerate(methods):
        vals = [rg[1][mk]["within_050_pct"] for rg in regions]
        bars = ax.bar(x + (mi - 1.5) * bw, vals, bw, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_title("(c) GT Wrap Points Within 0.50 Wraps (↑)")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regions])
    ax.set_ylabel("% GT points |err| ≤ 0.50 wraps")
    ax.set_ylim(0, 126)
    ax.legend(fontsize=6.8, loc="upper center", ncol=2)

    fig.suptitle("Downstream Global Winding-Field Fit (Exact spiral-fitting Huber Pair Loss, δ = 0.25)",
                 fontsize=12.0, fontweight="bold")
    fig.savefig(FIG_DIR / "fig4_downstream_winding_fit.png")
    plt.close(fig)


def fig5_generalization_pherc0211_0332(res):
    """PHerc0211 cross-modality consistency + PHerc0332 blind L2 topological defect map."""
    p211 = res["pherc0211"]
    p332 = res["pherc0332"]

    # Load PHerc0332 slice for real visual defect map
    ct_vol = S3ZarrVolume("PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2")
    m7_vol = S3ZarrVolume(
        "PHerc0332/representations/predictions/surfaces/20251211183505-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"
    )
    umb = load_umbilicus(
        "PHerc0332/representations/umbilicus/20251211183505-umbilicus-20260828110920.json", scale=0.25
    )
    z0, z1, y0, y1, x0, x1 = 4144, 4208, 2240, 2720, 2180, 2720
    z_vals = np.arange(4152, 4200, 4, dtype=np.float64)
    slab = resample_to_polar(
        ct_vol.read_box(z0, z1, y0, y1, x0, x1),
        (z0, y0, x0),
        umb,
        z_values=z_vals,
        theta_start=0.45,
        theta_end=1.15,
        dtheta=0.008,
        r_start=300.0,
        r_end=680.0,
        dr=0.5,
        m7_box=m7_vol.read_box(z0, z1, y0, y1, x0, x1).astype(np.float32) / 255.0,
    )
    estimate_local_slopes(slab, source_field=slab.m7)
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)
    cw_rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), constrained_layout=True)

    # Panel (a): PHerc0211 cross-modality zero-curl edge % & certified crossings
    ax = axes[0]
    mods = ["ct+m7", "ct+lasagna", "ct-only"]
    zc = [p211[m]["zero_curl_edge_pct"] for m in mods]
    cols = [C_CW, "#0284c7", C_RAW]
    bars = ax.bar(mods, zc, width=0.55, color=cols, edgecolor="#111827", linewidth=0.5)
    for bar, m in zip(bars, mods):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2,
                f"{h:.1f}%\n({p211[m]['n_crossings']:,} xings)",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    cm = p211["cross_modality_m7_vs_lasagna"]
    ax.text(0.5, 0.22,
            f"Blind agreement\nct+m7 vs ct+lasagna:\n{cm['agreement_pct']:.1f}%\n({cm['n_shared_pairs']:,} shared pairs)",
            transform=ax.transAxes, ha="center", va="center", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#eff6ff", edgecolor=C_GT, lw=0.9))
    ax.set_title("(a) PHerc0211: Cross-Modality Zero-Curl Rate")
    ax.set_ylabel("Zero-curl edges (%)")
    ax.set_ylim(0, 118)

    # Panel (b): PHerc0332 blind defect map (z=4176)
    iz = 6
    extent = [float(slab.thetas[0]), float(slab.thetas[-1]), float(slab.rs[0]), float(slab.rs[-1])]
    ax = axes[1]
    ax.imshow(slab.ct[iz].T, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=15, vmax=185)
    for it in range(slab.shape[1]):
        rp = cv.r_cross[iz][it]
        hd = bf.has_burgers_1step[iz][it] | bf.has_burgers_multi[iz][it] | bf.has_corner_defect[iz][it]
        for k in range(hd.size):
            if hd[k]:
                th = slab.thetas[it]
                ax.plot([th, th], [rp[k], rp[k + 1]], color=C_DEF, lw=1.2, alpha=0.8)
    ax.set_title("(b) PHerc0332 L2 Blind Burgers Defect Map")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (L2 voxels)")
    ax.grid(False)

    # Panel (c): PHerc0332 certified sub-rays overlay
    ax = axes[2]
    ax.imshow(slab.ct[iz].T, origin="lower", aspect="auto", extent=extent, cmap="gray", vmin=15, vmax=185)
    cnt = {}
    pal = ["#10b981", "#06b6d4", "#facc15"]
    for r in cw_rays:
        if r.iz != iz or (r.it % 2 != 0):
            continue
        k = cnt.get(r.it, 0)
        cnt[r.it] = k + 1
        c = pal[k % len(pal)]
        ax.plot([r.theta, r.theta], [r.r_crossings[0], r.r_crossings[-1]], color=c, lw=1.5, alpha=0.85)
    ax.text(0.03, 0.96,
            f"Blind L2 summary:\n{p332['modes']['curlwind']['n_rays']:,} rays | "
            f"{p332['modes']['curlwind']['n_crossings']:,} xings\n"
            f"zero-curl = {p332['zero_curl_edge_pct']:.1f}% | {p332['rays_per_sec']:.0f} rays/s\n"
            f"villa store valid = {p332['villa_store_verification']['valid']}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=C_CW, alpha=0.92))
    ax.set_title("(c) PHerc0332 L2 Certified Sub-Rays (z=4176)")
    ax.set_xlabel("Polar angle θ (rad)")
    ax.set_ylabel("Radius r (L2 voxels)")
    ax.grid(False)

    fig.suptitle("Cross-Scroll Generalization: PHerc0211 (3 Modalities) & PHerc0332 (Blind Unannotated L2)",
                 fontsize=12.0, fontweight="bold")
    fig.savefig(FIG_DIR / "fig5_generalization_pherc0211_0332.png")
    plt.close(fig)


def fig6_streaming_1024_gpu(res: dict) -> None:
    """1,024-slice constant-memory streaming profile + RTX 4060 PyTorch GPU spiral-fitting."""
    st = res.get("pherc0139_1024sl_streaming")
    gpu = res.get("gpu_spiral_fitting")
    if not st or not gpu:
        print("Skipping fig6 (missing streaming or GPU results)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), constrained_layout=True)

    # Panel (a): Axial coverage & ray density across all 1,024 slices (z=4400..5424)
    ax = axes[0]
    ss = st["streaming_stats"]
    zs = np.arange(4400, 5424, 4, dtype=np.float64)
    per_z_r = np.asarray(st["per_z_rays"], dtype=np.float64)
    per_z_x = np.asarray(st["per_z_crossings"], dtype=np.float64)
    ax.plot(zs, per_z_r, color=C_CW, lw=1.6, label="Certified sub-rays / slice")
    ax2 = ax.twinx()
    ax2.plot(zs, per_z_x, color=C_GT, lw=1.2, alpha=0.75, label="Crossings / slice")
    ax2.set_ylabel("Certified crossings / slice", color=C_GT, fontsize=9.0)
    ax2.tick_params(axis="y", labelcolor=C_GT)
    ax.set_xlabel("Volume z slice (PHerc0139, 9.59 mm tall)")
    ax.set_ylabel("Certified sub-rays / slice", color=C_CW, fontsize=9.0)
    ax.tick_params(axis="y", labelcolor=C_CW)
    ax.set_ylim(120, 326)
    ax2.set_ylim(660, 1265)
    ax.set_title(
        f"(a) 1,024-Slice Streaming ({ss['num_tiles']} tiles, {st['num_shards']} shards)\n"
        f"{ss['n_certified_rays']:,} rays | zero-curl {ss['zero_curl_edge_pct']:.1f}%"
    )
    ax.text(
        0.03, 0.03,
        f"Exact Δw={st['gt_score']['exact_int_pct']:.1f}% | "
        f"{ss['rays_per_sec']:.0f} rays/s\nvilla store valid={ss['villa_store_verification']['valid']}",
        transform=ax.transAxes, fontsize=7.5, zorder=10,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=C_CW, alpha=0.94),
    )

    # Panel (b): Bounded O(1) per-tile WorkingSetSize & Peak RSS
    ax = axes[1]
    ws = ss.get("tile_ws_mb") or []
    t_idx = np.arange(1, len(ws) + 1)
    ax.plot(t_idx, ws, marker="o", ms=5, color=C_CW, lw=1.8, label="Per-tile working set")
    ax.axhline(st["peak_rss_mb"], color=C_DEF, linestyle="--", lw=1.4, label=f"Process Peak RSS ({st['peak_rss_mb']:.0f} MiB)")
    ax.set_xlabel("Streaming tile index (tile_z=32, overlap=4)")
    ax.set_ylabel("Memory (MiB)")
    ax.set_ylim(0, max(st["peak_rss_mb"], max(ws) if ws else 100.0) * 1.25)
    ax.set_title("(b) Constant-Memory O(1) Tile Footprint")
    ax.legend(loc="lower right", frameon=True, facecolor="white")

    # Panel (c): RTX 4060 PyTorch GPU spiral-fitting MAE across all 4 native v1 stores
    ax = axes[2]
    keys = [
        ("pherc0139_r2_pinch", "PHerc0139\nR2 pinch", "store_plus_same_winding", "villa_split_plus_same_winding"),
        ("pherc0139_r1_compressed", "PHerc0139\nR1 comp.", "store_plus_same_winding", "villa_split_plus_same_winding"),
        ("pherc1667_lasagna", "PHerc1667\nlasagna", "store_plus_same_winding", "villa_split_plus_same_winding"),
        ("pherc0139_1024sl_streaming", "PHerc0139\n1,024 sl", "store_plus_dense_same_winding", "villa_split_plus_dense_same_winding"),
    ]
    labels, rad_vals, full_vals, vs_vals = [], [], [], []
    for k, lbl, full_k, vs_k in keys:
        if k in gpu:
            labels.append(lbl)
            rad_vals.append(gpu[k]["radial_only_store"]["mae_wraps"])
            full_vals.append(gpu[k][full_k]["mae_wraps"])
            vs_vals.append(gpu[k].get(vs_k, gpu[k][full_k])["mae_wraps"])
    x = np.arange(len(labels))
    w = 0.26
    b1 = ax.bar(x - w, rad_vals, width=w, color=C_RAW, edgecolor="#111827", lw=0.5, label="v1 store (radial only)")
    b2 = ax.bar(x, full_vals, width=w, color=C_CW, edgecolor="#111827", lw=0.5, label="all_pairs + dense Δw=0")
    b3 = ax.bar(x + w, vs_vals, width=w, color=C_GT, edgecolor="#111827", lw=0.5, label="villa [3,15]+Δ1 + Δw=0")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    for bar in b3:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("Held-out GT MAE (wraps) ↓")
    dev_lbl = gpu[keys[0][0]]["radial_only_store"]["gpu_name"] if keys[0][0] in gpu else "GPU"
    ax.set_title(f"(c) Native v1 Store → PyTorch Huber Fit\n({dev_lbl})")
    ax.set_ylim(0, max(rad_vals + full_vals + vs_vals) * 1.28)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white")

    fig.suptitle(
        "curlwind v0.4.0 — 1,024-Slice Multi-Shard Streaming, Dense Δw=0 Chains & RTX 4060 PyTorch spiral-fitting",
        fontsize=11.8, fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig6_streaming_1024_gpu.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    ct139, m7139, meshes139 = _load_pherc0139()

    print("Generating fig1...")
    fig1_burgers_loop_closure(ct139, m7139, meshes139)
    print("Generating fig2...")
    fig2_pherc0139_benchmarks(res)
    print("Generating fig3...")
    fig3_pherc1667_lasagna(res)
    print("Generating fig4...")
    fig4_downstream_winding_fit(res, ct139, m7139, meshes139)
    print("Generating fig5...")
    fig5_generalization_pherc0211_0332(res)
    print("Generating fig6...")
    fig6_streaming_1024_gpu(res)
    print(f"All 6 figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
