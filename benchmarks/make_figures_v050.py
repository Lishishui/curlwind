"""Generate v0.5.1 honest, confound-free publication figures:
  - docs/figures/fig7_phercparis4_vs_neural.png
  - docs/figures/fig8_official_villa_rk4.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

P4_JSON = ROOT / "benchmarks" / "results_phercparis4.json"
RK4_JSON = ROOT / "benchmarks" / "results_official_rk4.json"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.7,
    "font.size": 9.2,
    "axes.titlesize": 10.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "savefig.dpi": 180,
})

C_CW = "#0f766e"
C_M7 = "#0284c7"
C_NEUR = "#2563eb"
C_MERGE = "#7c3aed"
C_GM = "#dc2626"
C_UNION = "#0d9488"


def make_fig7() -> None:
    res = json.loads(P4_JSON.read_text(encoding="utf-8"))
    fc = res["fair_comparison"]
    off_b = res["official_7gpu_neural"]["score_all_gt"]["buckets"]["all"]
    dm_las = fc["density_matched_equal_rays"]["ct+lasagna"]
    dm_m7 = fc["density_matched_equal_rays"]["ct+m7"]
    si_las = fc["shared_intersection"]["ct+lasagna"]
    si_m7 = fc["shared_intersection"]["ct+m7"]
    comp_las = fc["complementarity"]["ct+lasagna"]
    gm = res["lasagna_grad_mag_baseline"]["score_all_gt"]["buckets"]["all"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), constrained_layout=True)

    # Panel (a): Shared-intersection accuracy (zero coverage confound!)
    ax = axes[0]
    groups = ["∩ ct+lasagna\n(n=93 shared)", "∩ ct+m7\n(n=73 shared)"]
    x = np.arange(len(groups))
    w = 0.34
    off_ex = [si_las["official_7gpu"]["exact_acc"] * 100.0, si_m7["official_7gpu"]["exact_acc"] * 100.0]
    cw_ex = [si_las["curlwind_ct+lasagna"]["exact_acc"] * 100.0, si_m7["curlwind_ct+m7"]["exact_acc"] * 100.0]
    off_mae = [si_las["official_7gpu"]["mae"], si_m7["official_7gpu"]["mae"]]
    cw_mae = [si_las["curlwind_ct+lasagna"]["mae"], si_m7["curlwind_ct+m7"]["mae"]]

    b1 = ax.bar(x - w / 2, off_ex, width=w, color=C_NEUR, edgecolor="#111827", lw=0.5, label="Official 7-GPU Neural (77.8 GPU-hr)")
    b2 = ax.bar(x + w / 2, cw_ex, width=w, color=C_CW, edgecolor="#111827", lw=0.5, label="curlwind v0.5.1 (CPU, 0 training)")
    for bar, v, m in zip(b1, off_ex, off_mae):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%\nMAE {m:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for bar, v, m in zip(b2, cw_ex, cw_mae):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%\nMAE {m:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Exact integer accuracy (%)")
    ax.set_title("(a) Shared-Intersection Accuracy\n(All 4 bars: 100.0% within ±1 wrap)")
    ax.legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)

    # Panel (b): Density-matched equal ray budget (N = 36,720) + Union complementarity
    ax = axes[1]
    labels_b = [
        "Official 7-GPU\n(36,720 rays)",
        "curlwind ct+m7\n(36,720 rays,\n3 seeds)",
        "curlwind ct+las\n(36,720 rays,\n3 seeds)",
        "Full UNION\n(Official ∪\ncurlwind ct+las)",
    ]
    vals_b = [
        off_b["coverage"] * 100.0,
        dm_m7["coverage_mean"] * 100.0,
        dm_las["coverage_mean"] * 100.0,
        comp_las["union_pct"],
    ]
    errs_b = [0.0, dm_m7["coverage_std"] * 100.0, dm_las["coverage_std"] * 100.0, 0.0]
    cols_b = [C_NEUR, C_M7, C_CW, C_MERGE]
    xb = np.arange(len(labels_b))
    bars = ax.bar(xb, vals_b, width=0.58, yerr=errs_b, capsize=4, color=cols_b, edgecolor="#111827", lw=0.55)
    notes_b = [
        f"{vals_b[0]:.1f}%\n(n={off_b['n_covered']})",
        f"{vals_b[1]:.1f}±{errs_b[1]:.1f}%\n(1.53× eq. N)",
        f"{vals_b[2]:.1f}±{errs_b[2]:.1f}%\n(2.94× eq. N)",
        f"{vals_b[3]:.1f}%\n(+{comp_las['curlwind_only_n']} new)",
    ]
    for bar, v, e, nt in zip(bars, vals_b, errs_b, notes_b):
        ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.8, nt, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.4)
    ax.set_ylim(0, 35)
    ax.set_ylabel("Same-ray GT pair coverage (%) [tol=12 vx]")
    ax.set_title("(b) Equal-Ray-Budget Coverage & Complementarity\n(N = 36,720 rays; Union = 606 / 2,281 pairs)")
    ax.text(
        0.03, 0.96,
        "Hardened v0.5.1 CW/ACW:\n"
        "• PHerc0211: CW (z=19.3, 93%)\n"
        "• PHercParis4: UNKNOWN\n"
        "• PHerc1667/0139/0332: UNKNOWN\n"
        "  (0 false positives / 5 scrolls)",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=C_CW, alpha=0.94),
    )

    # Panel (c): Predicted vs human GT Δw linearity + verified grad_mag bias
    ax = axes[2]
    sc_off = res["official_7gpu_neural"]["score_all_gt"]["scatter"]
    sc_cw = res["curlwind_v050"]["ct+lasagna"]["score_all_gt"]["scatter"]
    max_sc = max(
        max((d["dw_gt"] for d in sc_cw), default=10),
        max((d["dw_gt"] for d in sc_off), default=10),
    )
    xmax = max(24.0, float(np.ceil(max_sc + 2.0)))
    ax.plot([0, xmax], [0, xmax], "--", color="#111827", lw=1.0, alpha=0.6, label="Ideal y = x")
    ax.scatter(
        [d["dw_gt"] for d in sc_cw], [d["dw_pred"] for d in sc_cw],
        s=15, alpha=0.50, color=C_CW, edgecolors="none",
        label=f"curlwind ct+lasagna (ratio=0.996, n=598)",
    )
    ax.scatter(
        [d["dw_gt"] for d in sc_off], [d["dw_pred"] for d in sc_off],
        s=28, alpha=0.88, color=C_NEUR, marker="^", edgecolors="white", linewidths=0.3,
        label=f"Official 7-GPU Neural (ratio=0.964, n=101)",
    )
    xg = np.linspace(0, xmax, 50)
    ax.plot(xg, xg * gm["median_scale_ratio"], ":", color=C_GM, lw=1.8,
            label=f"lasagna grad_mag (ratio={gm['median_scale_ratio']:.3f}, exact=11%)")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax * 1.28)
    ax.set_xlabel("Human GT Δw (relative_windings.json, wraps)")
    ax.set_ylabel("Predicted Δw (wraps)")
    ax.set_title(f"(c) Same-Ray Linearity (up to {int(round(max_sc))} wraps)\n(grad_mag decode verified: 0.25/1000×4 = 0.001)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.9)

    fig.suptitle(
        "PHercParis4 (Scroll 1, z=15308–15564, 2,281 Human GT Pairs): Fair Confound-Controlled Comparison (v0.5.1)",
        fontsize=11.4, fontweight="bold",
    )
    out = FIG_DIR / "fig7_phercparis4_vs_neural.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig8() -> None:
    res = json.loads(RK4_JSON.read_text(encoding="utf-8"))
    p4 = res["phercparis4_v051"]
    methods = p4["methods"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), constrained_layout=True)

    specs = [
        ("grad_mag_dense", "grad_mag dense", C_GM, "o"),
        ("official_7gpu_neural", "Official 7-GPU Neural (untruncated)", C_NEUR, "^"),
        ("merged_neural_plus_curlwind", "Merged 50% Neural + 50% curlwind", C_MERGE, "D"),
        ("curlwind_v051", "curlwind v0.5.1 (CPU, 0 patches)", C_CW, "s"),
    ]

    # Panel (a): 3-seed mean ± std convergence on ALL radii (n=2,429)
    ax = axes[0]
    for k, lbl, col, mk in specs:
        runs = methods[k]["runs"]
        steps = np.array([d["step"] for d in runs[0]["history"]], dtype=np.float64)
        mat = np.array([[d["eval_all_radii"]["mae"] for d in r["history"]] for r in runs], dtype=np.float64)
        mu, sd = mat.mean(axis=0), mat.std(axis=0)
        ax.plot(steps, mu, marker=mk, ms=4.5, lw=1.9, color=col,
                label=f"{lbl} ({mu[-1]:.2f}±{sd[-1]:.2f})")
        ax.fill_between(steps, mu - sd, mu + sd, color=col, alpha=0.16)
    ax.set_xlabel("Optimization step (unmodified LazyMomentAdamW)")
    ax.set_ylabel("Held-out human GT Δw MAE (wraps)")
    ax.set_ylim(0, 13.0)
    ax.set_title("(a) PHercParis4 RK4 Convergence (3 Seeds)\nALL Radii Held-Out GT (n=2,429, dr_init=16 vs 26.3)")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    # Panel (b): Final 2,000-step comparison (r<=1550 vs ALL radii)
    ax = axes[1]
    x = np.arange(len(specs))
    w = 0.34
    m1550 = [methods[k]["summary_r1550"]["mae_mean"] for k, *_ in specs]
    s1550 = [methods[k]["summary_r1550"]["mae_std"] for k, *_ in specs]
    mall = [methods[k]["summary_all_radii"]["mae_mean"] for k, *_ in specs]
    sall = [methods[k]["summary_all_radii"]["mae_std"] for k, *_ in specs]
    b1 = ax.bar(x - w / 2, m1550, width=w, yerr=s1550, capsize=3, color=[c for _, _, c, _ in specs], alpha=0.92, edgecolor="#111827", lw=0.5, label="r ≤ 1,550 (n=2,281)")
    b2 = ax.bar(x + w / 2, mall, width=w, yerr=sall, capsize=3, color=[c for _, _, c, _ in specs], alpha=0.52, edgecolor="#111827", lw=0.5, hatch="//", label="ALL radii (n=2,429)")
    for bar, v in zip(b1, m1550):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    for bar, v in zip(b2, mall):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["grad_mag", "7-GPU\nNeural", "Merged\n50/50", "curlwind\nv0.5.1"], fontsize=8.0)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("Final MAE at step 2,000 (wraps)")
    ax.set_title("(b) Final 2,000-Step Error (Mean ± Std, 3 Seeds)\n(Merged cuts error −30.7% vs Neural alone)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)

    # Panel (c): Final dr_per_winding & exact accuracy (<0.5 wrap) vs true GT 26.33
    ax = axes[2]
    drs = [methods[k]["summary_all_radii"]["dr_final_mean"] for k, *_ in specs]
    dr_sds = [methods[k]["summary_all_radii"]["dr_final_std"] for k, *_ in specs]
    exs = [methods[k]["summary_all_radii"]["exact_0p5_mean"] * 100.0 for k, *_ in specs]
    cols = [c for _, _, c, _ in specs]
    bars = ax.bar(x, drs, width=0.55, yerr=dr_sds, capsize=4, color=cols, edgecolor="#111827", lw=0.55)
    ax.axhline(p4["dr_true_gt_median"], color="#111827", linestyle="--", lw=1.4, label=f"GT median dr ({p4['dr_true_gt_median']:.1f} vx)")
    ax.axhline(p4["dr_init"], color="#6b7280", linestyle=":", lw=1.3, label=f"Init dr ({p4['dr_init']:.1f} vx)")
    for bar, d, ex in zip(bars, drs, exs):
        ax.text(bar.get_x() + bar.get_width() / 2, d + 0.5, f"{d:.2f} vx\n(exact {ex:.1f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["grad_mag", "7-GPU\nNeural", "Merged\n50/50", "curlwind\nv0.5.1"], fontsize=8.0)
    ax.set_ylim(14.0, 29.0)
    ax.set_ylabel("Fitted dr_per_winding (L2 voxels)")
    ax.set_title("(c) Cold-Start Spacing Progress (2,000 / 30,000 Steps)\n(Note: none fully converged at 2k steps; Merged #1 exact %)")
    ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)

    fig.suptitle(
        f"Unmodified Official ScrollPrize/villa ({res['villa_commit'].split('=')[1][:7]}) RK4 SpiralAndTransform + LazyMomentAdamW (r_max=3200, 3 Seeds)",
        fontsize=11.0, fontweight="bold",
    )
    out = FIG_DIR / "fig8_official_villa_rk4.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig7()
    make_fig8()
