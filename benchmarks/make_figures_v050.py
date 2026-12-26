"""Generate v0.5.0 publication figures:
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

P4_JSON = ROOT / "benchmarks" / "results_phercparis4.json"
RK4_JSON = ROOT / "benchmarks" / "results_official_rk4.json"
INK_DIR = ROOT / "outputs" / "official_rk4" / "pherc0211_ink"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.7,
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.8,
    "savefig.dpi": 180,
})

C_CW = "#0f766e"
C_M7 = "#0284c7"
C_NEUR = "#2563eb"
C_GM = "#dc2626"
C_CT = "#6b7280"
C_AMBER = "#d97706"


def make_fig7() -> None:
    res = json.loads(P4_JSON.read_text(encoding="utf-8"))
    off = res["official_7gpu_neural"]
    cw_las = res["curlwind_v050"]["ct+lasagna"]
    cw_m7 = res["curlwind_v050"]["ct+m7"]
    gm = res["lasagna_grad_mag_baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)

    # Panel (a): Exact integer accuracy by separation bucket
    ax = axes[0]
    buckets = ["hop_1", "hop_2_5", "villa_3_15", "hop_6_plus", "all"]
    blabels = ["1-hop", "2–5", "villa\n[3,15]", "6–50", "All"]
    methods = [
        ("7-GPU Neural (77.8 GPU-hr)", off["score_all_gt"]["buckets"], C_NEUR),
        ("curlwind ct+lasagna (248s CPU)", cw_las["score_all_gt"]["buckets"], C_CW),
        ("curlwind ct+m7 (254s CPU)", cw_m7["score_all_gt"]["buckets"], C_M7),
        ("lasagna grad_mag integral", gm["score_all_gt"]["buckets"], C_GM),
    ]
    x = np.arange(len(buckets))
    w = 0.20
    for i, (lbl, bdict, col) in enumerate(methods):
        vals = [bdict[b].get("exact_acc", 0.0) * 100.0 for b in buckets]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="#111827", lw=0.45, label=lbl)
        if i in (0, 1, 3):
            for bar, v in zip(bars, vals):
                if v >= 5:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels(blabels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Exact integer accuracy (%)")
    ax.set_title("(a) PHercParis4 (Scroll 1) Human GT Accuracy")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    # Panel (b): Coverage vs MAE & Compute Cost summary
    ax = axes[1]
    labels_b = [
        "7-GPU Neural\n(77.8 GPU-hr,\n4,610 patches)",
        "curlwind\nct+lasagna\n(248s CPU, 0)",
        "curlwind\nct+m7\n(254s CPU, 0)",
        "curlwind\nct-only\n(309s CPU, 0)",
    ]
    covs = [
        off["score_all_gt"]["buckets"]["all"]["coverage"] * 100.0,
        cw_las["score_all_gt"]["buckets"]["all"]["coverage"] * 100.0,
        cw_m7["score_all_gt"]["buckets"]["all"]["coverage"] * 100.0,
        res["curlwind_v050"]["ct-only"]["score_all_gt"]["buckets"]["all"]["coverage"] * 100.0,
    ]
    maes = [
        off["score_all_gt"]["buckets"]["all"]["mae"],
        cw_las["score_all_gt"]["buckets"]["all"]["mae"],
        cw_m7["score_all_gt"]["buckets"]["all"]["mae"],
        res["curlwind_v050"]["ct-only"]["score_all_gt"]["buckets"]["all"]["mae"],
    ]
    ratios = [
        off["score_all_gt"]["buckets"]["all"]["median_scale_ratio"],
        cw_las["score_all_gt"]["buckets"]["all"]["median_scale_ratio"],
        cw_m7["score_all_gt"]["buckets"]["all"]["median_scale_ratio"],
        res["curlwind_v050"]["ct-only"]["score_all_gt"]["buckets"]["all"]["median_scale_ratio"],
    ]
    xb = np.arange(len(labels_b))
    bars = ax.bar(xb, covs, width=0.58, color=[C_NEUR, C_CW, C_M7, C_CT], edgecolor="#111827", lw=0.55)
    for bar, c, m, rt in zip(bars, covs, maes, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            c + 0.8,
            f"{c:.1f}%\nMAE {m:.2f}\nratio {rt:.3f}",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold",
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.5)
    ax.set_ylim(0, 40)
    ax.set_ylabel("Same-ray GT pair coverage (%) [tol=12 vx]")
    ax.set_title("(b) Coverage, Calibration & Zero-Training Cost\n(All 3 top methods: 100.0% within ±1 wrap)")
    ax.text(
        0.97, 0.96,
        "Blind CW/ACW sense:\n"
        "• PHerc0211: CW (z=18.0, 93%)\n"
        "• PHercParis4 ct: CW (z=3.1)\n"
        "  (official README = CW)\n"
        "• Crushed ROIs: abstains",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_CW, alpha=0.94),
    )

    # Panel (c): Predicted vs human GT Δw scatter
    ax = axes[2]
    sc_off = off["score_all_gt"]["scatter"]
    sc_cw = cw_las["score_all_gt"]["scatter"]
    max_sc = max(
        max((d["dw_gt"] for d in sc_cw), default=10),
        max((d["dw_gt"] for d in sc_off), default=10),
    )
    xmax = max(24.0, float(np.ceil(max_sc + 2.0)))
    ax.plot([0, xmax], [0, xmax], "--", color="#111827", lw=1.0, alpha=0.6, label="Ideal y = x")
    ax.scatter(
        [d["dw_gt"] for d in sc_cw], [d["dw_pred"] for d in sc_cw],
        s=16, alpha=0.55, color=C_CW, edgecolors="none",
        label=f"curlwind ct+lasagna (n={cw_las['score_all_gt']['buckets']['all']['n_covered']}, ratio=0.996)",
    )
    ax.scatter(
        [d["dw_gt"] for d in sc_off], [d["dw_pred"] for d in sc_off],
        s=30, alpha=0.88, color=C_NEUR, marker="^", edgecolors="white", linewidths=0.3,
        label=f"7-GPU Neural (n={off['score_all_gt']['buckets']['all']['n_covered']}, ratio=0.964)",
    )
    # Show grad_mag bias line (+25.1%)
    xg = np.linspace(0, xmax, 50)
    ax.plot(xg, xg * gm["score_all_gt"]["buckets"]["all"]["median_scale_ratio"], ":", color=C_GM, lw=1.8,
            label=f"grad_mag trend (ratio={gm['score_all_gt']['buckets']['all']['median_scale_ratio']:.3f})")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax * 1.28)
    ax.set_xlabel("Human GT Δw (relative_windings.json, wraps)")
    ax.set_ylabel("Predicted Δw (wraps)")
    ax.set_title(f"(c) Same-Ray Winding Linearity (up to {int(round(max_sc))} wraps)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.suptitle(
        "PHercParis4 (Scroll 1, z=15308–15564, 2,281 Human GT Pairs): Zero-Training curlwind v0.5.0 vs Official 7-GPU Neural Store",
        fontsize=11.6, fontweight="bold",
    )
    out = FIG_DIR / "fig7_phercparis4_vs_neural.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig8() -> None:
    res = json.loads(RK4_JSON.read_text(encoding="utf-8"))
    p4 = res["phercparis4"]
    p2 = res["pherc0211"]

    fig = plt.figure(figsize=(16.2, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.45])

    # Panel (a): PHercParis4 official villa RK4 convergence (dr_init=16.0 -> true=26.33)
    ax = fig.add_subplot(gs[0, 0])
    styles = [
        ("grad_mag_dense", "grad_mag dense (PR #3100)", C_GM, "o"),
        ("official_7gpu_neural", "Official 7-GPU Neural", C_NEUR, "^"),
        ("curlwind_v050", "curlwind v0.5.0 (CPU, 0 patches)", C_CW, "s"),
    ]
    for k, lbl, col, mk in styles:
        h = p4["runs"][k]["history"]
        steps = [d["step"] for d in h]
        maes = [d["eval_summary"]["all"]["mae"] for d in h]
        dr_f = p4["runs"][k]["dr_final"]
        rat_f = p4["runs"][k]["final_eval"]["all"]["median_scale_ratio"]
        ax.plot(steps, maes, marker=mk, ms=4.5, lw=1.9, color=col,
                label=f"{lbl}\n  final: MAE={maes[-1]:.2f}, dr={dr_f:.1f}, ratio={rat_f:.3f}")
    ax.set_xlabel("Optimization step (official RK4 SpiralAndTransform)")
    ax.set_ylabel("Held-out human GT Δw MAE (wraps)")
    ax.set_ylim(0, 12.6)
    ax.set_title(
        f"(a) PHercParis4 Official villa RK4\n"
        f"(dr_init=16.0 vs GT {p4['dr_true_gt_median']:.1f}, n={p4['n_heldout_gt_pairs']:,})"
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    # Panel (b): PHerc0211 (no neural store!) crop1711 single-sheet winding constancy
    ax = fig.add_subplot(gs[0, 1])
    for k, lbl, col, mk in [
        ("grad_mag_dense", "grad_mag dense", C_GM, "o"),
        ("curlwind_v050", "curlwind v0.5.0", C_CW, "s"),
    ]:
        h = p2["runs"][k]["history"]
        steps = [d["step"] for d in h]
        stds = [d["eval_summary"]["w_std"] for d in h]
        iqrs = [d["eval_summary"]["w_iqr"] for d in h]
        dr_f = p2["runs"][k]["dr_final"]
        ax.plot(steps, stds, marker=mk, ms=4.5, lw=1.9, color=col,
                label=f"{lbl} σ (final {stds[-1]:.2f}, dr={dr_f:.1f})")
        ax.plot(steps, iqrs, linestyle="--", lw=1.2, alpha=0.75, color=col,
                label=f"{lbl} IQR (final {iqrs[-1]:.2f})")
    ax.set_xlabel("Optimization step (blind, zero patches)")
    ax.set_ylabel("crop1711 single-sheet spread (wraps)")
    ax.set_ylim(0, 18.2)
    ax.set_title("(b) PHerc0211 Official villa RK4\n(NO neural store exists; dr_init=14.0)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.9)

    # Panel (c): 2x2 honest ink_9um visual strip for PHerc0211 crop1711
    sub_gs = gs[0, 2].subgridspec(2, 2, wspace=0.06, hspace=0.22)
    im_info = p2["ink_and_geometry_eval"]
    panels = [
        ("official_crop1711_ink.png", "Official crop1711 ink_9um\n(reference)", (0, 0)),
        ("crop1711_mesh_gate.png", f"crop1711 mesh gate\n(r = {im_info['crop1711_mesh_gate_r']:.3f})", (0, 1)),
        ("rk4_grad_mag_dense.png",
         f"Blind RK4 + grad_mag\n(r={im_info['grad_mag_dense']['ink_corr_vs_official']:.3f}, "
         f"err={im_info['grad_mag_dense']['mesh_mae_vx']:.0f} vx)", (1, 0)),
        ("rk4_curlwind_v050.png",
         f"Blind RK4 + curlwind\n(r={im_info['curlwind_v050']['ink_corr_vs_official']:.3f}, "
         f"err={im_info['curlwind_v050']['mesh_mae_vx']:.0f} vx)", (1, 1)),
    ]
    for fname, title, (rr, cc) in panels:
        sax = fig.add_subplot(sub_gs[rr, cc])
        img = np.asarray(Image.open(INK_DIR / fname))
        sax.imshow(img, cmap="gray", vmin=0, vmax=255)
        sax.set_title(title, fontsize=7.6, fontweight="bold", pad=3)
        sax.set_xticks([])
        sax.set_yticks([])
        sax.grid(False)

    fig.suptitle(
        f"Unmodified Official ScrollPrize/villa ({res['villa_commit'].split('=')[1][:7]}) Diffeomorphic RK4 SpiralAndTransform on RTX 4060 CUDA (FIT_SPIRAL_TRITON=0)",
        fontsize=11.0, fontweight="bold",
    )
    out = FIG_DIR / "fig8_official_villa_rk4.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig7()
    make_fig8()
