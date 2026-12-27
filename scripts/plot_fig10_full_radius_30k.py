"""Generate Figure 10: Full-radius (r<=3250) 10k ablation & 30,000-step unmodified fit_spiral.py CLI radial breakdown."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
R10 = REPO / "benchmarks" / "results_fit_spiral_cli.json"
R30 = REPO / "benchmarks" / "results_fit_spiral_cli_30k.json"
OUT = REPO / "docs" / "figures" / "fig10_full_radius_30k.png"

ORDER_10 = [
    "grad_mag",
    "official_7gpu_neural",
    "curlwind_v051",
    "curlwind_full_r",
    "merged_full_r_50_50",
]
ORDER_30 = [
    "grad_mag",
    "official_7gpu_neural",
    "merged_full_r_50_50",
    "curlwind_full_r",
]
LABELS = {
    "grad_mag": "grad_mag\n(dense)",
    "official_7gpu_neural": "Official 7-GPU\nneural",
    "curlwind_v051": "curlwind\n(r≤1550)",
    "curlwind_full_r": "curlwind\n(full r≤3250)",
    "merged_full_r_50_50": "Merged 50/50\n(Off+full r)",
}
SHORT = {
    "grad_mag": "grad_mag",
    "official_7gpu_neural": "Official 7-GPU",
    "curlwind_v051": "curlwind (r≤1550)",
    "curlwind_full_r": "curlwind (full r)",
    "merged_full_r_50_50": "Merged 50/50 (full r)",
}
COLORS = {
    "grad_mag": "#718096",
    "official_7gpu_neural": "#2b6cb0",
    "curlwind_v051": "#ed8936",
    "curlwind_full_r": "#c05621",
    "merged_full_r_50_50": "#2f855a",
}


def main() -> None:
    d10 = json.loads(R10.read_text(encoding="utf-8"))
    d30 = json.loads(R30.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    fig.suptitle(
        f"curlwind v0.6.2 — Full-Radius (r≤3250) 10k Ablation & 30,000-Step Unmodified fit_spiral.py CLI (PHercParis4, zero patches)\n"
        f"ScrollPrize/villa {d30['villa_commit'][:7]} · C++ vc_object_store/vc_reader/vc_spiral · Triton {d30['triton_version']} · {d30['cuda_device']} · 0 nonfinite grads",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )

    err_kw = dict(ecolor="#222", elinewidth=1.0, capsize=2.8, capthick=1.0)

    # Panel A: 10k-step 3-seed ablation (ALL MAE vs r>1550 MAE)
    ax = axes[0, 0]
    x = np.arange(len(ORDER_10))
    w = 0.37
    all_mu = [d10["conditions"][c]["summary"]["eval_all_radii"]["mae_mean"] for c in ORDER_10]
    all_sd = [d10["conditions"][c]["summary"]["eval_all_radii"]["mae_std"] for c in ORDER_10]
    gt_mu = [d10["conditions"][c]["summary"]["eval_r_gt_1550"]["mae_mean"] for c in ORDER_10]
    gt_sd = [d10["conditions"][c]["summary"]["eval_r_gt_1550"]["mae_std"] for c in ORDER_10]

    b1 = ax.bar(x - w / 2, all_mu, w, yerr=all_sd, error_kw=err_kw,
                label="ALL radii (n=2,429)", color=[COLORS[c] for c in ORDER_10], edgecolor="white")
    b2 = ax.bar(x + w / 2, gt_mu, w, yerr=gt_sd, error_kw=err_kw,
                label="Outer r>1550 (n=148)", color=[COLORS[c] for c in ORDER_10], alpha=0.48, edgecolor="#222", linewidth=0.6)
    ax.set_ylim(0, 1.76)
    for rect, mu, sd in zip(b1, all_mu, all_sd):
        ax.text(rect.get_x() + rect.get_width() / 2, mu + sd + 0.025, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.6)
    for rect, mu, sd in zip(b2, gt_mu, gt_sd):
        ax.text(rect.get_x() + rect.get_width() / 2, mu + sd + 0.025, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.annotate("−32.9%\nouter MAE", xy=(3 + w / 2, gt_mu[3] + 0.13), xytext=(3.68, 1.50),
                arrowprops=dict(arrowstyle="->", color="#c05621", lw=1.15, connectionstyle="arc3,rad=-0.12"),
                fontsize=7.6, color="#9c4221", fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fffaf0", ec="#fbd38d", lw=0.7))
    ax.set_xticks(x, [LABELS[c] for c in ORDER_10], fontsize=8.0)
    ax.set_ylabel("Held-out GT MAE (wraps) ↓")
    ax.set_title("A. 10k Steps (3 Seeds): Full-Radius Closes Outer Gap")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(axis="y", alpha=0.22)

    # Panel B: 30k-step ALL radii — MAE vs Median vs Exact %
    ax = axes[0, 1]
    x3 = np.arange(len(ORDER_30))
    w3 = 0.27
    mae30 = [d30["conditions"][c]["runs"][0]["eval_all_radii"]["mae"] for c in ORDER_30]
    med30 = [d30["conditions"][c]["runs"][0]["eval_all_radii"]["median_abs_err"] for c in ORDER_30]
    ex30 = [d30["conditions"][c]["runs"][0]["eval_all_radii"]["exact_0p5"] * 100.0 for c in ORDER_30]

    bm = ax.bar(x3 - w3, mae30, w3, color=[COLORS[c] for c in ORDER_30], edgecolor="white", label="Mean MAE (left)")
    bd = ax.bar(x3, med30, w3, color=[COLORS[c] for c in ORDER_30], alpha=0.52, edgecolor="#222", linewidth=0.6, label="Median |err| (left)")
    ax.set_ylim(0, 2.05)
    ax.set_ylabel("Error (wraps) ↓")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    be = ax2.bar(x3 + w3, ex30, w3, color="#2d3748", alpha=0.22, edgecolor="#1a202c", linewidth=0.8, hatch="//", label="Exact <0.5 % (right)")
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Exact integer accuracy (%) ↑")
    for rect, v in zip(bm, mae30):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for rect, v in zip(bd, med30):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    for rect, v in zip(be, ex30):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x3, [LABELS[c] for c in ORDER_30], fontsize=8.2)
    ax.set_title("B. 30k Steps (seed=0): Mean vs Median vs Exact %")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.7, loc="upper left")
    ax.grid(axis="y", alpha=0.22)

    # Panel C: 30k-step Radial Shell Breakdown (ALL outliers in r<600 cid=16)
    ax = axes[1, 0]
    rad_keys = ["r_0_600", "r_600_1000", "r_1000_1550", "r_1550_plus"]
    rad_labels = ["[0, 600)\n(n=1,247, core)", "[600, 1000)\n(n=611)", "[1000, 1550)\n(n=423)", "[1550, 3250]\n(n=148)"]
    xr = np.arange(len(rad_keys))
    wr = 0.19
    for idx, c in enumerate(ORDER_30):
        vals = [d30["conditions"][c]["runs"][0]["eval_by_radius"][rk]["mae"] for rk in rad_keys]
        off = (idx - 1.5) * wr
        bars = ax.bar(xr + off, vals, wr, color=COLORS[c], edgecolor="white", label=SHORT[c])
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_ylim(0, 3.05)
    ax.annotate("All |err|>4 outliers\n(167/224/249 pairs)\nare in cid=16 core",
                xy=(0.15, 2.38), xytext=(1.15, 2.38),
                arrowprops=dict(arrowstyle="->", color="#742a2a", lw=1.0),
                fontsize=7.6, color="#742a2a", va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#feb2b2", lw=0.7))
    ax.set_xticks(xr, rad_labels, fontsize=8.2)
    ax.set_ylabel("Held-out GT MAE (wraps) ↓")
    ax.set_title("C. 30k Steps Radial Breakdown (cid=16 Core vs Outer)")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.22)

    # Panel D: 30k-step shell_outer_error_mean convergence curve (log scale)
    ax = axes[1, 1]
    for c in ORDER_30:
        hist = d30["conditions"][c]["runs"][0]["metrics_history"]
        its = [h["iteration"] for h in hist if "shell_outer_error_mean" in h["metrics"]]
        errs = [max(float(h["metrics"]["shell_outer_error_mean"]), 1e-2) for h in hist if "shell_outer_error_mean" in h["metrics"]]
        final = errs[-1]
        ax.plot(its, errs, color=COLORS[c], lw=1.7, label=f"{SHORT[c]} ({final:.3f} vx)")
    ax.set_yscale("log")
    ax.set_xlim(0, 30000)
    ax.set_xlabel("Optimization iteration (fit_spiral.py)")
    ax.set_ylabel("shell_outer_error_mean (vx, log) ↓")
    ax.set_title("D. 30k-Step Outer-Shell Convergence (0 nonfinite grads)")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(True, which="both", alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.935])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
