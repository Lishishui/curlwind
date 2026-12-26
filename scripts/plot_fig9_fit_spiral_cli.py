"""Generate Figure 9: Unmodified ScrollPrize/villa fit_spiral.py CLI end-to-end (WSL2 + vc_object_store + Triton)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results_fit_spiral_cli.json"
OUT = REPO / "docs" / "figures" / "fig9_fit_spiral_cli_e2e.png"

ORDER = ["grad_mag", "official_7gpu_neural", "merged_50_50", "curlwind_v051"]
LABELS = {
    "grad_mag": "grad_mag\n(dense)",
    "official_7gpu_neural": "Official 7-GPU\nneural store",
    "merged_50_50": "Merged 50/50\n(Official+curlwind)",
    "curlwind_v051": "curlwind v0.5.1\n(CPU-only store)",
}
SHORT = {
    "grad_mag": "grad_mag",
    "official_7gpu_neural": "Official 7-GPU",
    "merged_50_50": "Merged 50/50",
    "curlwind_v051": "curlwind v0.5.1",
}
COLORS = {
    "grad_mag": "#8b8f99",
    "official_7gpu_neural": "#2b6cb0",
    "merged_50_50": "#2f855a",
    "curlwind_v051": "#dd6b20",
}


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    conds = [c for c in ORDER if c in data["conditions"]]
    steps = data["conditions"][conds[0]]["runs"][0]["steps"]
    dr_gt = data["dr_true_gt_median"]
    n_r1550 = data["n_gt_r_le_1550"]
    n_all = data["n_gt_all_radii"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.suptitle(
        f"Unmodified ScrollPrize/villa ({data['villa_commit'][:7]}) fit_spiral.py CLI — PHercParis4 (z=15308–15564, {steps:,} steps)\n"
        f"WSL2 Ubuntu · C++ vc_object_store + vc_reader + vc_spiral · PyTorch {data['torch_version']} · Triton {data['triton_version']} · {data['cuda_device']}",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Held-out GT MAE (r<=1550 vs ALL radii)
    ax = axes[0, 0]
    x = np.arange(len(conds))
    w = 0.36
    mae_r = [data["conditions"][c]["runs"][0]["eval_r1550"]["mae"] for c in conds]
    mae_a = [data["conditions"][c]["runs"][0]["eval_all_radii"]["mae"] for c in conds]
    b1 = ax.bar(x - w / 2, mae_r, w, label=f"r ≤ 1550 (n={n_r1550:,})", color=[COLORS[c] for c in conds], edgecolor="white")
    b2 = ax.bar(x + w / 2, mae_a, w, label=f"ALL radii (n={n_all:,})", color=[COLORS[c] for c in conds], alpha=0.55, edgecolor="#222", linewidth=0.6)
    ymax = max(mae_r + mae_a) * 1.24
    ax.set_ylim(0, ymax)
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + ymax * 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + ymax * 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [LABELS[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Held-out GT MAE (wraps) ↓")
    ax.set_title("A. Held-Out Relative-Winding Error (Lower is Better)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Exact integer accuracy (<0.5 wraps) & Scale Ratio annotation
    ax = axes[0, 1]
    ex_r = [data["conditions"][c]["runs"][0]["eval_r1550"]["exact_0p5"] * 100.0 for c in conds]
    ex_a = [data["conditions"][c]["runs"][0]["eval_all_radii"]["exact_0p5"] * 100.0 for c in conds]
    rats = [data["conditions"][c]["runs"][0]["eval_all_radii"]["median_scale_ratio"] for c in conds]
    b1 = ax.bar(x - w / 2, ex_r, w, label=f"r ≤ 1550 (n={n_r1550:,})", color=[COLORS[c] for c in conds], edgecolor="white")
    b2 = ax.bar(x + w / 2, ex_a, w, label=f"ALL radii (n={n_all:,})", color=[COLORS[c] for c in conds], alpha=0.55, edgecolor="#222", linewidth=0.6)
    ymax_e = max(ex_r + ex_a) * 1.42
    ax.set_ylim(0, ymax_e)
    for i, (r1, r2) in enumerate(zip(b1, b2)):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + ymax_e * 0.015, f"{r1.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + ymax_e * 0.015, f"{r2.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax.text(x[i], ymax_e * 0.84, f"rat={rats[i]:.3f}", ha="center", va="center", fontsize=7.5, color="#333",
                bbox=dict(boxstyle="round,pad=0.2", fc="#f7f7f7", ec="#cccccc", lw=0.6))
    ax.set_xticks(x, [LABELS[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Exact (< 0.5 wraps) % ↑")
    ax.set_title("B. Exact Accuracy & Median Δw_pred / Δw_gt Ratio")
    ax.legend(frameon=False, fontsize=8.3, loc="upper center", ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: Shell outer error convergence (log scale) from metrics.jsonl
    ax = axes[1, 0]
    for c in conds:
        hist = data["conditions"][c]["runs"][0]["metrics_history"]
        its = [h["iteration"] for h in hist if "shell_outer_error_mean" in h.get("metrics", {})]
        vals = [max(h["metrics"]["shell_outer_error_mean"], 1e-2) for h in hist if "shell_outer_error_mean" in h.get("metrics", {})]
        if its:
            ax.plot(its, vals, label=SHORT[c], color=COLORS[c], linewidth=1.8, alpha=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("Optimization iteration")
    ax.set_ylabel("Shell outer error mean (vx, log)")
    ax.set_title("C. Outer-Shell Alignment Convergence (Log Scale)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)

    # Panel D: Final dr_per_winding vs GT median & dense_normals_loss
    ax = axes[1, 1]
    drs = [data["conditions"][c]["runs"][0]["dr_final"] for c in conds]
    bars = ax.bar(x, drs, width=0.52, color=[COLORS[c] for c in conds], edgecolor="white")
    ax.axhline(dr_gt, color="#c53030", linestyle="--", linewidth=1.6, label=f"GT median dr = {dr_gt:.2f} vx")
    ax.axhline(16.0, color="#555555", linestyle=":", linewidth=1.2, label="Init dr = 16.00 vx")
    ax.set_ylim(0, max(dr_gt, max(drs)) * 1.25)
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + dr_gt * 0.02, f"{h:.2f} vx", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, [LABELS[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("dr_per_winding (L2 vx / wrap)")
    ax.set_title("D. Final Spiral Pitch vs Held-Out GT Median")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(rect=[0, 0.01, 1, 0.925])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
