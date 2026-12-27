"""Generate Figure 9: 3-seed unmodified ScrollPrize/villa fit_spiral.py CLI end-to-end (WSL2 + C++ vc_object_store + Triton)."""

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


def _stat(entry: dict, block: str, metric: str) -> tuple[float, float]:
    s = entry.get("summary")
    if s and block in s and f"{metric}_mean" in s[block]:
        return float(s[block][f"{metric}_mean"]), float(s[block][f"{metric}_std"])
    vals = [float(r[block][metric]) for r in entry["runs"]]
    return float(np.mean(vals)), float(np.std(vals))


def _hop_stat(entry: dict, hop: str, metric: str) -> tuple[float, float]:
    s = entry.get("summary")
    if s and "eval_by_hop" in s and hop in s["eval_by_hop"]:
        b = s["eval_by_hop"][hop]
        return float(b[f"{metric}_mean"]), float(b[f"{metric}_std"])
    vals = [float(r["eval_by_hop"][hop][metric]) for r in entry["runs"]]
    return float(np.mean(vals)), float(np.std(vals))


def main() -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    conds = [c for c in ORDER if c in data["conditions"]]
    n_seeds = len(data["conditions"][conds[0]]["runs"])
    steps = data["conditions"][conds[0]]["runs"][0]["steps"]
    n_r1550 = data["n_gt_r_le_1550"]
    n_rgt = data.get("n_gt_r_gt_1550", 148)
    n_all = data["n_gt_all_radii"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.5))
    fig.suptitle(
        f"Unmodified ScrollPrize/villa ({data['villa_commit'][:7]}) fit_spiral.py CLI — PHercParis4 (z=15308–15564, {steps:,} steps, {n_seeds} seeds)\n"
        f"WSL2 Ubuntu · C++ vc_object_store + vc_reader + vc_spiral · PyTorch {data['torch_version']} · Triton {data['triton_version']} · {data['cuda_device']}",
        fontsize=11.3,
        fontweight="bold",
        y=0.985,
    )

    x = np.arange(len(conds))
    w = 0.36
    err_kw = dict(ecolor="#222", elinewidth=1.0, capsize=3, capthick=1.0)

    # Panel A: Held-out GT MAE (r<=1550 vs ALL radii, mean ± std)
    ax = axes[0, 0]
    mr = [_stat(data["conditions"][c], "eval_r1550", "mae") for c in conds]
    ma = [_stat(data["conditions"][c], "eval_all_radii", "mae") for c in conds]
    b1 = ax.bar(x - w / 2, [v[0] for v in mr], w, yerr=[v[1] for v in mr], error_kw=err_kw,
                label=f"r ≤ 1550 (n={n_r1550:,})", color=[COLORS[c] for c in conds], edgecolor="white")
    b2 = ax.bar(x + w / 2, [v[0] for v in ma], w, yerr=[v[1] for v in ma], error_kw=err_kw,
                label=f"ALL radii (n={n_all:,})", color=[COLORS[c] for c in conds], alpha=0.55, edgecolor="#222", linewidth=0.6)
    ymax = max(v[0] + v[1] for v in mr + ma) * 1.28
    ax.set_ylim(0, ymax)
    for rect, (mu, sd) in zip(b1, mr):
        ax.text(rect.get_x() + rect.get_width() / 2, mu + sd + ymax * 0.015, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.8)
    for rect, (mu, sd) in zip(b2, ma):
        ax.text(rect.get_x() + rect.get_width() / 2, mu + sd + ymax * 0.015, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x, [LABELS[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Held-out GT MAE (wraps) ↓")
    ax.set_title(f"A. Held-Out Winding Error ({n_seeds}-Seed Mean ± Std)")
    ax.legend(frameon=False, fontsize=8.3, loc="upper right", ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: Exact integer accuracy (<0.5 wraps) & Scale Ratio (mean ± std)
    ax = axes[0, 1]
    er = [(v[0] * 100.0, v[1] * 100.0) for v in (_stat(data["conditions"][c], "eval_r1550", "exact_0p5") for c in conds)]
    ea = [(v[0] * 100.0, v[1] * 100.0) for v in (_stat(data["conditions"][c], "eval_all_radii", "exact_0p5") for c in conds)]
    rats = [_stat(data["conditions"][c], "eval_all_radii", "median_scale_ratio") for c in conds]
    b1 = ax.bar(x - w / 2, [v[0] for v in er], w, yerr=[v[1] for v in er], error_kw=err_kw,
                label=f"r ≤ 1550 (n={n_r1550:,})", color=[COLORS[c] for c in conds], edgecolor="white")
    b2 = ax.bar(x + w / 2, [v[0] for v in ea], w, yerr=[v[1] for v in ea], error_kw=err_kw,
                label=f"ALL radii (n={n_all:,})", color=[COLORS[c] for c in conds], alpha=0.55, edgecolor="#222", linewidth=0.6)
    ymax_e = max(v[0] + v[1] for v in er + ea) * 1.42
    ax.set_ylim(0, ymax_e)
    for i, (r1, r2) in enumerate(zip(b1, b2)):
        ax.text(r1.get_x() + r1.get_width() / 2, er[i][0] + er[i][1] + ymax_e * 0.015, f"{er[i][0]:.1f}%", ha="center", va="bottom", fontsize=7.6)
        ax.text(r2.get_x() + r2.get_width() / 2, ea[i][0] + ea[i][1] + ymax_e * 0.015, f"{ea[i][0]:.1f}%", ha="center", va="bottom", fontsize=7.6)
        ax.text(x[i], ymax_e * 0.84, f"rat={rats[i][0]:.3f}", ha="center", va="center", fontsize=7.5, color="#333",
                bbox=dict(boxstyle="round,pad=0.2", fc="#f7f7f7", ec="#cccccc", lw=0.6))
    ax.set_xticks(x, [LABELS[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("Exact (< 0.5 wraps) % ↑")
    ax.set_title("B. Exact Accuracy & Median Δw_pred / Δw_gt Ratio")
    ax.legend(frameon=False, fontsize=8.3, loc="upper center", ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: In-ROI (r<=1550) vs Out-of-ROI (r>1550) MAE
    ax = axes[1, 0]
    mg = [_stat(data["conditions"][c], "eval_r_gt_1550", "mae") for c in conds]
    b1 = ax.bar(x - w / 2, [v[0] for v in mr], w, yerr=[v[1] for v in mr], error_kw=err_kw,
                label=f"In-ROI r ≤ 1550 (n={n_r1550:,})", color=[COLORS[c] for c in conds], edgecolor="white")
    b2 = ax.bar(x + w / 2, [v[0] for v in mg], w, yerr=[v[1] for v in mg], error_kw=err_kw,
                label=f"Out-of-ROI r > 1550 (n={n_rgt:,})", color=[COLORS[c] for c in conds], alpha=0.45, hatch="//", edgecolor="#222", linewidth=0.6)
    ymax_c = max(v[0] + v[1] for v in mr + mg) * 1.28
    ax.set_ylim(0, ymax_c)
    for rect, (mu, sd) in zip(b1, mr):
        ax.text(rect.get_x() + rect.get_width() / 2, mu + sd + ymax_c * 0.015, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.8)
    for rect, (mu, sd) in zip(b2, mg):
        ax.text(rect.get_x() + rect.get_width() / 2, mu + sd + ymax_c * 0.015, f"{mu:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x, [LABELS[c] for c in conds], fontsize=8.5)
    ax.set_ylabel("MAE (wraps) ↓")
    ax.set_title("C. In-ROI vs Out-of-ROI (curlwind has 0 rays r>1550)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel D: Hop-bucket MAE across all radii (ALL GT)
    ax = axes[1, 1]
    hops = ["hop_1", "hop_2_5", "hop_6_15", "hop_16_plus"]
    hop_labels = ["Δw = 1", "Δw = 2–5", "Δw = 6–15", "Δw ≥ 16"]
    xh = np.arange(len(hops))
    wh = 0.19
    offsets = np.linspace(-1.5 * wh, 1.5 * wh, len(conds))
    for off, c in zip(offsets, conds):
        vals = [_hop_stat(data["conditions"][c], h, "mae") for h in hops]
        ax.bar(xh + off, [v[0] for v in vals], wh, yerr=[v[1] for v in vals], error_kw=dict(ecolor="#222", elinewidth=0.8, capsize=2),
               label=SHORT[c], color=COLORS[c], edgecolor="white")
    ax.set_xticks(xh, hop_labels, fontsize=8.8)
    ax.set_ylabel("MAE (wraps) ↓")
    ax.set_title("D. Held-Out Error by Winding Separation (ALL Radii)")
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(rect=[0, 0.01, 1, 0.925])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
