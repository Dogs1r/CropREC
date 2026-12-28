"""Render the two main matched tables as a presentation graphic."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[2] / "outputs_v2" / "b_diagnosis"
r = json.loads((root / "summary.json").read_text())["groups"]["all"]
blue, red, navy, grey, teal = "#174D76", "#BD512F", "#102B42", "#587083", "#117868"
plt.rcParams.update(
    {
        "font.size": 12,
        "text.color": navy,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.labelcolor": grey,
        "font.family": "DejaVu Sans",
    }
)
fig, panels = plt.subplots(1, 2, figsize=(12.25, 6))
fig.subplots_adjust(left=0.075, right=0.963, top=0.725, bottom=0.20, wspace=0.20)
fig.text(0.042, 0.90, "How much detail survives a two-stage crop?", fontsize=21, fontweight="bold")
fig.text(
    0.042,
    0.836,
    "RoboRefIt   /   250 validation expressions   /   Qwen3.5-4B   /   Same first-stage boxes at every budget",
    color=grey,
    fontsize=12,
)
fig.legend(
    [
        Line2D([0], [0], color=blue, marker="o", lw=2.6, ms=7),
        Line2D([0], [0], color=red, marker="s", lw=2.6, ms=7),
    ],
    ["Single full image", "64 tokens for coarse localization, remainder for crop"],
    frameon=False,
    loc="lower left",
    bbox_to_anchor=(0.032, 0.014),
    ncol=2,
    fontsize=12,
)
budgets = [128, 192, 256]
for ax, metric, label in zip(
    panels, ["hits", "high"], ["Acc@0.5 (%)", "Acc@0.75 (%)"], strict=True
):
    ax.set_title(label, loc="left", fontweight="bold", fontsize=14, pad=13, color=navy)
    ax.set_xticks(budgets)
    ax.set_xlabel("Total visual token cap", labelpad=8)
    ax.set_xlim(111, 273)
    ax.set_ylim((54, 83) if metric == "hits" else (10, 76))
    ax.set_yticks([55, 60, 65, 70, 75, 80] if metric == "hits" else [10, 20, 30, 40, 50, 60, 70])
    ax.grid(axis="y", color="#DEE6EC", lw=0.85)
    ax.tick_params(axis="both", length=0, pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    for name, delta, c, m, offset in [("full", 0, blue, "o", 11), ("local", 64, red, "s", -18)]:
        values = [100 * r[name + str(b - delta)][metric] / 250 for b in budgets]
        ax.plot(budgets, values, marker=m, lw=2.7, ms=8, color=c)
        for b, y in zip(budgets, values, strict=True):
            ax.annotate(
                f"{y:.1f}",
                (b, y),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                fontweight="bold",
                color=c,
            )
fig.savefig(root / "budget.png", dpi=165, facecolor="white")
plt.close(fig)
