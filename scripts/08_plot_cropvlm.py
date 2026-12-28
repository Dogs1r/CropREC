"""Draw the method and action comparisons from the locked evaluation summary."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(root):
    report = json.loads((root / "summary.json").read_text())
    selected = report["selected_on_val"]
    fixed = report["fixed_on_val"]
    groups = report["groups"]
    scores = groups["all"]["scores"]
    methods = [
        ("single_same", "Full image"),
        *[
            (
                key,
                "Fixed " + key.split("_")[1] + "×" + (" (validation pick)" if key == fixed else ""),
            )
            for key in ("fixed_1.2", "fixed_1.8", "fixed_2.5", "fixed_3.5")
        ],
        ("candidate_union", "Candidate union"),
        ("target_plus_ref_union", "Target + reference"),
        ("geom_sft", "Geometry · SFT"),
        ("geom_grpo", "Geometry · GRPO"),
        ("geom_text_sft", "Geometry + text · SFT"),
        ("geom_text_grpo", "Geometry + text · GRPO"),
        ("geom_text_vision_sft", "Geometry + text + vision · SFT"),
        ("geom_text_vision_grpo", "Geometry + text + vision · GRPO"),
        ("continuous_sft", "Continuous · SFT"),
        ("continuous_grpo", "Continuous · GRPO"),
        ("oracle_all", "Oracle over six actions"),
    ]
    methods = [(k, v) for k, v in methods if k in scores]
    colors = ["#215879", "#C46130"]
    navy = "#1e3446"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(11.5, 8.3))
    fig.subplots_adjust(left=0.36, right=0.96, bottom=0.11, top=0.86)
    fig.text(
        0.04,
        0.93,
        "Localization accuracy at a fixed visual budget",
        fontsize=20,
        weight="bold",
    )
    n = scores[selected]["n"]
    budget = json.loads((root / "spec.json").read_text())["budget"]
    fig.text(
        0.04,
        0.884,
        f"RoboRefIt   /   {n} expressions   /   {budget} Qwen visual tokens max.   /   Bold marks the selected discrete policy",
        fontsize=11,
    )
    y = np.arange(len(methods))
    ax.set(
        yticks=y,
        yticklabels=[v for _, v in methods],
        xlim=(0, 100),
        ylim=(len(y) - 0.5, -0.5),
    )
    ax.tick_params(length=0, pad=8)
    for tick, (key, _) in zip(ax.get_yticklabels(), methods):
        if key == selected:
            tick.set_weight("bold")
    ax.grid(axis="x", color="#dde5eb")
    ax.set_axisbelow(True)
    ax.set_xlabel("Accuracy (%)")
    for k, lab, c in zip(["acc05", "acc075"], ["Acc@0.5", "Acc@0.75"], colors):
        values = [100 * scores[key][k] for key, _ in methods]
        ax.scatter(values, y, color=c, label=lab, s=62, zorder=2)
        for j, value in enumerate(values):
            ax.annotate(
                f"{value:.1f}",
                (value, j),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=11,
                color=c,
            )
    ax.legend(
        loc="lower left",
        frameon=False,
        bbox_to_anchor=(-0.53, -0.13),
        ncol=2,
        handletextpad=0.2,
        columnspacing=1,
    )
    fig.savefig(root / "methods.png", dpi=170)
    plt.close(fig)
    labels = [
        ("detail_heavy", "Detail"),
        ("context_heavy", "Context"),
        ("both_hard", "Both"),
        ("other", "Other"),
        ("all", "All"),
    ]
    labels = [(k, n) for k, n in labels if k in groups]
    actions = np.array([groups[k]["scores"][selected]["actions"] for k, _ in labels])
    fig, ax = plt.subplots(figsize=(11.5, 5.1))
    fig.subplots_adjust(left=0.21, right=0.96, bottom=0.19, top=0.78)
    fig.text(0.04, 0.90, "Which crop does the selector choose?", fontsize=20, weight="bold")
    fig.text(
        0.04,
        0.825,
        "Discrete policy   /   " + selected + "   /   Percent of expressions in each group",
        fontsize=11,
    )
    x = np.arange(len(labels))
    w = actions / actions.sum(1, keepdims=True) * 100
    left = np.zeros(len(labels))
    for j, (lab, c) in enumerate(
        zip(
            ["1.2×", "1.8×", "2.5×", "3.5×", "Candidates", "Target + ref."],
            ["#A4CCE1", "#6CA6C6", "#447BA1", "#1B4D73", "#357D71", "#D78A51"],
        )
    ):
        ax.barh(x, w[:, j], left=left, label=lab, height=0.65, color=c)
        for a, b, i in zip(left, w[:, j], x):
            if b >= 7:
                ax.text(
                    a + b / 2,
                    i,
                    f"{b:.0f}%",
                    ha="center",
                    va="center",
                    weight="bold",
                    fontsize=10,
                    color="white" if j in (2, 3, 4) else navy,
                )
        left += w[:, j]
    ax.set(
        yticks=x,
        yticklabels=[f"{label}   (n={int(a.sum())})" for (_, label), a in zip(labels, actions)],
        xticks=[],
        xlim=(0, 100),
    )
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=12)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.44, -0.04),
        ncol=6,
        frameon=False,
        columnspacing=1,
        fontsize=11,
    )
    fig.text(
        0.05,
        0.035,
        "The target + reference action falls back to 2.2× when no reference is available.",
        fontsize=10,
    )
    fig.savefig(root / "actions.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("outputs_v2/cropvlm_evaluation/eval_b192"))
    draw(p.parse_args().dest)
