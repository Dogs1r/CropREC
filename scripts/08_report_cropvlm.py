"""Summarize frozen policy outputs. No fitting or parameter search here."""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.runner import records
from src.selectors.cropvlm_selector import ACTION_NAMES

CONTROL = "single_same"
ORACLES = ["oracle_fixed", "oracle_all"]


def action(r, name):
    if name in ACTION_NAMES:
        return ACTION_NAMES.index(name)
    if name in ORACLES:
        return max(range(4 if name == "oracle_fixed" else 6), key=r["ious"].__getitem__)
    return r["actions"][name]


def iou(r, name):
    if name in r.get("continuous", {}):
        return r["continuous"][name]["iou"]
    return r["single_iou"] if name == CONTROL else r["ious"][action(r, name)]


def stats(rows, name):
    hits = [iou(r, name) for r in rows]
    if name in rows[0].get("continuous", {}):
        tokens = [r["continuous"][name]["tokens"] for r in rows]
        actions = Counter()
    else:
        tokens = [
            r["single_tokens"] if name == CONTROL else r["tokens"][action(r, name)] for r in rows
        ]
        actions = Counter(action(r, name) for r in rows) if name != CONTROL else Counter()
    return {
        "n": len(hits),
        "acc05": mean(x >= 0.5 for x in hits),
        "acc075": mean(x >= 0.75 for x in hits),
        "miou": mean(hits),
        "tokens": mean(tokens),
        "actions": [actions[j] for j in range(6)],
    }


def paired(rows, name, control, draws=2000):
    """Resample distinct images, retaining all their expressions in each draw."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["image_hash"]].append(int(iou(r, name) >= 0.5) - int(iou(r, control) >= 0.5))
    terms = [(sum(values), len(values)) for values in groups.values()]
    rng = random.Random(42)
    sims = []
    for _ in range(draws):
        sample = rng.choices(terms, k=len(terms))
        sims.append(sum(x for x, _ in sample) / sum(n for _, n in sample))
    sims.sort()
    return {
        "control": control,
        "unique_images": len(terms),
        "wins": sum(values.count(1) for values in groups.values()),
        "losses": sum(values.count(-1) for values in groups.values()),
        "delta": sum(x for x, _ in terms) / len(rows),
        "ci95": [sims[int(draws * 0.025)], sims[int(draws * 0.975)]],
    }


def analyze(rows, chosen, fixed):
    methods = [
        CONTROL,
        *ACTION_NAMES,
        *rows[0]["actions"],
        *rows[0].get("continuous", {}),
        *ORACLES,
    ]
    subsets = {
        "all": rows,
        "unseen_train": [r for r in rows if not r["seen_train"]],
        "unseen_train_val": [r for r in rows if not (r["seen_train"] or r["seen_val"])],
    }
    for group in ("detail_heavy", "context_heavy", "both_hard", "other"):
        subsets[group] = [r for r in rows if r["group"] == group]
    out = {}
    for key, part in subsets.items():
        if not part:
            continue
        scores = {m: stats(part, m) for m in methods}
        diff = scores["oracle_all"]["acc05"] - scores[fixed]["acc05"]
        out[key] = {
            "scores": scores,
            "paired": [paired(part, chosen, c) for c in (CONTROL, fixed)],
            "continuous_paired": {
                k: [paired(part, k, c) for c in (CONTROL, fixed, chosen)]
                for k in rows[0].get("continuous", {})
            },
            "oracle_gap_fraction": (scores[chosen]["acc05"] - scores[fixed]["acc05"]) / diff
            if diff > 0
            else None,
        }
    return out


def table(stats_by_method):
    header = [
        "| Method | n | Acc@0.5 | Acc@0.75 | mIoU | Mean tokens |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    return header + [
        f"| {name} | {m['n']} | {m['acc05']:.1%} | {m['acc075']:.1%} | {m['miou']:.4f} | {m['tokens']:.1f} |"
        for name, m in stats_by_method.items()
    ]


def main(args):
    base = args.dest
    spec = json.loads((base / "spec.json").read_text())
    rows = list(records(base / "predictions.jsonl").values())
    val = json.loads((args.models / "validation.json").read_text())
    chosen = spec["validated"]
    fixed = max(
        ACTION_NAMES[:4], key=lambda k: tuple(val[k][m] for m in ("acc05", "acc075", "miou"))
    )
    if len(rows) != (500 if spec["split"] == "eval" else 50):
        raise ValueError("Incomplete results")
    report = analyze(rows, chosen, fixed)
    out = {"selected_on_val": chosen, "fixed_on_val": fixed, "groups": report}
    (base / "summary.json").write_text(json.dumps(out, indent=2))
    overview = report["all"]
    text = [
        "# CropREC B",
        "",
        f"Split {spec['split']}, budget {spec['budget']}, discrete validation winner {chosen}, fixed control {fixed}",
        "",
        "## Matched comparisons",
        "",
        *table(overview["scores"]),
        "",
        "The oracle uses annotations to choose an action retrospectively. Its tokens refer to the chosen crop only.",
        "",
        "## Paired changes in Acc@0.5",
        "",
        "| Subset | n | Control | Wins | Losses | Difference (pp) | 95% paired image bootstrap (pp) |",
        "|:--|--:|:--|--:|--:|--:|:--|",
    ]
    for group, part in report.items():
        for q in part["paired"]:
            a, b = q["ci95"]
            text.append(
                f"| {group} | {part['scores'][chosen]['n']} | {q['control']} | {q['wins']} | {q['losses']} | {100 * q['delta']:+.2f} | [{100 * a:+.2f}, {100 * b:+.2f}] |"
            )
    text += [
        "",
        "## Actions chosen by the discrete validation winner",
        "",
        "| Group | " + " | ".join(ACTION_NAMES) + " |",
        "|:--|" + "--:|" * 6,
    ]
    for group, part in report.items():
        text.append(
            f"| {group} | " + " | ".join(map(str, part["scores"][chosen]["actions"])) + " |"
        )
    text += [
        "",
        "Unseen subsets exclude byte-identical images shared with the specified development splits. This check cannot exclude near-duplicate scenes.",
        "The encoder runs outside the Qwen visual token count. Timings for batch inference measure amortized cost.",
        "",
    ]
    if overview["continuous_paired"]:
        text += [
            "## Paired changes for continuous policies",
            "",
            "| Policy | Control | Wins | Losses | Difference (pp) | 95% paired image bootstrap (pp) |",
            "|:--|:--|--:|--:|--:|:--|",
        ]
        for method, comparisons in overview["continuous_paired"].items():
            for q in comparisons:
                a, b = q["ci95"]
                text.append(
                    f"| {method} | {q['control']} | {q['wins']} | {q['losses']} | {100 * q['delta']:+.2f} | [{100 * a:+.2f}, {100 * b:+.2f}] |"
                )
    if "unseen_train_val" in report:
        text += [
            "",
            "## Subset without byte-identical training or validation images",
            "",
            *table(report["unseen_train_val"]["scores"]),
            "",
        ]
    (base / "REPORT.md").write_text("\n".join(text))
    print("\n".join(text[:26]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest", type=Path, default=Path("outputs_v2/cropvlm_evaluation/eval_b192")
    )
    parser.add_argument("--models", type=Path, default=Path("outputs_v2/cropvlm_models"))
    main(parser.parse_args())
