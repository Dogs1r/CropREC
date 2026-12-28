"""Post-evaluation diagnosis only. Run from repository root with PYTHONPATH=."""

import csv
import json
import runpy
from pathlib import Path

from src.pipeline.geometry import area, intersection

root = Path("outputs_v2/cropvlm_evaluation/eval_b192")
rows = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()]
data = {r["sample_id"]: r for r in json.loads(Path("outputs_v2/test_eval.json").read_text())}


def examine(p):
    r = data[p["sample_id"]]
    gt = r["gt_bbox"]

    def coverage(box):
        return area(intersection(box, gt)) / area(gt)

    c = p["continuous"]["continuous_grpo"]
    full = p["single_iou"] >= 0.5
    cont = c["iou"] >= 0.5
    action = p["actions"]["geom_text_vision_grpo"]
    return {
        "sample_id": r["sample_id"],
        "group": p["group"],
        "unseen": not (p["seen_train"] or p["seen_val"]),
        "first_candidate_coverage": coverage(p["stage1"]["candidates"][0]["bbox"])
        if p["stage1"]["candidates"]
        else 0,
        "max_action_coverage": max(map(coverage, p["boxes"])),
        "chosen_discrete_coverage": coverage(p["boxes"][action]),
        "continuous_coverage": coverage(c["box"]),
        "full_ok": full,
        "cont_ok": cont,
        "oracle_ok": max(p["ious"]) >= 0.5,
    }


cases = [examine(p) for p in rows]
with (root / "coverage.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(cases[0]))
    w.writeheader()
    w.writerows(cases)


def count(m):
    losses = [r for r in m if r["full_ok"] and not r["cont_ok"]]
    fails = [r for r in m if not r["cont_ok"]]
    return {
        "n": len(m),
        "cont_failures": len(fails),
        "wins": sum(r["cont_ok"] and not r["full_ok"] for r in m),
        "losses": len(losses),
        "cont_coverage_under_half": sum(r["continuous_coverage"] < 0.5 for r in fails),
        "cont_coverage_under_half_among_losses": sum(
            r["continuous_coverage"] < 0.5 for r in losses
        ),
        "cont_coverage_full_among_losses": sum(r["continuous_coverage"] == 1 for r in losses),
        "no_action_covers_half": sum(r["max_action_coverage"] < 0.5 for r in m),
        "no_action_succeeds": sum(not r["oracle_ok"] for r in m),
        "full_win_no_action_succeeds": sum(r["full_ok"] and not r["oracle_ok"] for r in m),
        "full_win_no_action_covers_half": sum(
            r["full_ok"] and r["max_action_coverage"] < 0.5 for r in m
        ),
    }


groups = {
    "all": count(cases),
    "unseen_train_val": count([r for r in cases if r["unseen"]]),
}
for g in sorted({r["group"] for r in cases}):
    groups[g] = count([r for r in cases if r["group"] == g])
paired = runpy.run_path("scripts/08_report_cropvlm.py")["paired"]
groups["additional_pairs"] = [
    paired(rows, "continuous_grpo", v) for v in ("fixed_3.5", "continuous_sft")
]
(root / "coverage.json").write_text(json.dumps(groups, indent=2))
print(groups["all"], groups["both_hard"], groups["additional_pairs"])
