import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from src.pipeline.cropvlm import coarse_input, load_config, score
from src.pipeline.runner import records
from src.selectors.cropvlm_continuous import load_continuous_selector
from src.selectors.cropvlm_learning import restore
from src.selectors.cropvlm_selector import ACTION_NAMES, action_proposal

base = Path("outputs_v2")
d = base / "cropvlm_evaluation/eval_b192"
doc = json.loads((d / "summary.json").read_text())
spec = json.loads((d / "spec.json").read_text())
preds = records(d / "predictions.jsonl")
rows = {r["sample_id"]: r for r in json.loads((base / "test_eval.json").read_text())}
assert preds.keys() == rows.keys() and len(rows) == 500
cfg = load_config()
models = {}
conts = {}
for key, expected in spec["checkpoints"].items():
    if key.startswith("continuous_"):
        path = base / "cropvlm_continuous" / (key.split("_")[-1] + ".pt")
        conts[key] = load_continuous_selector(cfg, path)
    else:
        path = base / "cropvlm_models" / (key + ".pt")
        models[key] = restore(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
assert len(models) == 9 and len(conts) == 2
chosen = doc["selected_on_val"]
fixed = doc["fixed_on_val"]
out = []
for sid, p in preds.items():
    r = rows[sid]
    inp = coarse_input(r, p["stage1"], 128)
    assert p["boxes"] == [action_proposal(inp, i, cfg).bbox for i in range(6)]
    assert len(p["actions"]) == 9 and all(0 <= i < 6 for i in p["actions"].values())
    assert p["ious"] == [score(b, r["gt_bbox"]) for b in p["predictions"]]
    assert p["single_iou"] == score(p["single_prediction"], r["gt_bbox"])
    assert max([p["single_tokens"], *p["tokens"]]) <= 192
    for name, c in p["continuous"].items():
        assert c["tokens"] <= 192 and c["iou"] == score(c["prediction"], r["gt_bbox"])
        assert conts[name].select(inp)[0].bbox == c["box"]
    x = p["actions"][chosen]
    out.append(
        {
            "sample_id": sid,
            "group": p["group"],
            "unseen_train_val": not (p["seen_train"] or p["seen_val"]),
            "action": ACTION_NAMES[x],
            "ref_available": bool(inp.reference_objects),
            "single_same": p["single_iou"],
            "fixed_1_8": p["ious"][1],
            "chosen_discrete": p["ious"][x],
            "continuous_grpo": p["continuous"]["continuous_grpo"]["iou"],
            "continuous_sft": p["continuous"]["continuous_sft"]["iou"],
            "oracle": max(p["ious"]),
            "tokens": p["tokens"][x],
        }
    )
for col, method in [
    ("chosen_discrete", chosen),
    ("continuous_sft", "continuous_sft"),
    ("continuous_grpo", "continuous_grpo"),
    ("fixed_1_8", "fixed_1.8"),
    ("single_same", "single_same"),
    ("oracle", "oracle_all"),
]:
    ref = doc["groups"]["all"]["scores"][method]
    assert sum(r[col] >= 0.5 for r in out) / 500 == ref["acc05"]
    assert sum(r[col] >= 0.75 for r in out) / 500 == ref["acc075"]
    assert math.isclose(statistics.mean(r[col] for r in out), ref["miou"])
with (d / "paired_iou.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
print(
    "Verified",
    len(rows),
    "IDs,",
    len(spec["checkpoints"]),
    "checkpoint hashes, all action boxes, predictions, IoUs and budgets.",
)
print(
    "Six action ref fallback",
    sum(r["action"] == "target_plus_ref_union" and not r["ref_available"] for r in out),
)
print(
    "Total calls (main VLM, incl. oracle diagnostic):",
    len(rows) * 4 + sum(len(set(map(tuple, p["boxes"]))) for p in preds.values()),
)
