"""Recompute the validation results, geometric ceilings, and paired image-cluster bootstrap.
Run after generating validation predictions with diagnose, variants and repair.
"""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[2] / "outputs_v2" / "b_diagnosis"
D = HERE / "runs"
R = HERE.parent
INPUT = HERE / "inputs.json"
NAMES = [
    "full64",
    "full128",
    "full192",
    "full256",
    "local64",
    "local128",
    "local192",
    "center128",
    "gt128",
    "repair128",
    "dual64",
    "gray64",
    "dual128",
    "coarse128",
    "high64",
    "high128",
    "simple64",
    "simple128",
]


def load(f):
    rows = [json.loads(s) for s in f.read_text().splitlines()]
    result = {r["sample_id"]: r for r in rows}
    assert len(result) == len(rows) == 250
    return result


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(b, g):
    return max(0, min(b[2], g[2]) - max(b[0], g[0])) * max(0, min(b[3], g[3]) - max(b[1], g[1]))


def iou(b, g):
    if b is None:
        return 0
    x = inter(b, g)
    return x / (area(b) + area(g) - x)


def save_inputs():
    val = json.loads((R / "test_val.json").read_text())
    train = json.loads((R / "test_train.json").read_text())

    def h(r):
        return hashlib.sha256((HERE.parents[1] / r["image_path"]).read_bytes()).hexdigest()

    known = {h(r) for r in train}
    st = load(R / "cropvlm_cache/stage1_val_bg64.jsonl")
    old = load(R / "cropvlm_continuous/grpo_val.jsonl")
    fixed = load(R / "cropvlm_cache/offline_rewards_val.jsonl")
    results = {}
    for r in val:
        sid = r["sample_id"]
        s = st[sid]
        key = h(r)
        results[sid] = {
            "hash": key,
            "seen_train": key in known,
            "request": r["expression"],
            "gt": r["gt_bbox"],
            "group": r["meta"]["slice"],
            "coarse": s["candidates"][0]["bbox"],
            "n_cands": len(s["candidates"]),
            "n_refs": len(s["reference_objects"]),
            "conf": s["candidates"][0].get("score"),
            "bg": s["total_visual_tokens"],
            "old": old[sid],
            "actions": fixed[sid]["boxes"],
            "action_ious": fixed[sid]["ious"],
        }
    INPUT.write_text(json.dumps(results, ensure_ascii=False))


def paired(sids, a, b, threshold=0.5):
    diffs = [int(T[a][k]["iou"] >= threshold) - int(T[b][k]["iou"] >= threshold) for k in sids]
    groups = defaultdict(list)
    for k, d in zip(sids, diffs, strict=True):
        groups[X[k]["hash"]].append(d)
    pts = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(42)
    samples = []
    for _ in range(2000):
        items = rng.choices(pts, k=len(pts))
        samples.append(100 * sum(d for d, n in items) / sum(n for d, n in items))
    samples.sort()
    return {
        "n": len(sids),
        "images": len(pts),
        "wins": diffs.count(1),
        "losses": diffs.count(-1),
        "delta_pp": 100 * sum(diffs) / len(diffs),
        "ci95_pp": [round(samples[50], 2), round(samples[1950], 2)],
    }


def summary(sids, name):
    rows = [T[name][k] for k in sids]
    return {
        "n": len(sids),
        "hits": sum(r["iou"] >= 0.5 for r in rows),
        "high": sum(r["iou"] >= 0.75 for r in rows),
        "miou": round(mean(r["iou"] for r in rows), 5),
        "tokens": round(mean(r["tokens"] for r in rows), 3),
        "fail": sum(r["prediction"] is None for r in rows),
        "miss_half": sum(
            inter(T[name][k].get("crop", [0, 0, 640, 480]), X[k]["gt"]) < 0.5 * area(X[k]["gt"])
            for k in sids
        ),
        "zero": sum(r["iou"] == 0 for r in rows),
    }


def validate():
    for name, table in T.items():
        assert set(table) == set(X)
        for k, v in table.items():
            g = X[k]["gt"]
            assert abs(iou(v["prediction"], g) - v["iou"]) < 1e-9
            assert v["tokens"] <= v["cap"]
            if name == "coarse128":
                assert v["tokens"] == sum(v["visual_tokens_per_image"])
                continue
            assert v["tokens"] == v["stage1_tokens"] + sum(v["stage2_tokens"])
            assert all(
                (w // 32) * (h // 32) == n
                for (w, h), n in zip(v["sizes"], v["stage2_tokens"], strict=True)
            )
            assert (
                v["prediction"] is None
                or abs(inter(v["prediction"], v["crop"]) - area(v["prediction"])) < 1e-5
            )
            if name.startswith(("local", "dual", "gray")):
                assert v["crop"] == X[k]["old"]["boxes"][0]
            if name == "local128":
                assert (
                    v["prediction"] == X[k]["old"]["predictions"][0]
                    and v["tokens"] == X[k]["old"]["tokens"][0]
                )
            if name in ("repair128", "center128"):
                a, b = v["crop"], X[k]["old"]["boxes"][0]
                assert a[2] - a[0] == b[2] - b[0] and a[3] - a[1] == b[3] - b[1]
                assert v["tokens"] == X[k]["old"]["tokens"][0]
            if name in ("high64", "high128"):
                assert v["stage1_tokens"] == T["coarse128"][k]["tokens"]
            elif name in ("simple64", "simple128"):
                assert v["stage1_tokens"] == T[name.replace("simple", "full")][k]["tokens"]
            elif name.startswith("full"):
                assert v["stage1_tokens"] == 0
            else:
                assert v["stage1_tokens"] == X[k]["bg"]
            if name.startswith(("dual", "gray")):
                assert v["stage2_tokens"][1] == X[k]["bg"]
                cap = name[4:]
                assert v["stage2_tokens"][0] == T["local" + cap][k]["stage2_tokens"][0]
            if name == "high128":
                assert v["crop"] == T["high64"][k]["crop"]


def cov(k, name):
    g = X[k]["gt"]
    return inter(T[name][k]["crop"], g) / area(g)


def strata():
    groups = defaultdict(list)
    for k, data in X.items():
        c = iou(data["coarse"], data["gt"])
        a = cov(k, "local128")
        groups["all"].append(k)
        groups["coarse_zero" if c == 0 else "coarse_mild" if c < 0.5 else "coarse_hit"].append(k)
        groups["crop_missing" if a < 0.5 else "crop_partial" if a < 1 else "crop_full"].append(k)
        groups["train_seen" if data["seen_train"] else "unseen_train"].append(k)
        groups[data["group"]].append(k)
        if a >= 0.5:
            groups["crop_possible"].append(k)
        if data["group"] in ("both_hard", "context_heavy"):
            groups["relation"].append(k)
        if a == 0:
            groups["crop_zero"].append(k)
        if T["full192"][k]["iou"] >= 0.5 > T["local128"][k]["iou"]:
            groups["net_loss_examples"].append(k)
        boxes = data["actions"]
        g = data["gt"]
        if min(inter(boxes[i], g) for i in (1, 3)) == area(g):
            groups["both_fixed_full"].append(k)
    return groups


def export():
    validate()
    groups = strata()
    results = {g: {name: summary(s, name) for name in T} for g, s in groups.items()}
    extra = {}
    for g, s in groups.items():
        extra[g] = {
            "anchor_hits": sum(iou(X[k]["coarse"], X[k]["gt"]) >= 0.5 for k in s),
            "fixed18_hits": sum(X[k]["action_ious"][1] >= 0.5 for k in s),
            "fixed35_hits": sum(X[k]["action_ious"][3] >= 0.5 for k in s),
            "oracle_hits": sum(max(X[k]["action_ious"]) >= 0.5 for k in s),
        }
    comps = {}
    for pair in (
        "local128 full192",
        "center128 local128",
        "gt128 local128",
        "gt128 center128",
        "repair128 local128",
        "center128 repair128",
        "repair128 full192",
        "local64 full128",
        "local192 full256",
        "local192 local128",
        "local128 local64",
        "dual64 local128",
        "dual64 local64",
        "dual64 gray64",
        "dual128 local128",
        "dual128 local192",
        "high64 local128",
        "high64 full192",
        "high128 local128",
        "high128 full256",
        "high128 local192",
        "high64 local64",
        "high128 high64",
        "simple64 local128",
        "simple128 high64",
        "simple128 full192",
        "simple128 simple64",
        "coarse128 full128",
    ):
        a, b = pair.split()
        if a not in T or b not in T:
            continue
        comps[a + "-" + b] = paired(groups["all"], a, b)
        if pair in (
            "local128 full192",
            "gt128 local128",
            "repair128 local128",
            "dual64 gray64",
            "high64 local128",
            "high64 full192",
            "high128 full256",
        ):
            comps[a + "-" + b + "@75"] = paired(groups["all"], a, b, 0.75)
    data = {
        "groups": results,
        "extra": extra,
        "paired": comps,
        "confidence_counts": dict(Counter(str(v["conf"]) for v in X.values())),
        "n_cands": dict(Counter(r["n_cands"] for r in X.values())),
    }
    (HERE / "summary.json").write_text(json.dumps(data, indent=2))
    cases = []
    for k, v in X.items():
        item = {
            "sample_id": k,
            "slice": v["group"],
            "seen_train_image": v["seen_train"],
            "coarse_iou": iou(v["coarse"], v["gt"]),
            "crop_gt_fraction": cov(k, "local128"),
            "fixed_1.8_iou": v["action_ious"][1],
            "fixed_3.5_iou": v["action_ious"][3],
        }
        for name, t in T.items():
            item[name + "_iou"] = t[k]["iou"]
            item[name + "_tokens"] = t[k]["tokens"]
        cases.append(item)
    with (HERE / "paired.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0])
        writer.writeheader()
        writer.writerows(cases)
    print(
        "All checks passed for",
        len(T),
        "runs,",
        len(X),
        "IDs,",
        len({r["hash"] for r in X.values()}),
        "distinct images",
    )
    for name, values in results["all"].items():
        print(name, values)


if __name__ == "__main__":
    import sys

    if not INPUT.exists():
        save_inputs()
    X = json.loads(INPUT.read_text())
    names = NAMES
    if "--partial" in sys.argv:
        names = [
            n
            for n in names
            if (D / (n + ".jsonl")).exists()
            and len((D / (n + ".jsonl")).read_text().splitlines()) == 250
        ]
    T = {n: load(D / (n + ".jsonl")) for n in names}
    export()
