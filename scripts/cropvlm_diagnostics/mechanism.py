"""Geometry checks. No model loading or test data. Run after analyze.py."""

import json
import math
from collections import Counter

from analyze import HERE, NAMES, area, inter, iou, load


def max_length(lo, hi, L, g0, g1):
    # Superset of all attainable rounded endpoints for a side expansion in [0,2].
    start_min = max(0, math.floor(lo - 2 * (hi - lo)))
    end_max = min(L, math.ceil(hi + 2 * (hi - lo)))

    def overlap(a, b):
        return max(0, min(g1, b) - max(g0, a))

    best = 0
    if end_max - start_min >= 64:
        # All other large boxes are contained in this one.
        best = overlap(start_min, end_max)
    # Small frames are centered then expanded to 64. Check all integer endpoints.
    for a in range(max(start_min, math.ceil(hi) - 63), math.floor(lo) + 1):
        for b in range(math.ceil(hi), min(a + 63, end_max) + 1):
            x = max(0, min(L - 64, round((a + b - 64) / 2)))
            best = max(best, overlap(x, x + 64))
    return best


def maxcover(c, g):
    return (
        max_length(c[0], c[2], 640, g[0], g[2]) * max_length(c[1], c[3], 480, g[1], g[3]) / area(g)
    )


def pct(a, g):
    return inter(a, g) / area(g)


def stat(seq):
    return dict(Counter(seq))


def hit(v):
    return v["iou"] >= 0.5


def counts(a, b, keys):
    return {
        "both": sum(hit(a[k]) and hit(b[k]) for k in keys),
        "neither": sum(not hit(a[k]) and not hit(b[k]) for k in keys),
        "wins": sum(hit(a[k]) and not hit(b[k]) for k in keys),
        "losses": sum(not hit(a[k]) and hit(b[k]) for k in keys),
    }


if __name__ == "__main__":
    x = json.loads((HERE / "inputs.json").read_text())
    t = {n: load(HERE / "runs" / (n + ".jsonl")) for n in NAMES}
    out = {}
    a = t["local128"]
    b = t["full192"]
    miss = [k for k in x if pct(a[k]["crop"], x[k]["gt"]) < 0.5]
    off = [k for k in x if iou(x[k]["coarse"], x[k]["gt"]) == 0]
    full = [k for k in x if pct(a[k]["crop"], x[k]["gt"]) == 1]
    possible = [k for k in x if k not in miss]
    out["paired"] = {
        g: counts(a, b, ids)
        for g, ids in [
            ("all", list(x)),
            ("overlap", [k for k in x if k not in off]),
            ("zero", off),
            ("complete", full),
            ("feasible", possible),
            ("truncated", miss),
        ]
    }
    maxcs = {k: maxcover(v["coarse"], v["gt"]) for k, v in x.items()}
    assert all(maxcs[k] >= pct(a[k]["crop"], x[k]["gt"]) for k in x)
    out["impossible_even_at_max"] = [k for k in x if maxcs[k] < 0.5]
    out["impossible_any_overlap"] = [k for k in x if maxcs[k] == 0]
    out["repair_move"] = sum(t["repair128"][k]["crop"] != a[k]["crop"] for k in x)
    out["repair_unchanged_but_prediction_changed"] = sum(
        t["repair128"][k]["prediction"] != a[k]["prediction"] for k in full
    )
    out["fixed"] = {}
    for i in range(4):
        out["fixed"][i] = {
            "miss": sum(pct(r["actions"][i], r["gt"]) < 0.5 for r in x.values()),
            "hits": sum(r["action_ious"][i] >= 0.5 for r in x.values()),
        }
    out["second_image"] = {}
    for m in ("dual64", "dual128", "gray64"):
        out["second_image"][m] = {
            "hits_if_full_only": sum(
                v["if_full_iou"] >= 0.5 and v["iou"] < 0.5 for v in t[m].values()
            ),
            "avg_chars": round(sum(len(v["raw"]) for v in t[m].values()) / len(x), 1),
        }
    out["anchor_variants"] = {}
    for m in ("coarse128", "full64", "full128"):
        z = t[m]
        out["anchor_variants"][m] = {
            "no_intersection": sum(v["iou"] == 0 for v in z.values()),
            "hit": sum(hit(v) for v in z.values()),
            "n_missing": sum(v["prediction"] is None for v in z.values()),
            "new_nonzero": sum(z[k]["iou"] > 0 for k in off),
            "lost_overlap": sum(z[k]["iou"] == 0 for k in x if k not in off),
        }
    out["orig_coarse"] = {
        "no_intersection": len(off),
        "hit": sum(iou(v["coarse"], v["gt"]) >= 0.5 for v in x.values()),
    }
    out["joint_success"] = {}
    for name in ("local128", "full192", "local192"):
        ids = [k for k in x if hit(a[k]) and hit(b[k])]
        ratios = [
            area(t[name][k]["prediction"]) / area(x[k]["gt"])
            for k in ids
            if t[name][k]["prediction"]
        ]
        out["joint_success"][name] = {
            "n": len(ids),
            "avg_area_ratio": sum(ratios) / len(ratios),
            "undershoot": sum(r < 1 for r in ratios),
            "high": sum(t[name][k]["iou"] >= 0.75 for k in ids),
        }
    (HERE / "mechanism.json").write_text(json.dumps(out, indent=2))
    print("Coverage and pairing checked for", len(x), "expressions")
