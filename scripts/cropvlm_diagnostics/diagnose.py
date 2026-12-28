"""Validation-only interventions on CropREC B, from repo root with PYTHONPATH=."""

import copy
import hashlib
import json
import os
import time
from pathlib import Path

from src.pipeline.cropvlm import chunks, coarse_input, digest, image, load_config, score
from src.pipeline.runner import append, records
from src.selectors.cropvlm_continuous import load_continuous_selector
from src.vlm.prompts import parse, prompt
from src.vlm.qwen_batch import BatchQwen

ROOT = Path("outputs_v2")
DST = ROOT / "b_diagnosis"
D = DST / "runs"
C = ROOT / "cropvlm_continuous"
CACHE = ROOT / "cropvlm_cache"
CFG = load_config()
ROWS = json.loads((ROOT / "test_val.json").read_text())


def read_only(path):
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r["sample_id"]: r for r in lines}
    assert len(lines) == len(result) == 250
    assert set(result) == {r["sample_id"] for r in ROWS}
    return result


ST = read_only(CACHE / "stage1_val_bg64.jsonl")
OLD = read_only(C / "grpo_val.jsonl")
POL = load_continuous_selector(CFG, C / "grpo.pt")
BATCH = 64


def frame(r):
    return [0, 0, r["width"], r["height"]]


def box_for(r, s):
    # Hold budget feature at its trained value. Actual image budgets set downstream.
    return POL.select(coarse_input(r, s, 128))[0].bbox


def center(r, b):
    x, y, X, Y = r["gt_bbox"]
    w, h = b[2] - b[0], b[3] - b[1]
    a = max(0, min(r["width"] - w, round((x + X - w) / 2)))
    c = max(0, min(r["height"] - h, round((y + Y - h) / 2)))
    return [a, c, a + w, c + h]


def targets(r):
    sid = r["sample_id"]
    s = ST[sid]
    b = box_for(r, s)
    assert b == OLD[sid]["boxes"][0] and s["total_visual_tokens"] <= 64
    assert s["candidates"] and not s["parse_failed"]
    o = copy.deepcopy(s)
    o["candidates"][0]["bbox"] = list(r["gt_bbox"])
    return {"local": b, "center": center(r, b), "gt": box_for(r, o), "full": frame(r)}


def valid(r, b):
    return 0 <= b[0] < b[2] <= r["width"] and 0 <= b[1] < b[3] <= r["height"]


def make_row(r, b, out, bg, total):
    pred, _ = parse(out["raw_text"], b)
    pred = pred[0]["bbox"] if pred else None
    tokens = bg + out["total_visual_tokens"]
    assert tokens <= total and valid(r, b)
    return {
        "sample_id": r["sample_id"],
        "crop": b,
        "raw": out["raw_text"],
        "prediction": pred,
        "iou": score(pred, r["gt_bbox"]),
        "cap": total,
        "stage1_tokens": bg,
        "stage2_tokens": out["visual_tokens_per_image"],
        "tokens": tokens,
        "sizes": out["resized_sizes"],
        "batch_ms_per_item": out["latency_ms"],
    }


def prepare():
    D.mkdir(parents=True, exist_ok=True)
    assert os.getenv("CROPREC_STOCK_CONV") != "1"
    assert digest(CFG) == json.loads((C / "spec.json").read_text())["spec"]["config"]
    spec = {
        "split": "val",
        "batch": BATCH,
        "n": len(ROWS),
        "config_hash": digest(CFG),
        "model": CFG["model"]["revision"],
        "sources": {
            str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                C / "grpo.pt",
                C / "grpo_val.jsonl",
                CACHE / "stage1_val_bg64.jsonl",
                ROOT / "test_val.json",
            ]
        },
    }
    path = D / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec
    else:
        path.write_text(json.dumps(spec, indent=2))


def run_batches(name, func):
    path = D / (name + ".jsonl")
    existing = records(path)
    assert set(existing) <= {r["sample_id"] for r in ROWS}
    start = time.time()
    for batch in chunks(ROWS, BATCH):
        match = [r["sample_id"] in existing for r in batch]
        if all(match):
            continue
        results = func(batch)
        for r, v in zip(batch, results, strict=True):
            sid = r["sample_id"]
            assert sid == v["sample_id"]
            if sid not in existing:
                append(path, v)
                existing[sid] = v
            else:
                assert existing[sid]["prediction"] == v["prediction"]
        print(name, len(existing), round(time.time() - start, 1), flush=True)
    assert len(existing) == 250
    print(
        "DONE",
        name,
        "hits",
        sum(v["iou"] >= 0.5 for v in existing.values()),
        "high",
        sum(v["iou"] >= 0.75 for v in existing.values()),
        "bad",
        sum(v["prediction"] is None for v in existing.values()),
        flush=True,
    )
    return existing


if __name__ == "__main__":
    prepare()
    boxes = {r["sample_id"]: targets(r) for r in ROWS}
    model = BatchQwen(CFG)
    for kind, cap in [
        ("full", 192),
        ("local", 128),
        ("center", 128),
        ("gt", 128),
        ("full", 128),
        ("local", 64),
        ("full", 256),
        ("local", 192),
        ("full", 64),
    ]:
        local = kind != "full"

        def predict(batch, kind=kind, local=local, cap=cap):
            jobs = []
            for r in batch:
                im = image(r)
                if local:
                    im = im.crop(boxes[r["sample_id"]][kind])
                jobs.append((im, cap, prompt(r["expression"], "fine"), local))
            outputs = model.call_batch(jobs)
            return [
                make_row(
                    r,
                    boxes[r["sample_id"]][kind],
                    o,
                    ST[r["sample_id"]]["total_visual_tokens"] if local else 0,
                    cap + (64 if local else 0),
                )
                for r, o in zip(batch, outputs, strict=True)
            ]

        got = run_batches(kind + str(cap), predict)
        if kind == "local" and cap == 128:
            print(
                "Replay exact",
                sum(v["prediction"] == OLD[k]["predictions"][0] for k, v in got.items()),
            )
            assert all(
                v["tokens"] == OLD[k]["tokens"][0] and v["iou"] == OLD[k]["ious"][0]
                for k, v in got.items()
            )
        if kind == "center":
            assert all(v["tokens"] == OLD[k]["tokens"][0] for k, v in got.items())
    print("SINGLE_DONE")
