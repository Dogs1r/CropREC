"""Shared data contracts for CropREC B. Collection never opens final evaluation data."""

import hashlib
import json
from pathlib import Path

import yaml
from PIL import Image

from src.pipeline.geometry import iou
from src.pipeline.runner import append, records
from src.selectors.base import SelectorInput
from src.selectors.cropvlm_selector import (
    ACTION_NAMES,
    action_proposal,
    geometry_features,
    text_flags,
)
from src.vlm.prompts import parse, prompt


def load_config(path="configs/phase1_v2_calibrated.yaml"):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg["budget"]["stage2_mode"] != "local_only":
        raise ValueError("B supports local_only only")
    return cfg


def manifests(cfg):
    result, seen = {}, set()
    for split in ("train", "val"):
        path = Path(cfg["project"]["output_dir"]) / f"test_{split}.json"
        rows = json.loads(path.read_text())
        for row in rows:
            sid = row["sample_id"]
            if sid in seen:
                raise ValueError(f"Duplicate/overlapping sample {sid}")
            seen.add(sid)
        result[split] = rows
    return result


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def guard_cache(folder, spec):
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "spec.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError(f"Refusing stale cache in {folder}. Choose a new directory.")
    if not meta.exists():
        if list(folder.glob("*.jsonl")):
            raise ValueError(f"Missing provenance in {folder}. Choose a new directory.")
        meta.write_text(json.dumps(spec, indent=2, allow_nan=False))


def reward(x):
    return x + 0.5 * (x >= 0.5) + 0.25 * (x >= 0.75)


def chunks(rows, size):
    if size <= 0:
        raise ValueError("Batch size must be positive")
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def image(row):
    with Image.open(row["image_path"]) as im:
        return im.convert("RGB")


def coarse_input(row, stage, budget):
    w, h = row["width"], row["height"]
    return SelectorInput(
        row["sample_id"],
        (w, h),
        row["expression"],
        stage["candidates"] or [{"bbox": [0, 0, w, h]}],
        stage["reference_objects"],
        budget,
        {
            "has_relation": row["meta"]["has_relation"],
            "image_path": row["image_path"],
            "stage1": stage,
        },
    )


def coarse_batch(rows, cfg, model):
    bg = cfg["budget"]["stage1_global_budget"]
    jobs = [(image(r), bg, prompt(r["expression"], "coarse"), False) for r in rows]
    out = []
    for row, result in zip(rows, model.call_batch(jobs), strict=True):
        boxes, refs = parse(result["raw_text"], [0, 0, row["width"], row["height"]], True)
        result.update(
            sample_id=row["sample_id"],
            candidates=boxes,
            reference_objects=refs,
            parse_failed=not boxes,
            split=row["split"],
        )
        out.append(result)
    return out


def fine_outputs(rows, boxes, cfg, model, total, batch_size):
    """Evaluate distinct pixel crops once per example. Reuse identical actions."""
    local = total - cfg["budget"]["stage1_global_budget"]
    jobs, keys, refs = [], [], []
    for row, proposals in zip(rows, boxes, strict=True):
        im, seen, indices = image(row), {}, []
        for box in proposals:
            box = tuple(box)
            if box not in seen:
                seen[box] = len(jobs)
                keys.append(box)
                jobs.append((im.crop(box), local, prompt(row["expression"], "fine"), True))
            indices.append(seen[box])
        refs.append(indices)
    outputs = []
    for batch in chunks(jobs, batch_size):
        results = model.call_batch(batch)
        if len(results) != len(batch):
            raise ValueError("Lost fine predictions")
        outputs.extend(results)
    for box, result in zip(keys, outputs, strict=True):
        pred, _ = parse(result["raw_text"], box)
        result["prediction"] = pred[0]["bbox"] if pred else None
    return [[outputs[i] for i in ids] for ids in refs]


def score(prediction, gt):
    return iou(prediction, gt) if prediction else 0.0


def reward_row(row, stage, boxes, outputs, cfg, total):
    bg = cfg["budget"]["stage1_global_budget"]
    inp = coarse_input(row, stage, total - bg)
    ious = [score(x["prediction"], row["gt_bbox"]) for x in outputs]
    tokens = [stage["total_visual_tokens"] + x["total_visual_tokens"] for x in outputs]
    if max(tokens) > total or len(tokens) != len(ACTION_NAMES):
        raise ValueError("Invalid visual budget or action count")
    return {
        "sample_id": inp.sample_id,
        "image_path": row["image_path"],
        "expression": inp.expression,
        "geometry": geometry_features(inp, bg),
        "flags": text_flags(inp.expression, inp.extra["has_relation"]),
        "boxes": boxes,
        "action_names": list(ACTION_NAMES),
        "ious": ious,
        "rewards": [reward(v) for v in ious],
        "predictions": [x["prediction"] for x in outputs],
        "tokens": tokens,
        "parse_failed": [x["prediction"] is None for x in outputs],
        "fine_ms": [x["latency_ms"] for x in outputs],
        "coarse_ms": stage["latency_ms"],
        "coarse_failed": bool(stage["parse_failed"]),
        "n_unique": len(set(map(tuple, boxes))),
    }


def collect(cfg, model, rows, folder, split, total, batch_size):
    if split not in ("train", "val"):
        raise ValueError("Rewards are for train and val only")
    bg = cfg["budget"]["stage1_global_budget"]
    if total <= bg:
        raise ValueError("No local budget")
    coarse_path = folder / f"stage1_{split}_bg{bg}.jsonl"
    dest = folder / f"offline_rewards_{split}.jsonl"
    stages, saved = records(coarse_path), records(dest)
    pending = [r for r in rows if r["sample_id"] not in saved]
    print(f"{split}: {len(pending)} remaining of {len(rows)}", flush=True)
    for batch in chunks(pending, batch_size):
        missing = [r for r in batch if r["sample_id"] not in stages]
        if missing:
            for s in coarse_batch(missing, cfg, model):
                append(coarse_path, s)
                stages[s["sample_id"]] = s
        cached = [stages[r["sample_id"]] for r in batch]
        inps = [coarse_input(r, s, total - bg) for r, s in zip(batch, cached, strict=True)]
        boxes = [
            [action_proposal(inp, a, cfg).bbox for a in range(len(ACTION_NAMES))] for inp in inps
        ]
        outputs = fine_outputs(batch, boxes, cfg, model, total, batch_size)
        for r, s, b, results in zip(batch, cached, boxes, outputs, strict=True):
            item = reward_row(r, s, b, results, cfg, total)
            append(dest, item)
            saved[item["sample_id"]] = item
        print(
            f"{split}: {len(saved)} saved; stage1 failures {sum(s['parse_failed'] for s in cached)}/{len(batch)}",
            flush=True,
        )
    return [saved[r["sample_id"]] for r in rows]
