"""Frozen B benchmark. Policy decisions precede fine localization and scoring.

All six discrete actions are measured for matched controls and an oracle ceiling.
Cost per method counts only its selected view, plus the full Stage 1 cost.
Never use these held-out records in training or model selection.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.lightweight_encoder import FrozenEncoder
from src.pipeline.cropvlm import (
    chunks,
    coarse_batch,
    coarse_input,
    digest,
    fine_outputs,
    guard_cache,
    image,
    load_config,
    manifests,
    score,
)
from src.pipeline.runner import Runner, append, records
from src.selectors.cropvlm_continuous import load_continuous_selector
from src.selectors.cropvlm_learning import (
    MODES,
    PHASES,
    inputs,
    load_selector,
    normalize,
    restore,
)
from src.selectors.cropvlm_selector import (
    action_proposal,
    geometry_features,
    text_flags,
)
from src.vlm.prompts import parse, prompt
from src.vlm.qwen_batch import BatchQwen


def identity(row):
    return hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest()


def freeze(args, cfg):
    models = {}
    data = manifests(cfg)
    manifest_hash = digest(data)
    names = [f"{mode}_{phase}" for mode in MODES for phase in PHASES]
    best = (args.models / "best.txt").read_text().strip()
    if best not in names:
        raise ValueError("Missing validation selection")
    frozen = {
        "config": digest(cfg),
        "budget": args.budget,
        "split": args.split,
        "validated": best,
        "batch_size": args.batch_size,
        "encoder": args.encoder,
        "format": 1,
        "patch_projection": "stock" if os.getenv("CROPREC_STOCK_CONV") == "1" else "linear",
        "checkpoints": {},
    }
    for name in names:
        path = args.models / (name + ".pt")
        obj, pol = restore(path)
        if obj["spec"]["config"] != digest(cfg) or obj["spec"]["manifest"] != manifest_hash:
            raise ValueError("Dataset or model configuration changed")
        models[name] = obj, pol
        frozen["checkpoints"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    continuous = {}
    if args.continuous_dir:
        for phase in ("sft", "grpo"):
            path = args.continuous_dir / (phase + ".pt")
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if ckpt["spec"]["config"] != digest(cfg) or ckpt["spec"]["manifest"] != manifest_hash:
                raise ValueError("Continuous policy provenance mismatch")
            key = "continuous_" + phase
            frozen["checkpoints"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
            continuous[key] = load_continuous_selector(cfg, path)
    return data, models, continuous, frozen


def choose(inps, boxes, cfg, policies, encoder, bg):
    """Inputs have no GT or fine predictions. Reuse one frozen SigLIP pass across heads."""
    contexts = []
    ts = time.perf_counter()
    for ids in chunks(list(range(len(inps))), 8):
        items = [(image(inps[i].extra), inps[i].expression, boxes[i]) for i in ids]
        contexts.extend(encoder.encode_batch(items))
    elapsed = 1000 * (time.perf_counter() - ts) / len(inps)
    geom = [geometry_features(inp, bg) for inp in inps]
    flags = [text_flags(inp.expression, inp.extra["has_relation"]) for inp in inps]
    selected, head_ms = {}, {}
    with torch.inference_mode():
        for name, (obj, head) in policies.items():
            t = time.perf_counter()
            x = torch.tensor(
                [
                    inputs(g, f, c, obj["mode"])
                    for g, f, c in zip(geom, flags, contexts, strict=True)
                ]
            )
            selected[name] = head(normalize(x, obj["transform"])).argmax(1).tolist()
            head_ms[name] = 1000 * (time.perf_counter() - t) / len(inps)
    return selected, elapsed, head_ms


def benchmark(args):
    cfg = load_config(args.config)
    out = Path(cfg["project"]["output_dir"])
    bg, total = cfg["budget"]["stage1_global_budget"], args.budget
    data, models, continuous, spec = freeze(args, cfg)
    dest = args.out / f"{args.split}_b{total}"
    guard_cache(dest, spec)
    path = dest / "predictions.jsonl"
    saved = records(path)
    rows = json.loads((out / f"test_{args.split}.json").read_text())
    known = {s: {identity(r) for r in v} for s, v in data.items()}
    if {r["sample_id"] for r in rows} & {r["sample_id"] for part in data.values() for r in part}:
        raise ValueError("Held-out IDs overlap with train or validation")
    pending = [r for r in rows if r["sample_id"] not in saved]
    if not pending:
        print("Already completed", len(saved))
        return
    model, encoder = BatchQwen(cfg), FrozenEncoder(args.encoder)
    if args.live_check:
        # Exercise the public single-example Runner, record actual selector timing after warm-up.
        sanity = json.loads((out / "test_sanity.json").read_text())[: args.live_check]
        live_cfg = dict(cfg, project=dict(cfg["project"], output_dir=str(dest / "live_check")))
        runner = Runner(live_cfg, model)
        timing = {}
        for mode in MODES:
            selector = load_selector(cfg, args.models / f"{mode}_sft.pt", encoder)
            costs = []
            select = selector.select

            def timed(inp, select=select, costs=costs):
                start = time.perf_counter()
                result = select(inp)
                costs.append(1000 * (time.perf_counter() - start))
                return result

            selector.select = timed
            summary = runner.run(sanity, "sanity", selector.name, total, selector=selector)
            if costs:
                active = costs[1:] or costs
                timing[mode] = {
                    "selector_ms": sum(active) / len(active),
                    "n": len(active),
                    "vlm_ms": summary["avg_latency_ms"],
                }
        if timing:
            (dest / "live_check.json").write_text(json.dumps(timing, indent=2))
    for batch in chunks(pending, args.batch_size):
        start = time.perf_counter()
        stages = coarse_batch(batch, cfg, model)
        inps = [coarse_input(r, s, total - bg) for r, s in zip(batch, stages, strict=True)]
        boxes = [[action_proposal(inp, a, cfg).bbox for a in range(6)] for inp in inps]
        selected, enc_ms, head_ms = choose(inps, boxes, cfg, models, encoder, bg)
        extra_boxes = [
            [policy.select(inp)[0].bbox for policy in continuous.values()] for inp in inps
        ]
        jobs = [(image(r), total, prompt(r["expression"], "single"), False) for r in batch]
        singles = model.call_batch(jobs)
        outputs = fine_outputs(batch, boxes, cfg, model, total, args.batch_size)
        extra = (
            fine_outputs(batch, extra_boxes, cfg, model, total, args.batch_size)
            if continuous
            else None
        )
        for j, (r, s, single, fines) in enumerate(
            zip(batch, stages, singles, outputs, strict=True)
        ):
            key = identity(r)
            pred, _ = parse(single["raw_text"], [0, 0, r["width"], r["height"]])
            single_box = pred[0]["bbox"] if pred else None
            costs = [s["total_visual_tokens"] + z["total_visual_tokens"] for z in fines]
            if max(costs + [single["total_visual_tokens"]]) > total:
                raise ValueError("Visual budget exceeded")
            record = {
                "sample_id": r["sample_id"],
                "group": r["meta"]["slice"],
                "image_hash": key,
                "seen_train": key in known["train"],
                "seen_val": key in known["val"],
                "single_iou": score(single_box, r["gt_bbox"]),
                "single_prediction": single_box,
                "single_tokens": single["total_visual_tokens"],
                "single_ms": single["latency_ms"],
                "actions": {name: v[j] for name, v in selected.items()},
                "boxes": boxes[j],
                "stage1": s,
                "predictions": [z["prediction"] for z in fines],
                "ious": [score(z["prediction"], r["gt_bbox"]) for z in fines],
                "tokens": costs,
                "fine_ms": [z["latency_ms"] for z in fines],
                "heads_ms": head_ms,
                "encoder_ms": enc_ms,
            }
            if continuous:
                record["continuous"] = {}
                for key_, b, output in zip(continuous, extra_boxes[j], extra[j], strict=True):
                    tokens = s["total_visual_tokens"] + output["total_visual_tokens"]
                    if tokens > total:
                        raise ValueError("Continuous budget exceeded")
                    record["continuous"][key_] = {
                        "box": b,
                        "prediction": output["prediction"],
                        "iou": score(output["prediction"], r["gt_bbox"]),
                        "tokens": tokens,
                        "fine_ms": output["latency_ms"],
                    }
            append(path, record)
            saved[record["sample_id"]] = record
        print(
            f"{len(saved)}/{len(rows)} in {time.perf_counter() - start:.1f}s per batch", flush=True
        )
    print("DONE", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/phase1_v2_calibrated.yaml")
    p.add_argument("--models", type=Path, default=Path("outputs_v2/cropvlm_models"))
    p.add_argument("--out", type=Path, default=Path("outputs_v2/cropvlm_evaluation"))
    p.add_argument("--continuous-dir", type=Path)
    p.add_argument("--encoder", default="data/siglip")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--budget", type=int, default=192, choices=[128, 192, 256])
    p.add_argument("--split", choices=["sanity", "eval"], default="sanity")
    p.add_argument("--live-check", type=int, default=0)
    benchmark(p.parse_args())
