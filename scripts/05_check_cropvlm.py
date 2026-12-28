"""Run batched sanity baselines and compare a sample with the stock Runner."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.cropvlm import (
    chunks,
    coarse_batch,
    coarse_input,
    fine_outputs,
    image,
    load_config,
    score,
)
from src.pipeline.runner import Runner, records
from src.selectors.cropvlm_selector import action_proposal
from src.vlm.prompts import parse, prompt
from src.vlm.qwen_batch import BatchQwen


def single_batch(rows, model, budget):
    jobs = [(image(row), budget, prompt(row["expression"], "single"), False) for row in rows]
    outputs = model.call_batch(jobs)
    for r, out in zip(rows, outputs, strict=True):
        pred, _ = parse(out["raw_text"], [0, 0, r["width"], r["height"]])
        out["prediction"] = pred[0]["bbox"] if pred else None
    return outputs


def report(items):
    n = len(items)
    return {
        "n": n,
        "acc05": sum(i["iou"] >= 0.5 for i in items) / n,
        "acc075": sum(i["iou"] >= 0.75 for i in items) / n,
        "miou": sum(i["iou"] for i in items) / n,
        "tokens": sum(i["tokens"] for i in items) / n,
        "fail": sum(i["box"] is None for i in items),
    }


def run(args):
    cfg = load_config(args.config)
    out = Path(cfg["project"]["output_dir"])
    dest = out / "b_sanity"
    dest.mkdir(exist_ok=True)
    rows = json.loads((out / "test_sanity.json").read_text())[: args.limit]
    model = BatchQwen(cfg)
    summary, all_runs = {}, {}
    bg = cfg["budget"]["stage1_global_budget"]
    total = cfg["budget"]["main_total_budget"]
    for name, amount in [
        ("single_low", bg),
        ("single_same", total),
        ("single_native", 300),
        ("fixed_1.8", total),
    ]:
        results = []
        start = time.perf_counter()
        for group in chunks(rows, args.batch_size):
            if name == "fixed_1.8":
                stages = coarse_batch(group, cfg, model)
                boxes = [
                    [action_proposal(coarse_input(r, s, total - bg), 1, cfg).bbox]
                    for r, s in zip(group, stages, strict=True)
                ]
                fine = fine_outputs(group, boxes, cfg, model, total, args.batch_size)
                predictions = [v[0] for v in fine]
                extra = [s["total_visual_tokens"] for s in stages]
            else:
                predictions = single_batch(group, model, amount)
                extra = [0] * len(group)
            for r, v, e in zip(group, predictions, extra, strict=True):
                results.append(
                    {
                        "sample_id": r["sample_id"],
                        "box": v["prediction"],
                        "iou": score(v["prediction"], r["gt_bbox"]),
                        "tokens": v["total_visual_tokens"] + e,
                    }
                )
        summary[name] = report(results)
        summary[name]["elapsed_s"] = time.perf_counter() - start
        print(name, summary[name], flush=True)
        all_runs[name] = results
    if args.check:
        # Run a small paired check with the original unmodified single-item path.
        sub = rows[: args.check]
        cfg["project"]["output_dir"] = str(dest / "single_check")
        runner = Runner(cfg, model)
        for name in ("single_same", "fixed_1.8"):
            key = name if name == "fixed_1.8" else "single_stage_same_budget"
            stats = runner.run(sub, "sanity", key, total)
            saved = records(
                runner.out / "sanity" / f"{key}_{total}_local_only" / "predictions.jsonl"
            )
            paired = [(saved[r["sample_id"]], z) for r, z in zip(sub, all_runs[name])]
            summary[name]["check"] = {
                "n": len(paired),
                "reference": stats,
                "exact": sum(a["prediction"] == b["box"] for a, b in paired),
                "same_hit": sum((a["iou"] >= 0.5) == (b["iou"] >= 0.5) for a, b in paired),
                "mean_abs_iou_delta": sum(abs(a["iou"] - b["iou"]) for a, b in paired)
                / len(paired),
            }
            print(name, summary[name]["check"], flush=True)
    summary["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    summary["batch_size"] = args.batch_size
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    (dest / "predictions.json").write_text(json.dumps(all_runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase1_v2_calibrated.yaml")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--check", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    run(parser.parse_args())
