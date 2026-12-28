"""Build the six-action training reward table. Never used for final evaluation."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.cropvlm import collect, digest, guard_cache, load_config, manifests
from src.selectors.cropvlm_selector import ACTION_NAMES
from src.vlm.qwen_batch import BatchQwen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/phase1_v2_calibrated.yaml")
    p.add_argument("--cache", type=Path, default=Path("outputs_v2/cropvlm_cache"))
    p.add_argument("--split", choices=["train", "val", "both"], default="both")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    cfg = load_config(args.config)
    total = cfg["budget"]["main_total_budget"]
    data = manifests(cfg)
    guard_cache(
        args.cache,
        {
            "version": 1,
            "patch_projection": "stock" if os.getenv("CROPREC_STOCK_CONV") == "1" else "linear",
            "config": digest(cfg),
            "manifest": digest(data),
            "total": total,
            "actions": list(ACTION_NAMES),
            "batch": args.batch_size,
        },
    )
    model = BatchQwen(cfg)
    for split in ["train", "val"] if args.split == "both" else [args.split]:
        start = time.perf_counter()
        rows = data[split][: args.limit]
        if not rows:
            raise ValueError("Empty manifest")
        results = collect(cfg, model, rows, args.cache, split, total, args.batch_size)
        print(
            json.dumps(
                {
                    "split": split,
                    "n": len(rows),
                    "elapsed_s": time.perf_counter() - start,
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "unique_crops": sum(r["n_unique"] for r in results),
                    "fine_parse_failures": sum(sum(r["parse_failed"]) for r in results),
                    "first_pass_failures": sum(r["coarse_failed"] for r in results),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
