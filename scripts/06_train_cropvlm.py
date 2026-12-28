"""Train and compare CropREC B policies without loading a VLM or reading eval."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.cropvlm import digest, load_config, manifests
from src.selectors.cropvlm_learning import (
    MODES,
    PHASES,
    fit,
    fit_transform,
    load_data,
    metrics,
    normalize,
)
from src.selectors.cropvlm_selector import ACTION_NAMES, Policy


def baselines(ious):
    result = {
        name: metrics(ious, torch.full((len(ious),), i)) for i, name in enumerate(ACTION_NAMES)
    }
    result["oracle_fixed"] = metrics(ious, ious[:, :4].argmax(1))
    result["oracle_all"] = metrics(ious, ious.argmax(1))
    return result


def train_all(args):
    cfg = load_config(args.config)
    data = manifests(cfg)
    spec = json.loads((args.cache / "spec.json").read_text())
    if spec["manifest"] != digest(data) or spec["config"] != digest(cfg):
        raise ValueError("Configuration or data split changed since reward generation")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    results = {}
    seed = cfg["project"]["seed"]
    for mode in args.modes:
        train, val = [load_data(args.cache, split, data[split], mode) for split in ("train", "val")]
        if not results:
            results.update(baselines(val[2]))
        tr = fit_transform(train[0], mode)
        for split in (train, val):
            split[0] = normalize(split[0], tr)
        torch.manual_seed(seed)
        sft = Policy(train[0].size(1))
        for phase in PHASES:
            policy = sft if phase == "sft" else deepcopy(sft)
            report, history = fit(
                policy,
                train,
                val,
                phase,
                seed=seed,
                tau=args.tau,
                epochs=args.epochs if phase == "sft" else args.updates,
                beta=args.beta,
            )
            key = f"{mode}_{phase}"
            results[key] = report
            meta = {
                "mode": mode,
                "phase": phase,
                "actions": list(ACTION_NAMES),
                "seed": seed,
                "bg": cfg["budget"]["stage1_global_budget"],
                "spec": spec,
                "epoch": report["epoch"],
                "tau": args.tau,
                "beta": args.beta,
                "parameters": sum(p.numel() for p in policy.parameters()),
            }
            torch.save(
                dict(**meta, transform=tr, state=policy.state_dict()), args.out / f"{key}.pt"
            )
            (args.out / f"{key}.json").write_text(
                json.dumps(dict(**meta, history=history), indent=2)
            )
            print(key, report, flush=True)
    (args.out / "validation.json").write_text(json.dumps(results, indent=2))
    best = max(
        [f"{m}_{p}" for m in args.modes for p in PHASES],
        key=lambda k: tuple(results[k][name] for name in ("acc05", "acc075", "miou")),
    )
    print("Chosen on validation:", best)
    (args.out / "best.txt").write_text(best + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/phase1_v2_calibrated.yaml")
    p.add_argument("--cache", type=Path, default=Path("outputs_v2/cropvlm_cache"))
    p.add_argument("--out", type=Path, default=Path("outputs_v2/cropvlm_models"))
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--updates", type=int, default=15)
    p.add_argument("--tau", type=float, default=0.25)
    p.add_argument("--beta", type=float, default=0.05)
    train_all(p.parse_args())
