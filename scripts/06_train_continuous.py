"""Optional continuous selector: offline SFT, real validation, optional train-only GRPO."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.cropvlm import (
    chunks,
    coarse_input,
    digest,
    fine_outputs,
    guard_cache,
    load_config,
    manifests,
    reward,
    score,
)
from src.pipeline.runner import append, records
from src.selectors.cropvlm_continuous import (
    ExpansionPolicy,
    continuous_loss,
    equivalent_expansion,
    expansion,
    expansion_proposal,
    load_continuous_selector,
)
from src.selectors.cropvlm_learning import fit_transform, load_data, normalize
from src.selectors.cropvlm_selector import (
    ACTION_NAMES,
    action_proposal,
    geometry_features,
)
from src.vlm.qwen_batch import BatchQwen


def cached_inputs(cfg, cache, rows, split):
    if split not in ("train", "val"):
        raise ValueError("Only train/val allowed")
    bg = cfg["budget"]["stage1_global_budget"]
    stages = records(cache / f"stage1_{split}_bg{bg}.jsonl")
    if not rows or set(stages) != {r["sample_id"] for r in rows}:
        raise ValueError(f"Incomplete or foreign Stage 1 IDs for {split}")
    local = cfg["budget"]["main_total_budget"] - bg
    return [coarse_input(r, stages[r["sample_id"]], local) for r in rows]


def run_views(cfg, model, rows, inps, boxes, path, batch_size):
    """Run real local predictions. Cached groups are reused only for identical crops."""
    total = cfg["budget"]["main_total_budget"]
    saved = records(path)
    jobs = list(zip(rows, inps, boxes, strict=True))
    for r, inp, views in jobs:
        sid = r["sample_id"]
        if inp.sample_id != sid or (sid in saved and saved[sid]["boxes"] != views):
            raise ValueError("Stale or misaligned continuous predictions")
    pending = [j for j in jobs if j[0]["sample_id"] not in saved]
    for batch in chunks(pending, batch_size):
        rs, inputs, crops = zip(*batch)
        results = fine_outputs(rs, crops, cfg, model, total, batch_size)
        for r, inp, views, outputs in zip(rs, inputs, crops, results, strict=True):
            stage = inp.extra["stage1"]
            tokens = [stage["total_visual_tokens"] + o["total_visual_tokens"] for o in outputs]
            if max(tokens) > total or len(outputs) != len(views):
                raise ValueError("Budget exceeded or missing continuous prediction")
            preds = [o["prediction"] for o in outputs]
            record = {
                "sample_id": inp.sample_id,
                "boxes": views,
                "predictions": preds,
                "ious": [score(p, r["gt_bbox"]) for p in preds],
                "tokens": tokens,
                "coarse_ms": stage["latency_ms"],
                "fine_ms": [o["latency_ms"] for o in outputs],
            }
            append(path, record)
            saved[inp.sample_id] = record
        print(path.name, len(saved), "/", len(rows), flush=True)
    return [saved[r["sample_id"]] for r in rows]


def train(args, model_factory=BatchQwen):
    cfg = load_config(args.config)
    data = manifests(cfg)
    spec = json.loads((args.cache / "spec.json").read_text())
    bg = cfg["budget"]["stage1_global_budget"]
    if (
        spec["config"] != digest(cfg)
        or spec["manifest"] != digest(data)
        or spec["actions"] != list(ACTION_NAMES)
        or spec["total"] != cfg["budget"]["main_total_budget"]
    ):
        raise ValueError("Training cache provenance mismatch")
    if (
        min(args.epochs, args.steps, args.batch_size) <= 0
        or args.hard_count < 0
        or args.sigma <= 0
        or args.beta < 0
    ):
        raise ValueError("Invalid training parameters")
    seed = cfg["project"]["seed"]
    settings = {
        "epochs": args.epochs,
        "steps": args.steps,
        "sigma": args.sigma,
        "beta": args.beta,
        "hard_count": args.hard_count,
        "seed": seed,
        "batch_size": args.batch_size,
    }
    guard_cache(args.out, {"format": "expansion_v1", "spec": spec, "settings": settings})
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train_rows, val_rows = data["train"], data["val"]
    train_in = cached_inputs(cfg, args.cache, train_rows, "train")
    val_in = cached_inputs(cfg, args.cache, val_rows, "val")
    raw, rewards, _ = load_data(args.cache, "train", train_rows, "geom")
    if not torch.equal(raw, torch.tensor([geometry_features(i, bg) for i in train_in])):
        raise ValueError("Stage 1 geometry differs from offline training cache")
    tr = fit_transform(raw, "geom")
    x = normalize(raw, tr)
    # Ties use the first maximum in the fixed discrete action order.
    targets = torch.tensor(
        [
            equivalent_expansion(i, action_proposal(i, a, cfg).bbox)
            for i, a in zip(train_in, rewards.argmax(1).tolist(), strict=True)
        ]
    )
    policy = ExpansionPolicy()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(args.epochs):
        for idx in torch.randperm(len(x)).split(64):
            loss = F.smooth_l1_loss(expansion(policy(x[idx])), targets[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    policy.eval()
    model = model_factory(cfg)
    reports = {}

    def validate(phase):
        path = args.out / f"{phase}.pt"
        torch.save(
            {
                "format": "expansion_v1",
                "phase": phase,
                "state": policy.state_dict(),
                "transform": tr,
                "bg": bg,
                "minimum": cfg["budget"]["min_crop_side_px"],
                "spec": spec,
                "settings": settings,
            },
            path,
        )
        selector = load_continuous_selector(cfg, path)
        boxes = [[selector.select(i)[0].bbox] for i in val_in]
        rows = run_views(
            cfg, model, val_rows, val_in, boxes, args.out / f"{phase}_val.jsonl", args.batch_size
        )
        values = torch.tensor([r["ious"][0] for r in rows], dtype=torch.float64)
        reports[phase] = {
            "n": len(rows),
            "acc05": (values >= 0.5).double().mean().item(),
            "acc075": (values >= 0.75).double().mean().item(),
            "miou": values.mean().item(),
            "avg_tokens": sum(r["tokens"][0] for r in rows) / len(rows),
            "failures": sum(r["predictions"][0] is None for r in rows),
            "parameters": sum(p.numel() for p in policy.parameters()),
        }
        (args.out / "validation.json").write_text(json.dumps(reports, indent=2))
        print(phase, reports[phase], flush=True)

    validate("sft")
    if args.hard_count:
        # GT is used only to sample difficult train cases and score rollouts.
        hard = [
            j
            for j, (r, inp) in enumerate(zip(train_rows, train_in, strict=True))
            if not inp.extra["stage1"]["parse_failed"]
            and (inp.extra["has_relation"] or score(inp.candidates[0]["bbox"], r["gt_bbox"]) < 0.5)
        ]
        if not hard:
            raise ValueError("No eligible train cases")
        gen = torch.Generator().manual_seed(seed + 1)
        ids = [
            hard[k] for k in torch.randperm(len(hard), generator=gen)[: args.hard_count].tolist()
        ]
        rows, inps = [train_rows[j] for j in ids], [train_in[j] for j in ids]
        hx = x[ids]
        # One fixed rollout batch, several optimization passes on its sampled actions.
        # At rollout time the behavior policy is exactly the frozen SFT reference.
        with torch.no_grad():
            old = policy(hx)
            z = old[:, None] + args.sigma * torch.randn(len(ids), 4, 4, generator=gen)
        boxes = [
            [expansion_proposal(i, sides, cfg).bbox for sides in group]
            for i, group in zip(inps, expansion(z).tolist(), strict=True)
        ]
        rollouts = run_views(
            cfg, model, rows, inps, boxes, args.out / "grpo_train.jsonl", args.batch_size
        )
        y = torch.tensor([[reward(v) for v in row["ious"]] for row in rollouts])
        opt = torch.optim.AdamW(policy.parameters(), lr=2e-4, weight_decay=0.0)
        for _ in range(args.steps):
            for j in torch.randperm(len(ids), generator=gen).split(32):
                loss = continuous_loss(
                    policy(hx[j]), old[j], old[j], z[j], y[j], args.sigma, args.beta
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        validate("grpo")
    best = max(reports, key=lambda k: tuple(reports[k][s] for s in ("acc05", "acc075", "miou")))
    (args.out / "best.txt").write_text(best + "\n")
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/phase1_v2_calibrated.yaml")
    p.add_argument("--cache", type=Path, default=Path("outputs_v2/cropvlm_cache"))
    p.add_argument("--out", type=Path, default=Path("outputs_v2/cropvlm_continuous"))
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--hard-count", type=int, default=0, help="Positive enables GRPO on up to N train cases"
    )
    p.add_argument("--steps", type=int, default=3, help="GRPO passes on the sampled group batch")
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.05)
    train(p.parse_args())
