"""Fit preprocessing on train only. Enumerate the six known rewards offline."""

import json
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

from src.features.lightweight_encoder import FrozenEncoder
from src.pipeline.cropvlm import digest, reward
from src.pipeline.runner import records
from src.selectors.cropvlm_selector import (
    ACTION_NAMES,
    CropVLMDiscreteSelector,
    Policy,
    geometry_features,
    text_flags,
)

MODES = ("geom", "geom_text", "geom_text_vision")
PHASES = ("sft", "grpo", "expected")


def inputs(geom, flags, encoded, mode):
    """No row IDs, ground truth, outputs or dataset-derived buckets enter a policy."""
    if mode not in MODES:
        raise ValueError(mode)
    result = list(geom)
    if mode != "geom":
        result += list(flags) + list(encoded["text"])
        if mode == "geom_text_vision":
            result += list(encoded["vision"])
    return result


def load_data(folder, split, rows, mode):
    if split not in ("train", "val"):
        raise ValueError("Only train/val may be read for model development")
    rewards = records(folder / f"offline_rewards_{split}.jsonl")
    enc = {}
    if mode != "geom":
        path = folder / f"features_{split}.jsonl"
        enc = records(path)
        meta = json.loads(Path(str(path) + ".meta.json").read_text())
        if meta["spec"]["split"] != split or meta["spec"]["actions"] != list(ACTION_NAMES):
            raise ValueError("Feature split or action mismatch")
    ids = [row["sample_id"] for row in rows]
    if (
        set(ids) != set(rewards)
        or len(ids) != len(rewards)
        or (mode != "geom" and set(enc) != set(ids))
    ):
        raise ValueError(f"Missing, duplicate or foreign IDs in {split} cache")
    x, y, iou = [], [], []
    for row, sid in zip(rows, ids, strict=True):
        r = rewards[sid]
        if r["action_names"] != list(ACTION_NAMES) or row["expression"] != r["expression"]:
            raise ValueError("Reward/manifest mismatch")
        if mode != "geom":
            key = {k: r[k] for k in ("image_path", "expression", "boxes")}
            if meta["inputs"][sid] != digest(key):
                raise ValueError("Stale encoder cache")
        if r["rewards"] != [reward(v) for v in r["ious"]] or len(r["ious"]) != len(ACTION_NAMES):
            raise ValueError("Bad rewards")
        x.append(inputs(r["geometry"], r["flags"], enc.get(sid), mode))
        y.append(r["rewards"])
        iou.append(r["ious"])
    data = [torch.tensor(v, dtype=torch.float32) for v in (x, y, iou)]
    if not all(torch.isfinite(v).all() for v in data):
        raise ValueError("Non-finite train/validation data")
    return data


def fit_transform(x, mode):
    """64-component text PCA fitted on train, leaving geometry and flags intact."""
    out = {"mode": mode}
    if mode != "geom":
        start, end = 27, x.shape[1] - (13 if mode == "geom_text_vision" else 0)
        text = x[:, start:end]
        if text.size(1) < 1:
            raise ValueError("No text embedding")
        mu = text.mean(0)
        _, _, vt = torch.linalg.svd(text - mu, full_matrices=False)
        out.update(start=start, end=end, text_mean=mu, pc=vt[:64].contiguous())
    z = project(x, out)
    out.update(mean=z.mean(0), std=z.std(0, unbiased=False).clamp_min(1e-5))
    return out


def project(x, transform):
    if "pc" not in transform:
        return x
    a, b = transform["start"], transform["end"]
    text = (x[..., a:b] - transform["text_mean"]) @ transform["pc"].T
    return torch.cat((x[..., :a], text, x[..., b:]), dim=-1)


def normalize(x, transform):
    return ((project(x, transform) - transform["mean"]) / transform["std"]).clamp(-8, 8)


def advantages(rewards):
    return (rewards - rewards.mean(1, keepdim=True)) / rewards.std(
        1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)


def group_objective(logits, old_logp, ref_logp, adv, beta=0.05, clip=0.2):
    """Enumerated, clipped GRPO variant. Weight the complete action set by old pi.

    A plain sum of importance ratios over a uniform enumeration would overweight
    rare actions. The old-policy mass restores the expectation over that policy.
    No backpropagation through old or SFT reference probabilities.
    """
    logp = logits.log_softmax(1)
    ratio = (logp - old_logp.detach()).exp()
    objective = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    surrogate = (old_logp.detach().exp() * objective).sum(1)
    kl = (logp.exp() * (logp - ref_logp.detach())).sum(1)
    return (-surrogate + beta * kl).mean()


def metrics(ious, actions):
    x = ious.gather(1, actions[:, None]).flatten()
    return {
        "n": len(x),
        "acc05": (x >= 0.5).double().mean().item(),
        "acc075": (x >= 0.75).double().mean().item(),
        "miou": x.double().mean().item(),
        "action_hist": torch.bincount(actions, minlength=len(ACTION_NAMES)).tolist(),
    }


def fit(policy, train, val, phase, *, seed, epochs, tau=0.25, beta=0.05, batch=64):
    """SFT first. GRPO and direct expected reward start from the same SFT weights."""
    if phase not in PHASES or tau <= 0 or epochs < 1:
        raise ValueError("Invalid training options")
    torch.manual_seed(seed)
    x, y, _ = train
    vx, _, viou = val
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=1e-3 if phase == "sft" else 2e-4, weight_decay=1e-3
    )
    with torch.no_grad():
        ref = policy.eval()(x).log_softmax(1).detach()
        targets = (y / tau).softmax(1)
        adv = advantages(y)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        # Freeze dropout for ratios to avoid treating independent dropout draws
        # as policy updates. Roll the old policy forward once per epoch.
        with torch.no_grad():
            old = policy.eval()(x).log_softmax(1)
        policy.train(phase == "sft")
        loss_sum = 0.0
        for idx in torch.randperm(len(x)).split(batch):
            logits = policy(x[idx])
            if phase == "sft":
                loss = F.cross_entropy(logits, targets[idx])
            elif phase == "grpo":
                loss = group_objective(logits, old[idx], ref[idx], adv[idx], beta=beta)
            else:
                loss = -(logits.softmax(1) * y[idx]).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        with torch.no_grad():
            preds = policy.eval()(vx).argmax(1)
            report = metrics(viou, preds)
        key = tuple(report[k] for k in ("acc05", "acc075", "miou"))
        report.update(epoch=epoch, loss=loss_sum / len(x))
        history.append(report)
        if best is None or key > best[0]:
            best = key, deepcopy(policy.state_dict()), report
    policy.load_state_dict(best[1])
    return best[2], history


def restore(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["actions"] != list(ACTION_NAMES):
        raise ValueError("Incompatible action order")
    head = Policy(len(obj["transform"]["mean"]))
    head.load_state_dict(obj["state"])
    return obj, head.eval()


def load_selector(cfg, checkpoint, encoder=None, encoder_path="data/siglip", device="cuda"):
    obj, policy = restore(checkpoint)
    mode = obj["mode"]
    if obj["bg"] != cfg["budget"]["stage1_global_budget"]:
        raise ValueError("Mismatched global budget")
    if mode != "geom" and encoder is None:
        encoder = FrozenEncoder(encoder_path, device=device)

    def feature_fn(inp):
        encoded = None
        if mode == "geom_text":
            encoded = {"text": encoder.encode_text([inp.expression])[0].cpu().tolist()}
        elif mode == "geom_text_vision":
            encoded = encoder.encode_one(inp, cfg)
        raw = inputs(
            geometry_features(inp, obj["bg"]),
            text_flags(inp.expression, inp.extra["has_relation"]),
            encoded,
            mode,
        )
        return normalize(torch.tensor(raw, dtype=torch.float32), obj["transform"])

    return CropVLMDiscreteSelector(
        cfg, policy, feature_fn, f"cropvlm_discrete_{obj['phase']}_{mode}"
    )
