"""Cache frozen encoder features for exactly one training or validation split."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.lightweight_encoder import FrozenEncoder
from src.pipeline.runner import append, records
from src.selectors.cropvlm_selector import ACTION_NAMES


def checked_rewards(rewards, manifest_dir):
    # Every public RoboRefIt row is marked "test"; check actual ID membership.
    allowed = {}
    for split in ("train", "val"):
        path = manifest_dir / f"test_{split}.json"
        for row in json.loads(path.read_text()):
            sid = row["sample_id"]
            if sid in allowed:
                raise ValueError(f"Overlapping or duplicate ID {sid} in manifests")
            allowed[sid] = (split, row["image_path"], row["expression"])

    rows = {}
    splits = set()
    with rewards.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row["sample_id"]
            if sid in rows:
                raise ValueError(f"Duplicate reward ID {sid}")
            if sid not in allowed:
                raise ValueError(f"ID {sid} is not in train or val")
            split, image_path, expression = allowed[sid]
            if (
                row["expression"] != expression
                or Path(row["image_path"]).resolve() != Path(image_path).resolve()
            ):
                raise ValueError(f"Input disagrees with manifest for ID {sid}")
            if len(row["boxes"]) != len(ACTION_NAMES):
                raise ValueError(f"Wrong action count for ID {sid}")
            splits.add(split)
            # Drop labels and reward fields before building any features.
            rows[sid] = {k: row[k] for k in ("image_path", "expression", "boxes")}
    if len(splits) != 1:
        raise ValueError("Expected exactly one nonempty train or val split per file")
    return rows, splits.pop()


def save_meta(path, meta):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    tmp.replace(path)


def load_image(row):
    with Image.open(row["image_path"]) as im:
        return im.convert("RGB"), row["expression"], row["boxes"]


def cache(args):
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.out.resolve() == args.rewards.resolve():
        raise ValueError("Features must be written separately from rewards")
    rows, split = checked_rewards(args.rewards, args.manifest_dir)
    meta_path = Path(str(args.out) + ".meta.json")
    spec = {"version": 1, "model": args.model, "split": split, "actions": list(ACTION_NAMES)}
    hashes = {
        sid: hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        for sid, row in rows.items()
    }
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.out.exists() and args.out.stat().st_size and meta.get("spec") != spec:
        raise ValueError("Missing or incompatible cache metadata. Use a new --out path.")
    saved = records(args.out)
    for sid in saved:
        if sid not in hashes or hashes[sid] != meta["inputs"].get(sid):
            raise ValueError(f"Stale cached features for {sid}. Use a new --out path.")
    pending = [sid for sid in rows if sid not in saved]
    if not pending:
        print(f"All {len(rows)} {split} samples already cached")
        return

    encoder = FrozenEncoder(args.model, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "spec": spec,
        "inputs": hashes,
        "parameters": sum(p.numel() for p in encoder.model.parameters()),
        "device": str(encoder.device),
        "revision": getattr(encoder.model.config, "_commit_hash", None),
    }
    save_meta(meta_path, meta)
    if encoder.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(encoder.device)
    elapsed = 0.0
    for start in range(0, len(pending), args.batch_size):
        ids = pending[start : start + args.batch_size]
        batch = [load_image(rows[sid]) for sid in ids]
        before = time.perf_counter()
        outputs = encoder.encode_batch(batch)  # Returns CPU lists, synchronizing CUDA.
        elapsed += time.perf_counter() - before
        for sid, features in zip(ids, outputs, strict=True):
            json.dumps(features, allow_nan=False)
            append(args.out, {"sample_id": sid, **features})
        done = len(saved) + start + len(ids)
        if start % (args.batch_size * 10) == 0 or done == len(rows):
            print(f"{split} {done}/{len(rows)}", flush=True)

    meta.update(
        count=len(rows),
        last_run_count=len(pending),
        batch_size=args.batch_size,
        mean_encoder_ms_per_sample=1000 * elapsed / len(pending),
        text_dim=len(outputs[0]["text"]),
        vision_dim=len(outputs[0]["vision"]),
    )
    if encoder.device.type == "cuda":
        meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(encoder.device)
    save_meta(meta_path, meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "inputs"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rewards", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="google/siglip-base-patch16-224")
    parser.add_argument("--manifest-dir", type=Path, default=Path("outputs_v2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    cache(parser.parse_args())
