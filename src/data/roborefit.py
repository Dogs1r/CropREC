"""Prepare the pinned public parquet split and deterministic evaluation manifests."""

import io
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw


@dataclass
class Sample:
    sample_id: str
    split: str
    image_path: str
    width: int
    height: int
    expression: str
    gt_bbox: list
    meta: dict


def matches(text, words):
    return any(re.search(r"\b" + re.escape(word) + r"\b", text, re.I) for word in words)


def subset(rows, n, seed):
    if n is None or n == len(rows):
        return rows.copy()
    if not 0 < n <= len(rows):
        raise ValueError(f"Invalid subset size {n} for {len(rows)} samples")
    groups = defaultdict(list)
    for r in rows:
        size = r.meta["area_ratio"]
        groups[(r.meta["slice"], size >= 0.075)].append(r)
    rng = random.Random(seed)
    quota = {k: n * len(g) / len(rows) for k, g in groups.items()}
    counts = {k: int(q) for k, q in quota.items()}
    for k in sorted(groups, key=lambda k: quota[k] - counts[k], reverse=True)[
        : n - sum(counts.values())
    ]:
        counts[k] += 1
    result = [r for k, g in groups.items() for r in rng.sample(g, counts[k])]
    rng.shuffle(result)
    return result


def prepare(cfg):
    ds = cfg["dataset"]
    split = ds["eval_split"]
    root = Path(ds.get("local_dir") or "data/roborefit")
    files = sorted(root.glob(f"{split}-*.parquet"))
    if not files:
        from huggingface_hub import snapshot_download

        base = snapshot_download(
            ds["source"],
            repo_type="dataset",
            revision=ds["revision"],
            allow_patterns=[f"data/{split}-*.parquet"],
        )
        files = sorted((Path(base) / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise ValueError(f"Missing {split} parquet files")
    images = root / "images" / split
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    ids = set()
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=32):
            for r in batch.to_pylist():
                sid = str(r["question_id"])
                if sid in ids:
                    raise ValueError(f"Duplicate ID {sid}")
                ids.add(sid)
                raw = r["image"]["bytes"]
                im = Image.open(io.BytesIO(raw))
                path = images / f"{sid}.{im.format.lower()}"
                path.write_bytes(raw)
                w, h = im.size
                x, y, X, Y = r["bbox"]
                if min(x, y) < -1 or X > w + 1 or Y > h + 1:
                    raise ValueError(
                        f"Unexpected annotation outside one-pixel tolerance: {sid}"
                    )
                x, y, X, Y = max(0, x), max(0, y), min(w, X), min(h, Y)
                if not (0 <= x < X <= w and 0 <= y < Y <= h):
                    raise ValueError(f"Invalid xyxy in {sid}: {r['bbox']}")
                area = (X - x) * (Y - y) / (w * h)
                text = r["question"]
                rel = matches(text, ds["slicing"]["relation_keywords"])
                detail = matches(
                    text,
                    "red yellow green blue black white orange pink metal plastic wooden striped round small large".split(),
                )
                small = area < ds["slicing"]["small_area_ratio_threshold"]
                label = (
                    "both_hard"
                    if small and rel
                    else "context_heavy"
                    if rel
                    else "detail_heavy"
                    if small or detail
                    else "other"
                )
                meta = dict(
                    raw_bbox=r["bbox"],
                    bbox_clipped=[x, y, X, Y] != r["bbox"],
                    area_ratio=area,
                    is_small=small,
                    has_relation=rel,
                    has_detail_attr=detail,
                    slice=label,
                )
                rows.append(
                    Sample(sid, split, str(path), w, h, text, [x, y, X, Y], meta)
                )
    if ds["source"] == "IffYuan/Roborefit" and split == "test" and len(rows) != 2000:
        raise ValueError("Incomplete public test split")
    seed = cfg["project"]["seed"]
    out = Path(cfg["project"]["output_dir"])
    checks = out / "data_check"
    checks.mkdir(parents=True, exist_ok=True)
    for r in random.Random(seed).sample(rows, 10):
        im = Image.open(r.image_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle(r.gt_bbox, outline="lime", width=3)
        draw.rectangle((0, 0, r.width, 22), fill="black")
        draw.text((5, 4), r.expression, fill="white")
        im.save(checks / f"{r.sample_id}.jpg")
    # Keep sanity, val, and train splits strictly disjoint from the standard eval split.
    evaluation = subset(rows, ds["eval_num_samples"], seed)
    taken = {r.sample_id for r in evaluation}
    pool = [r for r in rows if r.sample_id not in taken]
    sanity = subset(
        pool if len(pool) >= ds["sanity_num_samples"] else rows,
        ds["sanity_num_samples"],
        seed,
    )
    manifests = [("eval", evaluation), ("sanity", sanity)]
    taken.update(r.sample_id for r in sanity)
    rem = [r for r in rows if r.sample_id not in taken]
    val_n = ds.get("val_num_samples")
    train_n = ds.get("train_num_samples")
    if val_n:
        val_split = subset(rem, min(val_n, len(rem)), seed)
        manifests.append(("val", val_split))
        val_ids = {r.sample_id for r in val_split}
        rem = [r for r in rem if r.sample_id not in val_ids]
    if train_n is not None:
        target_train = len(rem) if train_n == "rest" else min(int(train_n), len(rem))
        if target_train > 0:
            train_split = subset(rem, target_train, seed)
            manifests.append(("train", train_split))
    for name, selection in manifests:
        (out / f"{split}_{name}.json").write_text(
            json.dumps([asdict(r) for r in selection], indent=2)
        )
    return rows
