"""Synthetic end-to-end CPU contract: generation, fitting, checkpoint, live vs batch."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from PIL import Image

from src.pipeline.cropvlm import coarse_input, collect, digest, guard_cache, load_config
from src.pipeline.runner import append, records
from src.selectors.cropvlm_learning import MODES, load_selector
from src.selectors.cropvlm_selector import ACTION_NAMES


class OracleFreeFake:
    def call_batch(self, jobs):
        return [
            {
                "raw_text": (
                    '{"bbox_2d":[200,150,780,850]}'
                    if local
                    else '{"candidates":[{"bbox_2d":[400,300,600,700],"score":0.7}]}'
                ),
                "total_visual_tokens": budget,
                "latency_ms": 1.0,
            }
            for _, budget, _, local in jobs
        ]


class ConstantEncoder:
    def encode_one(self, inp, cfg):
        return {"text": [0.1] * 8, "vision": [0.3] * 13}

    def encode_text(self, texts):
        return torch.full((len(texts), 8), 0.1)

    def encode_batch(self, items):
        return [self.encode_one(None, None) for _ in items]


def test_cache_to_deployment(tmp_path):
    cfg = load_config()
    cfg["project"]["output_dir"] = str(tmp_path)
    img = tmp_path / "im.png"
    Image.new("RGB", (640, 480)).save(img)
    row = {
        "width": 640,
        "height": 480,
        "image_path": str(img),
        "expression": "red cup",
        "split": "test",
        "gt_bbox": [250, 150, 390, 320],
        "meta": {"has_relation": False},
    }
    data = {s: [dict(row, sample_id=s + str(j)) for j in range(5)] for s in ("train", "val")}
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg))
    cache, folder = tmp_path / "cache", tmp_path / "models"
    guard_cache(cache, {"manifest": digest(data), "config": digest(cfg)})
    encoder = ConstantEncoder()
    for s, rows in data.items():
        (tmp_path / f"test_{s}.json").write_text(json.dumps(rows))
        res = collect(cfg, OracleFreeFake(), rows, cache, s, 192, 4)
        hashes = {}
        file = cache / f"features_{s}.jsonl"
        for r in res:
            sid = r["sample_id"]
            hashes[sid] = digest({k: r[k] for k in ("image_path", "expression", "boxes")})
            append(file, dict(sample_id=sid, **encoder.encode_one(None, None)))
        meta = {"inputs": hashes, "spec": {"actions": list(ACTION_NAMES), "split": s}}
        Path(str(file) + ".meta.json").write_text(json.dumps(meta))
    args = SimpleNamespace(
        config=config,
        cache=cache,
        out=folder,
        modes=MODES,
        epochs=2,
        updates=1,
        beta=0.05,
        tau=0.25,
        models=folder,
        budget=192,
        split="sanity",
        batch_size=2,
        encoder="test",
        continuous_dir=None,
    )
    runpy.run_path("scripts/06_train_cropvlm.py")["train_all"](args)
    evaluate = runpy.run_path("scripts/07_eval_cropvlm.py")
    _, policies, continuous, spec = evaluate["freeze"](args, cfg)
    assert len(policies) == 9 and not continuous
    stages = records(cache / "stage1_val_bg64.jsonl")
    inps = [coarse_input(r, stages[r["sample_id"]], 128) for r in data["val"]]
    boxes = [r["boxes"] for r in res]
    predicted, _, _ = evaluate["choose"](inps, boxes, cfg, policies, encoder, 64)
    for key in policies:
        selector = load_selector(cfg, folder / f"{key}.pt", encoder=encoder)
        assert selector.select(inps[0])[0].tag == ACTION_NAMES[predicted[key][0]]
    assert spec["validated"] in policies


def test_oracle_and_controls():
    summary = runpy.run_path("scripts/08_report_cropvlm.py")
    row = {
        "image_hash": "h",
        "actions": {"g": 2},
        "single_iou": 0.49,
        "ious": [0.1, 0.2, 0.8, 0.7, 0.9, 0.95],
        "tokens": [185] * 6,
        "single_tokens": 192,
        "group": "other",
        "seen_train": False,
        "seen_val": False,
        "continuous": {"continuous_sft": {"iou": 0.41, "tokens": 191}},
    }
    result = summary["analyze"]([row], "g", "fixed_1.8")["all"]
    assert result["scores"]["oracle_all"]["miou"] == 0.95
    assert result["scores"]["continuous_sft"]["acc05"] == 0
    assert result["paired"][0]["wins"] == 1 and result["oracle_gap_fraction"] == 1.0
