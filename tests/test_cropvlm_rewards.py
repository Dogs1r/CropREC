import json
from dataclasses import asdict

import pytest
from PIL import Image

from src.pipeline.cropvlm import (
    coarse_input,
    collect,
    guard_cache,
    load_config,
    manifests,
    reward,
)
from src.pipeline.runner import records


class Fake:
    def __init__(self):
        self.coarse = self.fine = 0

    def call_batch(self, jobs):
        results = []
        for im, b, text, is_local in jobs:
            if is_local:
                assert b == 128
                self.fine += 1
                raw = '{"bbox_2d":[200,200,800,800]}'
            else:
                assert b == 64
                self.coarse += 1
                raw = '{"candidates":[{"bbox_2d":[300,300,500,500]}]}'
            results.append({"raw_text": raw, "total_visual_tokens": b, "latency_ms": 0})
        return results


def sample(tmp_path):
    p = tmp_path / "img.png"
    Image.new("RGB", (640, 480)).save(p)
    return {
        "sample_id": "foo",
        "width": 640,
        "height": 480,
        "expression": "small cup",
        "split": "test",
        "image_path": str(p),
        "gt_bbox": [220, 160, 300, 220],
        "meta": {"slice": "detail_heavy", "has_relation": False},
    }


def test_collection(tmp_path):
    cfg, model, row = load_config(), Fake(), sample(tmp_path)
    args = (cfg, model, [row], tmp_path, "train", 192, 8)
    first = collect(*args)[0]
    assert model.coarse == 1 and model.fine == 5
    assert first["boxes"][1] == first["boxes"][4]
    assert first["tokens"] == [192] * 6 and first["ious"][4] == first["ious"][1]
    assert first["rewards"] == list(map(reward, first["ious"]))
    assert collect(*args)[0] == first
    assert model.fine == 5 and model.coarse == 1
    with pytest.raises(ValueError):
        collect(cfg, model, [row], tmp_path, "eval", 192, 8)
    stage = records(tmp_path / "stage1_train_bg64.jsonl")["foo"]
    assert "gt_bbox" not in asdict(coarse_input(row, stage, 128))["extra"]
    changed = dict(row, gt_bbox=[0, 0, 10, 10])
    second = collect(cfg, model, [changed], tmp_path, "val", 192, 8)[0]
    assert second["geometry"] == first["geometry"]
    assert second["boxes"] == first["boxes"] and second["ious"] != first["ious"]


def test_overlap_and_stale_cache(tmp_path):
    cfg, row = load_config(), sample(tmp_path)
    cfg["project"]["output_dir"] = str(tmp_path)
    for split in ("train", "val"):
        (tmp_path / f"test_{split}.json").write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="overlapping"):
        manifests(cfg)
    guard_cache(tmp_path, {"budget": 192})
    with pytest.raises(ValueError, match="stale"):
        guard_cache(tmp_path, {"budget": 256})
    assert [reward(x) for x in (0, 0.5, 0.75, 1)] == [0, 1, 1.5, 1.75]
