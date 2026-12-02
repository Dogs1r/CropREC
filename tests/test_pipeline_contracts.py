import json
from pathlib import Path

import pytest
import torch
import yaml

from src.data.roborefit import Sample, subset
from src.pipeline.geometry import iou, project, sanitize_crop_box
from src.selectors.base import SelectorInput
from src.selectors.explicit_rules import RuleSelector
from src.vlm.prompts import parse
from src.vlm.qwen_vlm import audit, grid_size


@pytest.mark.parametrize(
    "size,budget", [((640, 480), 128), ((64, 900), 128), ((900, 64), 384), ((1, 1), 16)]
)
def test_resize_budget(size, budget):
    w, h = grid_size(size, budget, 32)
    assert w % 32 == h % 32 == 0
    assert 0 < w * h // 1024 <= budget


@pytest.mark.parametrize("size", [(30, 20), (640, 480)])
def test_crop_boundaries(size):
    box = sanitize_crop_box([-10, -20, 800, 900], size, minimum=64)
    assert 0 <= box[0] < box[2] <= size[0]
    assert 0 <= box[1] < box[3] <= size[1]
    assert box[2] - box[0] >= min(64, size[0])
    assert box[3] - box[1] >= min(64, size[1])


def test_coordinate_mapping():
    box = project([250, 200, 750, 800], [10, 20, 110, 220])
    assert box == [35, 60, 85, 180]
    assert iou(box, box) == 1
    assert iou(box, [0, 0, 1, 1]) == 0


@pytest.mark.parametrize(
    "raw",
    [
        '{"bbox_2d":[1,2,900,950]}',
        '```json\n[{"bbox_2d":[1,2,900,950]}]\n```',
        "[1,2,900,950]",
    ],
)
def test_output_formats(raw):
    boxes, _ = parse(raw, [0, 0, 640, 480])
    assert boxes[0]["normalized"] == [1, 2, 900, 950]


@pytest.mark.parametrize(
    "raw",
    [
        "broken",
        '{"bbox_2d":[-1,2,3,4]}',
        '{"bbox_2d":[1,2,3,1001]}',
        '{"bbox_2d":[5,2,3,4]}',
    ],
)
def test_bad_outputs(raw):
    assert parse(raw, [0, 0, 640, 480])[0] == []


def test_audit_rejects_mismatch():
    with pytest.raises(ValueError):
        audit(torch.tensor([[1, 4, 8]]), 2, torch.tensor([[99, 7, 7]]), 7, [8])


@pytest.mark.parametrize(
    "name",
    [
        "fixed_1.2",
        "fixed_1.8",
        "fixed_2.5",
        "fixed_3.5",
        "candidate_union",
        "relation_aware_heuristic",
        "multi_crop_split",
        "oracle_gt_crop",
    ],
)
def test_selector_budget_contract(name):
    cfg = yaml.safe_load(Path("configs/phase1_default.yaml").read_text())
    inp = SelectorInput(
        "test",
        (640, 480),
        "the red thing on the left",
        [{"bbox": [100, 100, 150, 150]}, {"bbox": [200, 100, 250, 150]}],
        [{"bbox": [300, 100, 400, 300]}],
        384,
        {"gt_bbox": [110, 110, 140, 140], "has_relation": True},
    )
    proposals = RuleSelector(name, cfg).select(inp)
    assert sum(p.token_budget for p in proposals) <= inp.budget_local
    assert all(p.token_budget > 0 for p in proposals)
    assert all(
        0 <= p.bbox[0] < p.bbox[2] <= 640 and 0 <= p.bbox[1] < p.bbox[3] <= 480
        for p in proposals
    )


def test_subset_reproducibility():
    rows = [
        Sample(
            str(i),
            "test",
            "",
            640,
            480,
            "",
            [0, 0, 1, 1],
            {"area_ratio": 0.01, "slice": "detail_heavy" if i % 2 else "other"},
        )
        for i in range(30)
    ]
    a = subset(rows, 13, 42)
    assert [r.sample_id for r in a] == [r.sample_id for r in subset(rows, 13, 42)]
    assert len({r.sample_id for r in a}) == 13


def test_manifests_disjoint():
    eval_path = Path("outputs/test_eval.json")
    sanity_path = Path("outputs/test_sanity.json")
    if not (eval_path.exists() and sanity_path.exists()):
        pytest.skip("Generated evaluation manifests not present in fresh clone")
    evaluate = json.loads(eval_path.read_text())
    sanity = json.loads(sanity_path.read_text())
    assert {r["sample_id"] for r in evaluate}.isdisjoint(r["sample_id"] for r in sanity)


def test_resume_repairs_last_torn_record(tmp_path):
    from src.pipeline.runner import records, append

    path = tmp_path / "predictions.jsonl"
    path.write_text('{"sample_id":"1"}\n{"sample_id":')
    assert list(records(path)) == ["1"]
    append(path, {"sample_id": "2"})
    assert list(records(path)) == ["1", "2"]
    assert list(records(path)) == ["1", "2"]


def test_resume_adds_missing_final_newline(tmp_path):
    from src.pipeline.runner import records, append

    path = tmp_path / "predictions.jsonl"
    path.write_text('{"sample_id":"1"}')
    records(path)
    append(path, {"sample_id": "2"})
    assert list(records(path)) == ["1", "2"]


def test_parse_nested_and_truncated_reference_objects():
    frame = [0, 0, 640, 480]
    nested = (
        '```json\n{"candidates":[{"bbox_2d":[100,100,200,200],'
        '"reference_objects":[{"bbox_2d":[300,100,400,200],"label":"mug"}]}]}\n```'
    )
    cands, refs = parse(nested, frame, coarse=True)
    assert len(cands) == 1
    assert len(refs) == 1
    assert refs[0]["normalized"] == [300, 100, 400, 200]

    truncated = (
        '```json\n{"candidates":[{"bbox_2d":[440,497,504,606],"label":"blue cone"}],'
        '"reference_objects":[{"bbox_2d":[300,478,360,575],"label":"yellow cone"},{"bbox_2d":[3'
    )
    cands2, refs2 = parse(truncated, frame, coarse=True)
    assert len(cands2) == 1
    assert len(refs2) == 1
    assert refs2[0]["normalized"] == [300, 478, 360, 575]


def test_no_global_upscale_caps_native_tokens():
    w, h = grid_size((640, 480), 512, 32, upscale=False)
    assert (w, h) == (640, 480)
    assert (w * h) // 1024 == 300


def test_custom_selector_and_local_and_global_mode(tmp_path):
    from PIL import Image
    from src.pipeline.runner import Runner
    from src.selectors.base import BaseRegionSelector, CropProposal

    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (640, 480), color=(128, 128, 128)).save(img_path)

    class DummySelector(BaseRegionSelector):
        name = "dummy_custom"

        def select(self, inp):
            assert "image_path" in inp.extra
            return [CropProposal([100, 100, 300, 300], inp.budget_local, "custom")]

    class FakeModel:
        def __init__(self):
            self.calls = []

        def call(self, images, budgets, prompt_text, local_flags):
            self.calls.append((len(images), budgets, local_flags, prompt_text))
            if len(images) == 1:
                raw = '{"candidates":[{"bbox_2d":[200,200,400,400],"score":0.9}],"reference_objects":[]}'
            else:
                raw = '{"bbox_2d":[0,0,1000,1000]}'
            return dict(
                raw_text=raw,
                visual_tokens_per_image=budgets,
                total_visual_tokens=sum(budgets),
                resized_sizes=[im.size for im in images],
                original_sizes=[im.size for im in images],
                image_grid_thw=[[1, 2, 2]] * len(images),
                latency_ms=1.0,
            )

    cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
    cfg["project"]["output_dir"] = str(tmp_path / "out")
    model = FakeModel()
    runner = Runner(cfg, model)
    sample = {
        "sample_id": "s1",
        "split": "test",
        "image_path": str(img_path),
        "width": 640,
        "height": 480,
        "expression": "the left cup",
        "gt_bbox": [100, 100, 300, 300],
        "meta": {"has_relation": True, "slice": "context_heavy"},
    }
    res = runner.run(
        [sample],
        "sanity",
        "dummy_custom",
        192,
        mode="local_and_global",
        selector=DummySelector(),
    )
    assert res["acc05"] == 1.0
    # Verify Stage 2 passed [local_crop, global_image] -> local_flags == [True, False]
    assert model.calls[-1][2] == [True, False]
    assert sum(model.calls[-1][1]) + 64 == 192


def test_selectors_are_mutually_independent():
    from src.selectors.base import BaseRegionSelector
    from src.selectors.explicit_rules import (
        CandidateUnionSelector,
        FixedScaleSelector,
        MultiCropSplitSelector,
        RelationAwareHeuristicSelector,
    )
    from src.selectors.oracle import GTGuidedOracleSelector

    for cls in (
        CandidateUnionSelector,
        RelationAwareHeuristicSelector,
        MultiCropSplitSelector,
        GTGuidedOracleSelector,
    ):
        assert issubclass(cls, BaseRegionSelector)
        assert not issubclass(cls, FixedScaleSelector)
