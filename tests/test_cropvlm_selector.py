import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from src.selectors.base import SelectorInput
from src.selectors.cropvlm_selector import (
    ACTION_NAMES,
    ActionSelector,
    CropVLMDiscreteSelector,
    Policy,
    action_proposal,
    geometry_features,
    text_flags,
)
from src.selectors.explicit_rules import RuleSelector


@pytest.fixture
def cfg():
    return yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())


@pytest.fixture
def inp():
    return SelectorInput(
        sample_id="example",
        image_size=(640, 480),
        expression="Pick up the WHITE cup, left of the bowl.",
        candidates=[
            {"bbox": [80, 60, 160, 120], "score": 0.9},
            {"bbox": [400, 240, 480, 300], "score": 0.6},
        ],
        reference_objects=[
            {"bbox": [240.1, 105, 335.2, 184.5]},
            {"bbox": [44.9, 55.2, 64.0, 91.0]},
        ],
        budget_local=128,
        extra={"has_relation": True, "stage1": {"parse_failed": False}},
    )


def test_action_order_and_contract(cfg, inp):
    assert ACTION_NAMES == (
        "fixed_1.2",
        "fixed_1.8",
        "fixed_2.5",
        "fixed_3.5",
        "candidate_union",
        "target_plus_ref_union",
    )
    for idx, name in enumerate(ACTION_NAMES):
        collect = ActionSelector(cfg, idx)
        (prop,) = collect.select(inp)
        assert prop == action_proposal(inp, idx, cfg)
        assert collect.name == prop.tag == name
        assert prop.token_budget == 128
        if idx < 5:
            assert [prop] == RuleSelector(name, cfg).select(inp)
        else:
            # The runner-up is not part of the target + landmarks action.
            assert prop.bbox == [44, 55, 336, 185]
    for idx in [-1, len(ACTION_NAMES)]:
        with pytest.raises(ValueError):
            ActionSelector(cfg, idx)
    with pytest.raises(ValueError):
        action_proposal(replace(inp, budget_local=0), 0, cfg)


def test_single_candidate_and_missing_landmarks(cfg, inp):
    one = replace(inp, candidates=inp.candidates[:1], reference_objects=[])
    for idx, scale in [(4, 1.8), (5, 2.2)]:
        proposal = action_proposal(one, idx, cfg)
        assert proposal.bbox == RuleSelector(f"fixed_{scale}", cfg).select(one)[0].bbox
        assert proposal.tag == ACTION_NAMES[idx]


def test_empty_stage1_and_runner_fallback_agree(cfg, inp):
    empty = replace(inp, candidates=[], reference_objects=[], extra=None)
    frame = [0, 0, *inp.image_size]
    fallback = replace(
        empty,
        candidates=[{"bbox": frame}],
        extra={"stage1": {"parse_failed": True}},
    )
    assert geometry_features(empty) == geometry_features(fallback)
    assert geometry_features(empty)[-2] == 1
    assert geometry_features(empty)[10] == 0
    for idx in range(6):
        assert action_proposal(empty, idx, cfg).bbox == frame
        assert action_proposal(fallback, idx, cfg).bbox == frame


def test_features_and_gt_independence(cfg, inp):
    f = geometry_features(inp)
    assert len(f) == 24 and all(map(math.isfinite, f))
    assert f[:4] == pytest.approx([0.125, 0.125, 0.25, 0.25])
    assert f[8:13] == pytest.approx([1 / 64, math.log(80 / 60), 2, 0.9, 0.3])
    assert f[-2:] == pytest.approx([0, 1 / 3])
    assert geometry_features(inp, bg=96)[-1] == pytest.approx(96 / 224)
    assert text_flags(inp.expression, True) == [9, 1, 1]
    assert text_flags("roundabout", False) == [1, 0, 0]
    other = replace(
        inp,
        expression="irrelevant",
        sample_id="new",
        extra={"gt_bbox": [10, 10, 20, 20], "area_ratio": 1.0, "has_relation": False},
    )
    assert geometry_features(other) == f
    for idx in range(6):
        assert action_proposal(inp, idx, cfg) == action_proposal(other, idx, cfg)


@pytest.mark.parametrize("score", [None, "unknown", float("nan"), float("inf")])
def test_missing_or_invalid_scores_are_finite(inp, score):
    inp.candidates[0]["score"] = score
    features = geometry_features(inp)
    assert features[11:13] == [0, 0]
    assert all(map(math.isfinite, features))


def test_deployment_matches_offline_action(cfg, inp):
    policy = Policy(24).double()
    assert policy(torch.zeros(3, 24, dtype=torch.double)).shape == (3, 6)
    assert sum(p.numel() for p in policy.parameters()) < 1_000_000
    selector = CropVLMDiscreteSelector(
        cfg, policy, lambda row: torch.tensor(geometry_features(row))
    )
    assert not selector.policy.training
    with torch.no_grad():
        policy.net[-1].weight.zero_()
        for idx in range(6):
            policy.net[-1].bias.zero_()
            policy.net[-1].bias[idx] = 10.0
            assert selector.select(inp) == ActionSelector(cfg, idx).select(inp)
        policy.net[-1].bias[0] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            selector.select(inp)
