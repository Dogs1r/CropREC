from copy import deepcopy

import pytest
import torch

from src.pipeline.cropvlm import load_config
from src.selectors.base import SelectorInput
from src.selectors.cropvlm_learning import (
    MODES,
    advantages,
    fit,
    fit_transform,
    group_objective,
    load_selector,
    normalize,
)
from src.selectors.cropvlm_selector import ACTION_NAMES, Policy


def test_group_advantage_and_gradient():
    y = torch.tensor([[1.0] * 6, [0.0, 0.1, 0.2, 0.3, 0.4, 1.0]])
    adv = advantages(y)
    assert adv[0].abs().sum().item() == 0
    logits = torch.zeros_like(y, requires_grad=True)
    ref = logits.log_softmax(1).detach()
    loss = group_objective(logits, ref, ref, adv)
    loss.backward()
    assert logits.grad[0].abs().sum().item() < 1e-7
    assert logits.grad[1, 0].item() > 0 and logits.grad[1, -1].item() < 0


@pytest.mark.parametrize("mode", MODES)
def test_transform(mode):
    torch.manual_seed(42)
    dims = {"geom": 24, "geom_text": 27 + 128, "geom_text_vision": 27 + 128 + 13}
    x = torch.randn(68, dims[mode])
    tr = fit_transform(x, mode)
    a = normalize(x, tr)
    assert torch.allclose(a[0], normalize(x[0], tr), atol=2e-5)
    assert torch.isfinite(a).all() and a.size(1) <= 104


def test_policy_and_restore(tmp_path):
    torch.manual_seed(42)
    x = torch.randn(64, 24)
    tr = fit_transform(x, "geom")
    y = torch.zeros(64, 6)
    y[:, 0] = 1
    data = (normalize(x, tr), y, y)
    head = Policy(24)
    for phase in ("sft", "grpo", "expected"):
        pol = head if phase == "sft" else deepcopy(head)
        best, hist = fit(pol, data, data, phase, seed=42, epochs=4)
        assert len(hist) == 4 and best["acc05"] > 0.85
    path = tmp_path / "geom.pt"
    torch.save(
        {
            "mode": "geom",
            "phase": "sft",
            "bg": 64,
            "actions": list(ACTION_NAMES),
            "transform": tr,
            "state": head.state_dict(),
        },
        path,
    )
    selector = load_selector(load_config(), path)
    inp = SelectorInput(
        "q", (640, 480), "target", [{"bbox": [20, 30, 80, 100]}], [], 128, {"has_relation": False}
    )
    proposals = selector.select(inp)
    assert len(proposals) == 1 and proposals[0].token_budget == 128
    assert proposals[0].tag in ACTION_NAMES
