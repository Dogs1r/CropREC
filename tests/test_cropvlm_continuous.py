import argparse
import json
import runpy

import pytest
import torch
import yaml
from PIL import Image
from torch import distributions as D

from src.pipeline.cropvlm import collect, digest, guard_cache, load_config
from src.pipeline.runner import records
from src.selectors.base import SelectorInput
from src.selectors.cropvlm_continuous import (
    continuous_loss,
    equivalent_expansion,
    expansion,
    expansion_proposal,
    load_continuous_selector,
)
from src.selectors.cropvlm_selector import ACTION_NAMES


def test_asymmetric_geometry():
    cfg = load_config()
    inp = SelectorInput("id", (640, 480), "cup", [{"bbox": [10, 100, 110, 200]}], [], 128)
    box = [10, 50, 310, 225]
    sides = equivalent_expansion(inp, box)
    assert sides == [0, 2, 0.5, 0.25]
    prop = expansion_proposal(inp, sides, cfg)
    assert prop.bbox == box and prop.token_budget == 128
    assert expansion_proposal(inp, [2, 0, 0, 0], cfg).bbox == [0, 100, 110, 200]
    assert equivalent_expansion(inp, [0, 0, 640, 480]) == [0.1, 2, 1, 2]
    with pytest.raises(ValueError):
        expansion_proposal(inp, [1, 1, 1, 2.5], cfg)
    inp.candidates.clear()
    assert expansion_proposal(inp, [1] * 4, cfg).bbox == [0, 0, 640, 480]


def test_latent_objective_matches_transformed_density():
    # Compare against explicit Jacobian-corrected log densities after squashing.
    gen = torch.Generator().manual_seed(43)
    old = torch.randn(2, 4, dtype=torch.double, generator=gen)
    current = (old + 0.12).requires_grad_()
    reference = old - 0.02
    z = old[:, None] + 0.5 * torch.randn(2, 4, 4, dtype=torch.double, generator=gen)
    y = torch.tensor([[1, 0, 0, 0], [2, 1, 0, 1]], dtype=torch.double)
    actual = continuous_loss(current, old, reference, z, y, 0.5)

    def logp(mu):
        dist = D.TransformedDistribution(
            D.Normal(mu[:, None], 0.5), [D.SigmoidTransform(), D.AffineTransform(0.0, 2.0)]
        )
        return dist.log_prob(expansion(z)).sum(-1)

    ratio = (logp(current) - logp(old)).exp()
    adv = (y - y.mean(1, keepdim=True)) / y.std(1, unbiased=False, keepdim=True)
    kl = D.kl_divergence(D.Normal(current, 0.5), D.Normal(reference, 0.5)).sum(-1)
    expected = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean() + 0.05 * kl.mean()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert current.grad.isfinite().all() and current.grad.norm() > 0
    assert continuous_loss(old, old, old, z, y * 0, 0.5).item() == 0


def test_sft_and_semionline_pipeline(tmp_path):
    class Fake:
        calls = 0

        def call_batch(self, jobs):
            self.calls += len(jobs)
            return [
                {
                    "raw_text": '{"bbox_2d":[250,250,750,750]}'
                    if local
                    else '{"candidates":[{"bbox_2d":[300,300,600,600],"score":0.8}]}',
                    "total_visual_tokens": budget,
                    "latency_ms": 1.0,
                }
                for _, budget, _, local in jobs
            ]

    script = runpy.run_path("scripts/06_train_continuous.py")
    cfg = load_config()
    cfg["project"]["output_dir"] = str(tmp_path)
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg))
    image = tmp_path / "sample.png"
    Image.new("RGB", (640, 480)).save(image)
    row = {
        "width": 640,
        "height": 480,
        "image_path": str(image),
        "expression": "the cup to the left",
        "split": "test",
        "gt_bbox": [200, 160, 360, 240],
        "meta": {"has_relation": True},
    }
    cache, out = tmp_path / "cache", tmp_path / "out"
    data = {s: [dict(row, sample_id=s)] for s in ("train", "val")}
    guard_cache(
        cache,
        {
            "config": digest(cfg),
            "manifest": digest(data),
            "actions": list(ACTION_NAMES),
            "total": 192,
        },
    )
    fake = Fake()
    for s, rows in data.items():
        (tmp_path / f"test_{s}.json").write_text(json.dumps(rows))
        collect(cfg, fake, rows, cache, s, total=192, batch_size=4)
    # No val rewards or eval manifest are available to train().
    (cache / "offline_rewards_val.jsonl").unlink()
    args = argparse.Namespace(
        config=config,
        cache=cache,
        out=out,
        batch_size=4,
        epochs=2,
        steps=2,
        hard_count=1,
        sigma=0.5,
        beta=0.05,
    )
    before = fake.calls
    reports = script["train"](args, lambda _: fake)
    assert set(reports) == {"sft", "grpo"}
    assert 3 <= fake.calls - before <= 6
    assert len(records(out / "grpo_train.jsonl")["train"]["boxes"]) == 4
    (inp,) = script["cached_inputs"](cfg, cache, data["val"], "val")
    for phase in reports:
        assert reports[phase]["n"] == 1 and reports[phase]["avg_tokens"] == 192
        selector = load_continuous_selector(cfg, out / f"{phase}.pt")
        assert (
            selector.select(inp)[0].bbox == records(out / f"{phase}_val.jsonl")["val"]["boxes"][0]
        )
    with pytest.raises(ValueError, match="train/val"):
        script["cached_inputs"](cfg, cache, data["val"], "eval")
    before = fake.calls
    assert script["train"](args, lambda _: fake) == reports
    assert fake.calls == before
