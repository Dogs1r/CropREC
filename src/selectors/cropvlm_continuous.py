"""Optional geometry-only policy for asymmetric, bounded crop expansion."""

import math

import torch
from torch import nn

from src.selectors.base import BaseRegionSelector, CropProposal, SelectorInput
from src.selectors.cropvlm_learning import advantages, normalize
from src.selectors.cropvlm_selector import geometry_features


class ExpansionPolicy(nn.Module):
    """Latent Gaussian mean for left, right, top and bottom in that order."""

    def __init__(self, input_dim=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        return self.net(x)


def expansion(z):
    return 2.0 * torch.sigmoid(z)


def _top(inp):
    return inp.candidates[0]["bbox"] if inp.candidates else [0, 0, *inp.image_size]


def equivalent_expansion(inp, box):
    """Project the winning discrete crop onto feasible, expansion-only actions."""
    x1, y1, x2, y2 = _top(inp)
    w, h = x2 - x1, y2 - y1
    left, top, right, bottom = box
    deltas = [(x1 - left) / w, (right - x2) / w, (y1 - top) / h, (bottom - y2) / h]
    return [min(2.0, max(0.0, d)) for d in deltas]


def expansion_proposal(inp: SelectorInput, sides, cfg, tag="cropvlm_continuous") -> CropProposal:
    if inp.budget_local <= 0 or len(sides) != 4 or not all(0 <= a <= 2 for a in sides):
        raise ValueError("Expected a positive local budget and four expansions in [0, 2]")
    left, right, top, bottom = sides
    x1, y1, x2, y2 = _top(inp)
    w, h = x2 - x1, y2 - y1
    width, height = inp.image_size
    # Clip each edge independently; do not translate a clipped crop to the other side.
    box = [
        max(0, math.floor(x1 - w * left)),
        max(0, math.floor(y1 - h * top)),
        min(width, math.ceil(x2 + w * right)),
        min(height, math.ceil(y2 + h * bottom)),
    ]
    return BaseRegionSelector.make_proposal(
        inp, box, minimum=cfg["budget"]["min_crop_side_px"], tag=tag
    )


def continuous_loss(mu, old_mu, ref_mu, z, rewards, sigma, beta=0.05, clip=0.2):
    """Clipped group objective for four on-policy latent samples per state.

    z is the sampled *latent* action, not the rounded or clipped image box.
    The shared 2*sigmoid bijection cancels in density ratios and preserves KL.
    Pixel rounding and clipping belong to the reward environment. The diagonal
    covariance is fixed at sigma**2 I for the policy, snapshot and SFT reference.
    """
    if not math.isfinite(sigma) or sigma <= 0 or beta < 0 or not 0 < clip < 1:
        raise ValueError("Invalid GRPO hyperparameters")
    if z.shape != (len(mu), 4, 4) or rewards.shape != z.shape[:2]:
        raise ValueError("Expected four actions and rewards per state")
    z = z.detach()
    old_sq = (z - old_mu.detach()[:, None]).square().sum(-1)
    new_sq = (z - mu[:, None]).square().sum(-1)
    ratio = ((old_sq - new_sq) / (2 * sigma**2)).exp()
    adv = advantages(rewards.detach())
    objective = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    kl = (mu - ref_mu.detach()).square().sum(-1) / (2 * sigma**2)
    return -objective.mean() + beta * kl.mean()


class CropVLMContinuousSelector(BaseRegionSelector):
    def __init__(self, cfg, policy, transform, name="cropvlm_continuous_sft"):
        self.cfg = cfg
        self.bg = cfg["budget"]["stage1_global_budget"]
        self.policy = policy.eval()
        self.transform = transform
        self.name = name

    @torch.inference_mode()
    def select(self, inp: SelectorInput) -> list[CropProposal]:
        raw = torch.tensor(geometry_features(inp, self.bg), dtype=torch.float32)
        x = normalize(raw, self.transform).to(next(self.policy.parameters()))
        sides = expansion(self.policy(x)).tolist()
        return [expansion_proposal(inp, sides, self.cfg, self.name)]


def load_continuous_selector(cfg, checkpoint):
    obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        obj["format"] != "expansion_v1"
        or obj["transform"]["mode"] != "geom"
        or obj["bg"] != cfg["budget"]["stage1_global_budget"]
        or obj["minimum"] != cfg["budget"]["min_crop_side_px"]
        or cfg["budget"]["stage2_mode"] != "local_only"
    ):
        raise ValueError("Incompatible continuous selector or budget configuration")
    policy = ExpansionPolicy()
    policy.load_state_dict(obj["state"])
    return CropVLMContinuousSelector(
        cfg, policy, obj["transform"], name=f"cropvlm_continuous_{obj['phase']}"
    )
