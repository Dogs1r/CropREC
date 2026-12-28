"""CropREC's six-action selector, shared by reward collection and inference.

Only consume the Stage 1 boxes and text available at inference. In particular,
never use area_ratio, slice or other GT-derived data from the dataset manifest.
"""

import math
import re
from collections.abc import Callable
from dataclasses import replace

import torch
from torch import nn

from src.pipeline.geometry import area, union
from src.selectors.base import BaseRegionSelector, CropProposal, SelectorInput
from src.selectors.explicit_rules import CandidateUnionSelector, FixedScaleSelector

# This order is part of the reward file and checkpoint format.
_SCALES = (1.2, 1.8, 2.5, 3.5)
ACTION_NAMES = tuple(f"fixed_{scale}" for scale in _SCALES) + (
    "candidate_union",
    "target_plus_ref_union",
)


def _check_action(idx: int) -> None:
    if not 0 <= idx < len(ACTION_NAMES):
        raise ValueError(f"Invalid CropVLM action index: {idx}")


def action_proposal(inp: SelectorInput, idx: int, cfg: dict) -> CropProposal:
    """Translate one action into one legal crop in original image coordinates."""
    _check_action(idx)
    if inp.budget_local <= 0:
        raise ValueError("CropVLM needs a positive local budget")
    if not inp.candidates:
        # Match Runner's fallback when collecting directly from Stage 1 records.
        inp = replace(inp, candidates=[{"bbox": [0, 0, *inp.image_size]}])
    minimum = cfg["budget"]["min_crop_side_px"]
    if idx < len(_SCALES):
        return FixedScaleSelector(_SCALES[idx], minimum).select(inp)[0]
    if ACTION_NAMES[idx] == "candidate_union":
        rule = CandidateUnionSelector(**cfg["selectors"]["candidate_union"], minimum=minimum)
        return rule.select(inp)[0]
    top = inp.candidates[0]["bbox"]
    if not inp.reference_objects:
        return BaseRegionSelector.make_proposal(
            inp, top, scale=2.2, minimum=minimum, tag=ACTION_NAMES[idx]
        )
    # Round outwards to keep fractional landmark edges inside the integer crop.
    x1, y1, x2, y2 = union([top] + [ref["bbox"] for ref in inp.reference_objects])
    box = [math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)]
    return BaseRegionSelector.make_proposal(inp, box, minimum=minimum, tag=ACTION_NAMES[idx])


class ActionSelector(BaseRegionSelector):
    """Select a single fixed action when building the offline reward table."""

    def __init__(self, cfg: dict, idx: int):
        _check_action(idx)
        self.cfg = cfg
        self.idx = idx
        self.name = ACTION_NAMES[idx]

    def select(self, inp: SelectorInput) -> list[CropProposal]:
        return [action_proposal(inp, self.idx, self.cfg)]


def _confidence(candidate: dict) -> float | None:
    # The VLM parser accepts missing or non-numeric scores in partial responses.
    try:
        score = float(candidate.get("score"))
    except (TypeError, ValueError, OverflowError):
        return None
    return min(1.0, max(0.0, score)) if math.isfinite(score) else None


def geometry_features(inp: SelectorInput, bg=64) -> list[float]:
    """24 Stage 1 features. The budget fraction assumes the local_only protocol.

    Top geometry (10), candidate count/confidence/gap (3), runner-up offsets,
    distance and enclosing area (4), landmark count and geometry (5), parse
    failure and global budget fraction (2). Missing pair features are zero.
    """
    width, height = inp.image_size
    failed = not inp.candidates or bool(((inp.extra or {}).get("stage1") or {}).get("parse_failed"))
    candidates = [] if failed else inp.candidates
    first = candidates[0] if candidates else {"bbox": [0, 0, width, height]}
    top = first["bbox"]
    x1, y1, x2, y2 = top
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = x2 - x1, y2 - y1

    def pair(other):
        if other is None:
            return [0.0] * 4
        box = other["bbox"]
        dx = ((box[0] + box[2]) / 2 - cx) / width
        dy = ((box[1] + box[3]) / 2 - cy) / height
        return [dx, dy, math.hypot(dx, dy), area(union([top, box])) / (width * height)]

    second = candidates[1] if len(candidates) > 1 else None
    refs = inp.reference_objects
    score, next_score = _confidence(first), _confidence(second or {})
    gap = score - next_score if score is not None and next_score is not None else 0.0
    return [
        x1 / width,
        y1 / height,
        x2 / width,
        y2 / height,
        cx / width,
        cy / height,
        w / width,
        h / height,
        w * h / (width * height),
        math.log(max(w, 1e-8) / max(h, 1e-8)),
        float(len(candidates)),
        score or 0.0,
        gap,
        *pair(second),
        float(len(refs)),
        *pair(refs[0] if refs else None),
        float(failed),
        bg / (bg + inp.budget_local),
    ]


# Match the attribute vocabulary of data.roborefit.prepare, without reading meta.
_DETAIL = frozenset(
    [
        "red",
        "yellow",
        "green",
        "blue",
        "black",
        "white",
        "orange",
        "pink",
        "metal",
        "plastic",
        "wooden",
        "striped",
        "round",
        "small",
        "large",
    ]
)


def text_flags(expression: str, has_relation: bool) -> list[float]:
    """Word count, explicit spatial relation and detail adjective flags."""
    words = re.findall(r"\w+", expression.lower())
    return [float(len(words)), float(has_relation), float(not _DETAIL.isdisjoint(words))]


class Policy(nn.Module):
    """Small policy head. Inputs must be standardized as during training."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, len(ACTION_NAMES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CropVLMDiscreteSelector(BaseRegionSelector):
    """Run a deployed policy; feature_fn includes the training-set transform."""

    def __init__(
        self,
        cfg: dict,
        policy: nn.Module,
        feature_fn: Callable[[SelectorInput], torch.Tensor],
        name: str = "cropvlm_discrete_sft",
    ):
        self.cfg = cfg
        self.policy = policy.eval()
        self.feature_fn = feature_fn
        self.name = name

    @torch.inference_mode()
    def select(self, inp: SelectorInput) -> list[CropProposal]:
        x = self.feature_fn(inp)
        if x.ndim != 1:
            raise ValueError("feature_fn must return a one-dimensional tensor")
        parameter = next(self.policy.parameters(), None)
        if parameter is not None:
            x = x.to(parameter)
        logits = self.policy(x.unsqueeze(0))
        if logits.shape != (1, len(ACTION_NAMES)) or not torch.isfinite(logits).all():
            raise ValueError("Expected one finite logit per crop action")
        idx = logits.argmax(dim=-1).item()
        return [action_proposal(inp, idx, self.cfg)]
