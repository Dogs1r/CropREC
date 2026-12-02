"""Explicit selectors only receive coarse predictions and the local token cap."""

from src.pipeline.geometry import area, sanitize_crop_box, union
from src.selectors.base import BaseRegionSelector, CropProposal


class FixedScaleSelector(BaseRegionSelector):
    def __init__(self, scale, minimum=64):
        self.scale = scale
        self.minimum = minimum
        self.name = f"fixed_{scale}"

    def proposal(self, inp, box, scale, budget=None, tag=None):
        return CropProposal(
            sanitize_crop_box(box, inp.image_size, scale, self.minimum),
            inp.budget_local if budget is None else budget,
            tag or self.name,
        )

    def select(self, inp):
        return [self.proposal(inp, inp.candidates[0]["bbox"], self.scale)]


class CandidateUnionSelector(FixedScaleSelector):
    name = "candidate_union"

    def __init__(self, top_k=3, margin=1.2, fallback_scale=1.8, minimum=64):
        super().__init__(fallback_scale, minimum)
        self.name = "candidate_union"
        self.top_k = top_k
        self.margin = margin

    def select(self, inp):
        boxes = [c["bbox"] for c in inp.candidates[: self.top_k]]
        if len(boxes) == 1:
            return super().select(inp)
        return [self.proposal(inp, union(boxes), self.margin)]


class RelationAwareHeuristicSelector(FixedScaleSelector):
    def __init__(
        self,
        tight_scale=1.3,
        context_scale=2.5,
        union_margin=1.15,
        max_union_area_ratio=0.75,
        minimum=64,
    ):
        super().__init__(tight_scale, minimum)
        self.name = "relation_aware_heuristic"
        self.context_scale = context_scale
        self.union_margin = union_margin
        self.max_union_area_ratio = max_union_area_ratio

    def select(self, inp):
        boxes = [c["bbox"] for c in inp.candidates]
        top = boxes[0]
        relation = inp.extra["has_relation"]
        if relation and inp.reference_objects:
            reference = inp.reference_objects[0]["bbox"]
            proposal = self.proposal(inp, union([top, reference]), self.union_margin)
            width, height = inp.image_size
            if area(proposal.bbox) <= width * height * self.max_union_area_ratio:
                return [proposal]
        nearby = any(
            area(union([top, box])) <= 4 * (area(top) + area(box)) for box in boxes[1:]
        )
        scale = self.context_scale if relation or nearby else self.scale
        return [self.proposal(inp, top, scale)]


class MultiCropSplitSelector(FixedScaleSelector):
    def __init__(
        self, tight_scale=1.3, context_scale=2.8, tight_budget_ratio=0.6, minimum=64
    ):
        super().__init__(tight_scale, minimum)
        self.name = "multi_crop_split"
        self.context_scale = context_scale
        self.split_ratio = tight_budget_ratio

    def select(self, inp):
        if inp.budget_local < 2:
            raise ValueError("Multi-crop requires at least two tokens")
        tight = max(
            1, min(inp.budget_local - 1, round(inp.budget_local * self.split_ratio))
        )
        top = inp.candidates[0]["bbox"]
        return [
            self.proposal(inp, top, self.scale, tight, "tight"),
            self.proposal(
                inp, top, self.context_scale, inp.budget_local - tight, "context"
            ),
        ]


def RuleSelector(name, cfg):
    """Build the selector configured by the experiment entry point."""
    minimum = cfg["budget"]["min_crop_side_px"]
    if name.startswith("fixed_"):
        return FixedScaleSelector(float(name.split("_")[1]), minimum)
    if name == "oracle_gt_crop":
        from src.selectors.oracle import GTGuidedOracleSelector

        return GTGuidedOracleSelector(cfg["selectors"][name]["scale"], minimum)
    classes = {
        "candidate_union": CandidateUnionSelector,
        "relation_aware_heuristic": RelationAwareHeuristicSelector,
        "multi_crop_split": MultiCropSplitSelector,
    }
    return classes[name](**cfg["selectors"][name], minimum=minimum)
