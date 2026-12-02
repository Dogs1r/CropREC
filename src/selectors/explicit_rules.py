"""Independent explicit cropping strategies.

Each strategy inherits directly from BaseRegionSelector with no cross-strategy
inheritance, so modifying one rule never alters another.
"""

from src.pipeline.geometry import area, union
from src.selectors.base import (
    BaseRegionSelector,
    CropProposal,
    SelectorInput,
    get_registered_selector,
)


class FixedScaleSelector(BaseRegionSelector):
    def __init__(self, scale: float, minimum: int = 64):
        self.scale = scale
        self.minimum = minimum
        self.name = f"fixed_{scale}"

    def select(self, inp: SelectorInput) -> list[CropProposal]:
        return [
            self.make_proposal(
                inp,
                inp.candidates[0]["bbox"],
                scale=self.scale,
                minimum=self.minimum,
                tag=self.name,
            )
        ]


class CandidateUnionSelector(BaseRegionSelector):
    def __init__(
        self,
        top_k: int = 3,
        margin: float = 1.2,
        fallback_scale: float = 1.8,
        minimum: int = 64,
    ):
        self.name = "candidate_union"
        self.top_k = top_k
        self.margin = margin
        self.fallback_scale = fallback_scale
        self.minimum = minimum

    def select(self, inp: SelectorInput) -> list[CropProposal]:
        boxes = [c["bbox"] for c in inp.candidates[: self.top_k]]
        if len(boxes) == 1:
            return [
                self.make_proposal(
                    inp,
                    boxes[0],
                    scale=self.fallback_scale,
                    minimum=self.minimum,
                    tag=self.name,
                )
            ]
        return [
            self.make_proposal(
                inp,
                union(boxes),
                scale=self.margin,
                minimum=self.minimum,
                tag=self.name,
            )
        ]


class RelationAwareHeuristicSelector(BaseRegionSelector):
    def __init__(
        self,
        tight_scale: float = 1.3,
        context_scale: float = 2.5,
        union_margin: float = 1.15,
        max_union_area_ratio: float = 0.75,
        minimum: int = 64,
    ):
        self.name = "relation_aware_heuristic"
        self.tight_scale = tight_scale
        self.context_scale = context_scale
        self.union_margin = union_margin
        self.max_union_area_ratio = max_union_area_ratio
        self.minimum = minimum

    def select(self, inp: SelectorInput) -> list[CropProposal]:
        boxes = [c["bbox"] for c in inp.candidates]
        top = boxes[0]
        relation = inp.extra["has_relation"]
        if relation and inp.reference_objects:
            reference = inp.reference_objects[0]["bbox"]
            proposal = self.make_proposal(
                inp,
                union([top, reference]),
                scale=self.union_margin,
                minimum=self.minimum,
                tag=self.name,
            )
            width, height = inp.image_size
            if area(proposal.bbox) <= width * height * self.max_union_area_ratio:
                return [proposal]
        nearby = any(
            area(union([top, box])) <= 4 * (area(top) + area(box)) for box in boxes[1:]
        )
        scale = self.context_scale if relation or nearby else self.tight_scale
        return [
            self.make_proposal(
                inp,
                top,
                scale=scale,
                minimum=self.minimum,
                tag=self.name,
            )
        ]


class MultiCropSplitSelector(BaseRegionSelector):
    def __init__(
        self,
        tight_scale: float = 1.3,
        context_scale: float = 2.8,
        tight_budget_ratio: float = 0.6,
        minimum: int = 64,
    ):
        self.name = "multi_crop_split"
        self.tight_scale = tight_scale
        self.context_scale = context_scale
        self.split_ratio = tight_budget_ratio
        self.minimum = minimum

    def select(self, inp: SelectorInput) -> list[CropProposal]:
        if inp.budget_local < 2:
            raise ValueError("Multi-crop requires at least two tokens")
        tight = max(
            1, min(inp.budget_local - 1, round(inp.budget_local * self.split_ratio))
        )
        top = inp.candidates[0]["bbox"]
        return [
            self.make_proposal(
                inp,
                top,
                scale=self.tight_scale,
                minimum=self.minimum,
                budget=tight,
                tag="tight",
            ),
            self.make_proposal(
                inp,
                top,
                scale=self.context_scale,
                minimum=self.minimum,
                budget=inp.budget_local - tight,
                tag="context",
            ),
        ]


def RuleSelector(name: str, cfg: dict) -> BaseRegionSelector:
    """Resolve a selector by name from registered plugins or built-in rules."""
    custom = get_registered_selector(name, cfg)
    if custom is not None:
        return custom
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
