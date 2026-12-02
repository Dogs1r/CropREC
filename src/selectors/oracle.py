"""GT-dependent upper bounds, excluded from deployable method rankings."""

from src.selectors.base import BaseRegionSelector, CropProposal, SelectorInput


class GTGuidedOracleSelector(BaseRegionSelector):
    def __init__(self, scale: float = 1.5, minimum: int = 64):
        self.scale = scale
        self.minimum = minimum
        self.name = "oracle_gt_crop"

    def select(self, inp: SelectorInput) -> list[CropProposal]:
        return [
            self.make_proposal(
                inp,
                inp.extra["gt_bbox"],
                scale=self.scale,
                minimum=self.minimum,
                tag=self.name,
            )
        ]


class BestOfFixedScalesOracle:
    """Choose a prediction post hoc using IoU, with one selected policy's cost."""

    @staticmethod
    def choose(results):
        return max(results, key=lambda row: (row["iou"], row["method"]))
