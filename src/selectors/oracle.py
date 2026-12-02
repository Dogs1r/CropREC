"""GT-dependent upper bounds, excluded from deployable method rankings."""

from src.selectors.explicit_rules import FixedScaleSelector


class GTGuidedOracleSelector(FixedScaleSelector):
    def __init__(self, scale=1.5, minimum=64):
        super().__init__(scale, minimum)
        self.name = "oracle_gt_crop"

    def select(self, inp):
        return [self.proposal(inp, inp.extra["gt_bbox"], self.scale)]


class BestOfFixedScalesOracle:
    """Choose a prediction post hoc using IoU, with one selected policy's cost."""

    @staticmethod
    def choose(results):
        return max(results, key=lambda row: (row["iou"], row["method"]))
