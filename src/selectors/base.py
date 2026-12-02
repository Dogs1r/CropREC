from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.pipeline.geometry import sanitize_crop_box


@dataclass
class CropProposal:
    bbox: list
    token_budget: int
    tag: str = "local"


@dataclass
class SelectorInput:
    sample_id: str
    image_size: tuple
    expression: str
    candidates: list
    reference_objects: list
    budget_local: int
    extra: dict | None = None


class BaseRegionSelector(ABC):
    name: str = "base"

    @staticmethod
    def make_proposal(
        inp: SelectorInput,
        box: list,
        scale: float = 1.0,
        minimum: int = 64,
        budget: int | None = None,
        tag: str = "local",
    ) -> CropProposal:
        return CropProposal(
            sanitize_crop_box(box, inp.image_size, scale, minimum),
            inp.budget_local if budget is None else budget,
            tag,
        )

    @abstractmethod
    def select(self, inp: SelectorInput) -> list[CropProposal]:
        pass


_SELECTOR_REGISTRY: dict[str, callable] = {}


def register_selector(name: str, factory: callable) -> None:
    """Register an independent selector factory so new methods plug in without modifying existing rules."""
    _SELECTOR_REGISTRY[name] = factory


def get_registered_selector(name: str, cfg: dict) -> BaseRegionSelector | None:
    factory = _SELECTOR_REGISTRY.get(name)
    return factory(cfg) if factory is not None else None
