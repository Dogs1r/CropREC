from abc import ABC, abstractmethod
from dataclasses import dataclass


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
    @abstractmethod
    def select(self, inp: SelectorInput) -> list[CropProposal]:
        pass
