from abc import ABC, abstractmethod


class BaseVLM(ABC):
    @abstractmethod
    def call(self, images, budgets, prompt, local_flags):
        """Return generated text with audited per-image visual token usage."""
        raise NotImplementedError
