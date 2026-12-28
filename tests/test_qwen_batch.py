"""Exercise batching and accounting on CPU without loading Qwen weights."""

import pytest
import torch
from PIL import Image

from src.vlm.qwen_batch import BatchQwen
from src.vlm.qwen_vlm import Qwen


class Inputs(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        assert device == "cpu"
        return self


class FakeTokenizer:
    padding_side = "right"
    eos_token_id = 2

    def batch_decode(self, generated, skip_special_tokens):
        # Trim the full padded prefix, including pads on shorter input rows.
        assert generated == [[45, 2, 2], [46, 47, 2]]
        assert skip_special_tokens
        return ["first", "second"]


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.batch = Inputs(
            input_ids=torch.tensor([[0, 0, 0, 1, 7, 3], [1, 7, 7, 7, 7, 3]]),
            attention_mask=torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]]),
            mm_token_type_ids=torch.tensor([[0, 0, 0, 0, 1, 0], [0, 1, 1, 1, 1, 0]]),
            image_grid_thw=torch.tensor([[1, 2, 2], [1, 4, 4]]),
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and not enable_thinking and add_generation_prompt
        assert messages[0]["content"][0] == {"type": "image"}
        return "template " + messages[0]["content"][1]["text"]

    def __call__(self, *, text, images, do_resize, padding, return_tensors):
        assert self.tokenizer.padding_side == "left"
        assert padding and not do_resize and return_tensors == "pt"
        assert text == ["template a", "template b"]
        assert [image.size for image in images] == [(32, 32), (64, 64)]
        return self.batch


class FakeNet:
    device = "cpu"

    def generate(self, **kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs["do_sample"] is False
        assert kwargs["max_new_tokens"] == 384
        assert kwargs["pad_token_id"] == 2
        assert kwargs["attention_mask"][0].sum() == 3
        assert kwargs["mm_token_type_ids"][1].sum() == 4
        assert kwargs["image_grid_thw"].shape == (2, 3)
        replies = torch.tensor([[45, 2, 2], [46, 47, 2]])
        return torch.cat([kwargs["input_ids"], replies], dim=1)


@pytest.fixture
def batch():
    model = object.__new__(BatchQwen)
    model.net = FakeNet()
    model.processor = FakeProcessor()
    model.cfg = {
        "budget": {"allow_upscale_crop": True, "allow_upscale_global": False},
        "model": {"max_new_tokens": 384, "enable_thinking": False},
    }
    model.merge, model.patch, model.image_token = 2, 16, 7
    image = Image.new("RGB", (32, 32))
    return model, [(image, 4, "a", False), (image, 4, "b", True)]


def test_single_view_batch(batch):
    model, jobs = batch
    assert BatchQwen.call is Qwen.call
    assert model.call_batch([]) == []
    first, second = model.call_batch(jobs)
    assert model.processor.tokenizer.padding_side == "right"
    assert first["latency_ms"] == second["latency_ms"] >= 0
    for row, side, tokens, text in [(first, 32, 1, "first"), (second, 64, 4, "second")]:
        assert row == {
            "raw_text": text,
            "visual_tokens_per_image": [tokens],
            "total_visual_tokens": tokens,
            "resized_sizes": [(side, side)],
            "original_sizes": [(32, 32)],
            "image_grid_thw": [[1, side // 16, side // 16]],
            "latency_ms": first["latency_ms"],
        }


def test_batch_audit_catches_per_sample_mismatch(batch):
    model, jobs = batch
    # Total remains five tokens but their attribution changes.
    model.processor.batch.image_grid_thw = model.processor.batch.image_grid_thw.flip(0)
    with pytest.raises(ValueError, match="Visual token audit failed"):
        model.call_batch(jobs)


def test_batch_rejects_right_padding(batch):
    model, jobs = batch
    model.processor.batch.attention_mask[0] = torch.tensor([1, 1, 1, 0, 0, 0])
    with pytest.raises(ValueError, match="left-padded"):
        model.call_batch(jobs)


def test_patch_projection_equivalence_and_recovery():
    from types import SimpleNamespace

    from src.vlm.qwen_batch import batch_projection

    layer = torch.nn.Conv3d(3, 8, (2, 4, 4), (2, 4, 4)).double()
    net = SimpleNamespace(
        model=SimpleNamespace(visual=SimpleNamespace(patch_embed=SimpleNamespace(proj=layer)))
    )
    x = torch.randn(6, 3, 2, 4, 4, dtype=torch.float64)
    expected = layer(x)
    with batch_projection(net):
        torch.testing.assert_close(layer(x), expected, rtol=1e-10, atol=1e-10)
    assert "forward" not in vars(layer)
