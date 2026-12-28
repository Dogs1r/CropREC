"""Offline feature and cache checks. No model downloads or GPU required."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.features.lightweight_encoder import FrozenEncoder
from src.selectors.base import SelectorInput
from src.selectors.cropvlm_selector import action_proposal


def fake_encoder(is_siglip=True):
    encoder = FrozenEncoder.__new__(FrozenEncoder)
    encoder.is_siglip = is_siglip
    encoder.device = torch.device("cpu")
    encoder.max_length = 64

    def tokenizer(texts, **opts):
        assert opts["padding"] == "max_length"
        ids = torch.tensor([[3.0, 4.0, 0.0] for _ in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def features(input_ids, attention_mask=None):
        assert (attention_mask is None) == is_siglip
        return input_ids

    def processor(images, return_tensors):
        return {"pixel_values": torch.tensor([im.getpixel((0, 0)) for im in images])}

    encoder.tokenizer = tokenizer
    encoder.processor = processor
    encoder.model = SimpleNamespace(
        get_text_features=features,
        get_image_features=lambda pixel_values: SimpleNamespace(pooler_output=pixel_values),
        parameters=list,
        config=SimpleNamespace(),
    )
    return encoder


@pytest.mark.parametrize("siglip", [True, False])
def test_crop_cosines_and_batch_order(siglip):
    red = Image.new("RGB", (4, 4), "red")
    red.putpixel((1, 1), (0, 200, 0))
    blue = Image.new("RGB", (4, 4), "blue")
    boxes = [[1, 1, 3, 3], [0, 0, 4, 4]] * 3
    encoder = fake_encoder(siglip)
    first, second = encoder.encode_batch([(red, "red", boxes), (blue, "blue", boxes)])
    assert first["text"] == pytest.approx([0.6, 0.8, 0])
    assert first["vision"] == pytest.approx([0.6] + [0.8, 0.6] * 3 + [0, 1] * 3)
    assert second["vision"] == pytest.approx([0] * 7 + [1] * 6)


def test_live_cache_equivalence(tmp_path):
    cfg = {"budget": {"min_crop_side_px": 4}, "selectors": {"candidate_union": {}}}
    image = Image.new("RGB", (40, 40), "blue")
    image.paste("red", (12, 12, 36, 36))
    path = tmp_path / "sample.png"
    image.save(path)
    inp = SelectorInput(
        "s", image.size, "red cup", [{"bbox": [16, 16, 24, 24]}], [], 128, {"image_path": path}
    )
    encoder = fake_encoder()
    boxes = [action_proposal(inp, i, cfg).bbox for i in range(6)]
    assert encoder.encode_one(inp, cfg) == encoder.encode_batch([(image, inp.expression, boxes)])[0]
    with pytest.raises(ValueError, match="Invalid crop"):
        encoder.encode_batch([(image, "bad", [[-1, 1, 3, 3]] * 6)])


def test_cache_membership_resume_and_invalidation(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/05_cache_features.py"
    cache = runpy.run_path(str(path))["cache"]
    monkeypatch.setitem(cache.__globals__, "FrozenEncoder", lambda *a, **kw: fake_encoder())
    img = tmp_path / "fake.png"
    Image.new("RGB", (40, 40), "red").save(img)
    train = {
        "sample_id": "a",
        "expression": "cup",
        "image_path": str(img),
        "boxes": [[1, 1, 6, 6]] * 6,
    }
    val = dict(train, sample_id="b")
    for split, row in [("train", train), ("val", val)]:
        (tmp_path / f"test_{split}.json").write_text(json.dumps([row]))
    args = SimpleNamespace(
        rewards=tmp_path / "rewards.jsonl",
        out=tmp_path / "feat.jsonl",
        manifest_dir=tmp_path,
        model="test",
        device="cpu",
        batch_size=2,
    )
    args.rewards.write_text(json.dumps(dict(train, sample_id="heldout")))
    with pytest.raises(ValueError, match="not in train or val"):
        cache(args)
    args.rewards.write_text(json.dumps(train) + "\n" + json.dumps(val))
    with pytest.raises(ValueError, match="exactly one"):
        cache(args)
    args.rewards.write_text(json.dumps(train))
    cache(args)
    expected = args.out.read_text()
    assert set(json.loads(expected)) == {"sample_id", "text", "vision"}
    args.out.write_text(expected + '{"sample_id":')
    cache(args)
    assert args.out.read_text() == expected
    args.rewards.write_text(json.dumps(dict(train, boxes=[[1, 1, 7, 7]] * 6)))
    with pytest.raises(ValueError, match="Stale cached"):
        cache(args)
