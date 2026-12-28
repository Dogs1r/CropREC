"""Frozen SigLIP / CLIP features shared by cache generation and live inference."""

import torch
import torch.nn.functional as F
from PIL import Image

from src.selectors.cropvlm_selector import ACTION_NAMES, action_proposal


def _unit(features):
    # HF 4.x returns projected tensors. Newer versions wrap them in ModelOutput.
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    return F.normalize(features.float(), dim=-1)


class FrozenEncoder:
    """Encode one expression and the full image plus the six candidate crops.

    text: L2-normalized text embedding.
    vision: [global-text, crop-text (6), crop-global (6)] cosine similarities
    in ACTION_NAMES order. No downstream predictions or annotations are read.
    """

    def __init__(self, model_id_or_path: str, device="cuda"):
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(model_id_or_path).eval()
        self.model.requires_grad_(False).to(self.device)
        config = self.model.config
        if config.model_type not in {"siglip", "clip"}:
            raise ValueError(f"Expected SigLIP or CLIP, got {config.model_type}")
        self.is_siglip = config.model_type == "siglip"
        self.max_length = config.text_config.max_position_embeddings
        self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        self.processor = AutoImageProcessor.from_pretrained(model_id_or_path)

    @torch.inference_mode()
    def encode_text(self, texts):
        # SigLIP was trained on fixed-length, padded sequences, including pads.
        tokens = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        kwargs = {"input_ids": tokens["input_ids"].to(self.device)}
        if not self.is_siglip and "attention_mask" in tokens:
            kwargs["attention_mask"] = tokens["attention_mask"].to(self.device)
        return _unit(self.model.get_text_features(**kwargs))

    @torch.inference_mode()
    def encode_batch(self, items):
        if not items:
            return []
        texts, views = [], []
        for image, expression, boxes in items:
            if len(boxes) != len(ACTION_NAMES):
                raise ValueError("Expected one crop box per action")
            texts.append(expression)
            views.append(image)
            for box in boxes:
                x0, y0, x1, y1 = box
                if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                    raise ValueError(f"Invalid crop {box} for {image.size}")
                views.append(image.crop(box))

        text = self.encode_text(texts)
        pixels = self.processor(images=views, return_tensors="pt")["pixel_values"]
        images = _unit(self.model.get_image_features(pixel_values=pixels.to(self.device)))
        images = images.reshape(len(items), 1 + len(ACTION_NAMES), -1)
        with_text = (images * text[:, None, :]).sum(-1)
        with_global = (images[:, 1:] * images[:, :1]).sum(-1)
        vision = torch.cat([with_text, with_global], dim=-1)
        return [
            {"text": t, "vision": v}
            for t, v in zip(text.cpu().tolist(), vision.cpu().tolist(), strict=True)
        ]

    def encode_one(self, inp, cfg):
        """Build exactly the same features from the live Stage 1 interface."""
        with Image.open(inp.extra["image_path"]) as f:
            image = f.convert("RGB")
        boxes = [action_proposal(inp, i, cfg).bbox for i in range(len(ACTION_NAMES))]
        return self.encode_batch([(image, inp.expression, boxes)])[0]
