import math
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from src.vlm.base import BaseVLM


def grid_size(size, budget, factor, upscale=True):
    w, h = size
    # Minimal aspect distortion among grids near the budget ceiling.
    if not upscale:
        budget = min(budget, max(1, w * h // factor**2))
    if budget < 1:
        raise ValueError("No visual tokens allocated")
    ratio = w / h
    candidates = [(x, budget // x) for x in range(1, budget + 1)]
    x, y = min(
        candidates,
        key=lambda g: (
            abs(math.log(g[0] / g[1] / ratio)) + 2 * (1 - g[0] * g[1] / budget)
        ),
    )
    return x * factor, y * factor


def audit(grid, merge, ids, image_token, budgets):
    products = grid.prod(dim=1)
    if (products % merge**2).any():
        raise ValueError("Non-integral visual token count")
    counts = (products // merge**2).tolist()
    if (
        len(counts) != len(budgets)
        or any(n > b for n, b in zip(counts, budgets))
        or sum(counts) != int((ids == image_token).sum())
    ):
        raise ValueError(f"Visual token audit failed: {counts}, caps {budgets}")
    return counts


class Qwen(BaseVLM):
    def __init__(self, cfg):
        model = cfg["model"]
        path = model.get("local_dir") or model["model_id"]
        if not Path(path).exists():
            path = model["model_id"]
        opts = dict(revision=model.get("revision"))
        self.processor = AutoProcessor.from_pretrained(path, **opts)
        self.net = AutoModelForImageTextToText.from_pretrained(
            path,
            dtype=getattr(torch, model["dtype"]),
            device_map=model["device_map"],
            **opts,
        ).eval()
        self.net.requires_grad_(False)
        self.merge = self.processor.image_processor.merge_size
        self.patch = self.processor.image_processor.patch_size
        self.image_token = self.net.config.image_token_id
        self.cfg = cfg

    @torch.inference_mode()
    def call(self, images, budgets, prompt, local_flags):
        start = time.perf_counter()
        resized = []
        allow_upscale_crop = self.cfg["budget"].get("allow_upscale_crop", True)
        allow_upscale_global = self.cfg["budget"].get("allow_upscale_global", True)
        for im, b, local in zip(images, budgets, local_flags, strict=True):
            size = grid_size(
                im.size,
                b,
                self.merge * self.patch,
                allow_upscale_crop if local else allow_upscale_global,
            )
            resized.append(im.resize(size, Image.Resampling.LANCZOS))
        content = [{"type": "image"} for _ in images] + [
            {"type": "text", "text": prompt}
        ]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.cfg["model"]["enable_thinking"],
        )
        inputs = self.processor(
            text=[text], images=resized, do_resize=False, return_tensors="pt"
        )
        counts = audit(
            inputs.image_grid_thw,
            self.merge,
            inputs.input_ids,
            self.image_token,
            budgets,
        )
        inputs = inputs.to(self.net.device)
        out = self.net.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=self.cfg["model"]["max_new_tokens"],
            pad_token_id=self.processor.tokenizer.eos_token_id,
        )
        raw = self.processor.decode(
            out[0, inputs.input_ids.shape[-1] :], skip_special_tokens=True
        )
        return dict(
            raw_text=raw,
            visual_tokens_per_image=counts,
            total_visual_tokens=sum(counts),
            resized_sizes=[im.size for im in resized],
            original_sizes=[im.size for im in images],
            image_grid_thw=inputs.image_grid_thw.tolist(),
            latency_ms=1000 * (time.perf_counter() - start),
        )
