"""Single-view batch inference for CropREC's offline experiments."""

import os
import time
from contextlib import contextmanager

import torch
from PIL import Image

from src.vlm.qwen_vlm import Qwen, audit, grid_size


def patch_linear(layer, x):
    """Exact full-patch projection algebra. Floating-point summation order may differ."""
    if (
        x.ndim != 5
        or tuple(x.shape[2:]) != layer.kernel_size
        or layer.groups != 1
        or layer.padding != (0, 0, 0)
        or layer.dilation != (1, 1, 1)
        or layer.stride != layer.kernel_size
    ):
        raise ValueError("Expected exactly one non-overlapping patch per Conv3d input")
    y = torch.nn.functional.linear(x.flatten(1), layer.weight.flatten(1), layer.bias)
    return y[:, :, None, None, None]


@contextmanager
def batch_projection(model):
    # The stock Conv3d backend is very slow on some GPU/driver builds when
    # every patch has the same size as the kernel. Scope the optimization to
    # the batched forward only. Never replace parameters or alter Qwen.call().
    visual = getattr(getattr(model, "model", None), "visual", None)
    layer = getattr(getattr(visual, "patch_embed", None), "proj", None)
    if not isinstance(layer, torch.nn.Conv3d) or os.getenv("CROPREC_STOCK_CONV") == "1":
        yield
        return
    previous = vars(layer).get("forward")
    try:
        layer.forward = lambda x: patch_linear(layer, x)
        yield
    finally:
        if previous is None:
            del layer.forward
        else:
            layer.forward = previous


class BatchQwen(Qwen):
    @torch.inference_mode()
    def call_batch(self, jobs: list[tuple[Image.Image, int, str, bool]]) -> list[dict]:
        """Run independent (RGB image, budget, text, is_crop) requests in order.

        latency_ms is elapsed batch time divided by batch size (throughput cost).
        Use inherited call() to measure single-request latency or use multiple views.
        """
        if not jobs:
            return []
        start = time.perf_counter()
        limits = self.cfg["budget"]
        resized, texts, templates = [], [], {}
        for image, budget, prompt, local in jobs:
            key = "allow_upscale_crop" if local else "allow_upscale_global"
            size = grid_size(image.size, budget, self.merge * self.patch, limits.get(key, True))
            resized.append(image.resize(size, Image.Resampling.LANCZOS))
            if prompt not in templates:
                content = [{"type": "image"}, {"type": "text", "text": prompt}]
                templates[prompt] = self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            texts.append(templates[prompt])

        tokenizer = self.processor.tokenizer
        original_side = tokenizer.padding_side
        try:
            tokenizer.padding_side = "left"
            inputs = self.processor(
                text=texts,
                images=resized,
                do_resize=False,
                padding=True,
                return_tensors="pt",
            )
        finally:
            tokenizer.padding_side = original_side

        ids, grids, mask = inputs.input_ids, inputs.image_grid_thw, inputs.attention_mask
        if ids.shape[0] != len(jobs) or grids.shape[0] != len(jobs):
            raise ValueError("Each batch request requires one prompt and one image")
        if not mask[:, -1].all() or (mask[:, :-1] > mask[:, 1:]).any():
            raise ValueError("Batched generation requires left-padded inputs")
        # Check placeholder counts independently. A batch-wide sum could hide
        # tokens wrongly attributed to another sample.
        counts = [
            audit(grids[i : i + 1], self.merge, ids[i : i + 1], self.image_token, [job[1]])
            for i, job in enumerate(jobs)
        ]
        grid_rows = grids.tolist()
        # Keep the processor's full multimodal inputs. Qwen derives its own
        # rotary positions from the image grids, modality IDs and attention mask.
        width = ids.shape[1]
        with batch_projection(self.net):
            out = self.net.generate(
                **inputs.to(self.net.device),
                do_sample=False,
                max_new_tokens=self.cfg["model"]["max_new_tokens"],
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.batch_decode(out[:, width:].cpu().tolist(), skip_special_tokens=True)
        if len(raw) != len(jobs):
            raise ValueError("Expected one decoded response per request")
        amortized_ms = 1000 * (time.perf_counter() - start) / len(jobs)
        return [
            {
                "raw_text": raw[i],
                "visual_tokens_per_image": counts[i],
                "total_visual_tokens": counts[i][0],
                "resized_sizes": [resized[i].size],
                "original_sizes": [job[0].size],
                "image_grid_thw": [grid_rows[i]],
                "latency_ms": amortized_ms,
            }
            for i, job in enumerate(jobs)
        ]
