"""Change only the Stage 1 budget or the final views. Use precomputed crops when testing context."""

import time

import torch
from diagnose import (
    CFG,
    OLD,
    ST,
    BatchQwen,
    D,
    box_for,
    frame,
    image,
    make_row,
    parse,
    prepare,
    prompt,
    read_only,
    run_batches,
    score,
)
from PIL import Image

from src.vlm.qwen_batch import batch_projection
from src.vlm.qwen_vlm import audit, grid_size

NOTE = (
    "Image 1 is the zoomed-in local crop containing the target; "
    "the last image is the full scene for spatial context. "
    "Return coordinates ONLY in image 1 (the zoomed-in local crop)."
)


@torch.inference_mode()
def dual(model, batch, local, control=False):
    # Match Runner.local_and_global. Audit the number AND the order of each row's image tokens.
    imgs, texts, grids = [], [], []
    start = time.perf_counter()
    factor = model.merge * model.patch
    for r in batch:
        im = image(r)
        b = OLD[r["sample_id"]]["boxes"][0]
        full = im if not control else Image.new("RGB", im.size, (127, 127, 127))
        for view, cap, is_local in [(im.crop(b), local, True), (full, 64, False)]:
            size = grid_size(view.size, cap, factor, is_local)
            imgs.append(view.resize(size, Image.Resampling.LANCZOS))
            grids.append([1, size[1] // model.patch, size[0] // model.patch])
        task = prompt(r["expression"], "fine", 1, 2, NOTE)
        content = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": task}]
        texts.append(
            model.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    tokenizer = model.processor.tokenizer
    side = tokenizer.padding_side
    try:
        tokenizer.padding_side = "left"
        inputs = model.processor(
            text=texts, images=imgs, do_resize=False, padding=True, return_tensors="pt"
        )
    finally:
        tokenizer.padding_side = side
    ids, grid, mask = inputs.input_ids, inputs.image_grid_thw, inputs.attention_mask
    assert grid.tolist() == grids and ids.shape[0] == len(batch)
    assert mask[:, -1].all() and not (mask[:, :-1] > mask[:, 1:]).any()
    counts = []
    for i in range(len(batch)):
        count = audit(
            grid[2 * i : 2 * i + 2], model.merge, ids[i : i + 1], model.image_token, [local, 64]
        )
        prev = False
        runs = []
        for t in ids[i].tolist():
            if t == model.image_token:
                if not prev:
                    runs.append(0)
                runs[-1] += 1
            prev = t == model.image_token
        assert runs == count
        counts.append(count)
    with batch_projection(model.net):
        out = model.net.generate(
            **inputs.to(model.net.device),
            do_sample=False,
            max_new_tokens=CFG["model"]["max_new_tokens"],
            pad_token_id=tokenizer.eos_token_id,
        )
    raw = tokenizer.batch_decode(out[:, ids.shape[1] :].cpu().tolist(), skip_special_tokens=True)
    ms = 1000 * (time.perf_counter() - start) / len(batch)
    answers = []
    for i, r in enumerate(batch):
        sid = r["sample_id"]
        b = OLD[sid]["boxes"][0]
        o = {
            "raw_text": raw[i],
            "total_visual_tokens": sum(counts[i]),
            "visual_tokens_per_image": counts[i],
            "resized_sizes": [v.size for v in imgs[2 * i : 2 * i + 2]],
            "latency_ms": ms,
        }
        answer = make_row(r, b, o, ST[sid]["total_visual_tokens"], local + 128)
        alt, _ = parse(raw[i], frame(r))
        answer["if_full_iou"] = score(alt[0]["bbox"] if alt else None, r["gt_bbox"])
        answers.append(answer)
    return answers


def coarse(model, batch, cap):
    outputs = model.call_batch(
        [(image(r), cap, prompt(r["expression"], "coarse"), False) for r in batch]
    )
    out = []
    for r, s in zip(batch, outputs, strict=True):
        cand, refs = parse(s["raw_text"], frame(r), True)
        box = cand[0]["bbox"] if cand else None
        s.update(
            sample_id=r["sample_id"],
            candidates=cand,
            reference_objects=refs,
            parse_failed=not cand,
            prediction=box,
            iou=score(box, r["gt_bbox"]),
            cap=cap,
            tokens=s["total_visual_tokens"],
            split=r["split"],
        )
        assert s["tokens"] <= cap
        out.append(s)
    return out


def local_from(model, batch, first, bg, local, one_box=False):
    boxes = []
    for r in batch:
        s = first[r["sample_id"]]
        if one_box:
            boxes_1, _ = parse(s["raw"], frame(r))
            s = {"candidates": boxes_1, "reference_objects": [], "parse_failed": not boxes_1}
        boxes.append(box_for(r, s))
    outputs = model.call_batch(
        [
            (image(r).crop(b), local, prompt(r["expression"], "fine"), True)
            for r, b in zip(batch, boxes, strict=True)
        ]
    )
    return [
        make_row(r, b, o, first[r["sample_id"]]["tokens"], bg + local)
        for r, b, o in zip(batch, boxes, outputs, strict=True)
    ]


if __name__ == "__main__":
    prepare()
    model = BatchQwen(CFG)
    for lc, ctrl in [(64, False), (128, False), (64, True)]:
        run_batches(
            ("gray" if ctrl else "dual") + str(lc),
            lambda batch, lc=lc, ctrl=ctrl: dual(model, batch, lc, ctrl),
        )
    hi = run_batches("coarse128", lambda batch: coarse(model, batch, 128))
    for lc in [64, 128]:
        run_batches("high" + str(lc), lambda batch, lc=lc: local_from(model, batch, hi, 128, lc))
    for bg, lc in [(64, 128), (128, 64)]:
        one = read_only(D / f"full{bg}.jsonl")
        run_batches(
            "simple" + str(bg),
            lambda batch, one=one, bg=bg, lc=lc: local_from(model, batch, one, bg, lc, True),
        )
    print("VARIANTS_DONE")
