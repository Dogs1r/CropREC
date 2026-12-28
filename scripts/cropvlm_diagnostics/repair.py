"""Post-hoc diagnostic, not a deployable rule. Keep size, minimize target truncation."""

from diagnose import (
    CFG,
    OLD,
    ST,
    BatchQwen,
    image,
    make_row,
    prepare,
    prompt,
    run_batches,
)

from src.pipeline.geometry import area, intersection


def move(r, b):
    # Per axis, every position between aligning left edges and aligning right edges
    # maximizes intersection. Project current start onto that feasible interval.
    a = []
    for j, M in enumerate((r["width"], r["height"])):
        length = b[j + 2] - b[j]
        lo, hi = sorted((r["gt_bbox"][j], r["gt_bbox"][j + 2] - length))
        start = max(0, min(M - length, max(lo, min(hi, b[j]))))
        a.append((start, start + length))
    ans = [a[0][0], a[1][0], a[0][1], a[1][1]]
    gt = r["gt_bbox"]
    assert area(ans) == area(b) and area(intersection(ans, gt)) == min(
        b[2] - b[0], gt[2] - gt[0]
    ) * min(b[3] - b[1], gt[3] - gt[1])
    return ans


def predict(batch):
    boxes = [move(r, OLD[r["sample_id"]]["boxes"][0]) for r in batch]
    out = model.call_batch(
        [
            (image(r).crop(b), 128, prompt(r["expression"], "fine"), True)
            for r, b in zip(batch, boxes, strict=True)
        ]
    )
    answers = [
        make_row(r, b, o, ST[r["sample_id"]]["total_visual_tokens"], 192)
        for r, b, o in zip(batch, boxes, out, strict=True)
    ]
    for a in answers:
        orig = OLD[a["sample_id"]]
        assert a["tokens"] == orig["tokens"][0]
    return answers


if __name__ == "__main__":
    prepare()
    model = BatchQwen(CFG)
    run_batches("repair128", predict)
    print("REPAIR_DONE")
