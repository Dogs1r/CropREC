from statistics import mean
from src.pipeline.geometry import iou, area, intersection


def aggregate(rows):
    if not rows:
        return {"n": 0}
    result = dict(
        n=len(rows),
        acc05=mean(r["iou"] >= 0.5 for r in rows),
        acc075=mean(r["iou"] >= 0.75 for r in rows),
        miou=mean(r["iou"] for r in rows),
        parse_fail_rate=mean(r["parse_failed"] for r in rows),
    )
    for key in [
        "visual_tokens_stage1",
        "visual_tokens_stage2",
        "visual_tokens_total",
        "latency_ms",
    ]:
        result["avg_" + key] = mean(r[key] for r in rows)
    cropped = [r for r in rows if r["crops"]]
    if cropped:
        for key in [
            "stage1_top1_acc05",
            "stage1_recall_at_k",
            "crop_target_coverage",
            "effective_target_tokens",
        ]:
            result[key] = mean(r[key] for r in cropped)
        result["fully_covered"] = mean(
            r["crop_target_coverage"] >= 0.95 for r in cropped
        )
        result["stage1_recall_at_k_iou05"] = mean(
            any(iou(r["gt_bbox"], c["bbox"]) >= 0.5 for c in r["stage1"]["candidates"])
            for r in cropped
        )
        result["crop_exclusion_failure_rate"] = mean(
            r["iou"] < 0.5 and r["crop_target_coverage"] < 0.95 for r in cropped
        )
        result["fully_covered_failure_rate"] = mean(
            r["iou"] < 0.5 and r["crop_target_coverage"] >= 0.95 for r in cropped
        )
    return result


def diagnostics(gt, candidates, crops, counts):
    scores = [iou(gt, c["bbox"]) for c in candidates]
    overlaps = [area(intersection(gt, p["bbox"])) for p in crops]
    # Split crops are concentric (tight crop contained in the context crop).
    return dict(
        stage1_top1_acc05=bool(scores and scores[0] >= 0.5),
        stage1_recall_at_k=max(scores, default=0) >= 0.3,
        crop_target_coverage=max(overlaps) / area(gt),
        effective_target_tokens=sum(
            o / area(p["bbox"]) * n
            for o, p, n in zip(overlaps, crops, counts, strict=True)
        ),
    )


def summary(rows):
    return dict(
        overall=aggregate(rows),
        slices={
            k: aggregate([r for r in rows if r["meta"]["slice"] == k])
            for k in ("detail_heavy", "context_heavy", "both_hard", "other")
        },
    )
