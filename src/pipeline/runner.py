import json
import os
from dataclasses import asdict
from pathlib import Path
from PIL import Image
from src.eval.metrics import diagnostics, summary
from src.pipeline.geometry import iou
from src.selectors.base import SelectorInput
from src.selectors.explicit_rules import RuleSelector
from src.vlm.prompts import parse, prompt


def records(path):
    if not path.exists():
        return {}
    result = {}
    with path.open("rb+") as stream:
        needs_newline = False
        while line := stream.readline():
            start = stream.tell() - len(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Only a final torn write can be safely discarded on resume.
                if stream.read(1):
                    raise ValueError(f"Corrupt JSONL in {path} at byte {start}")
                stream.truncate(start)
                needs_newline = False
                break
            sample_id = row["sample_id"]
            if sample_id in result:
                raise ValueError(f"Duplicate sample {sample_id} in {path}")
            result[sample_id] = row
            needs_newline = not line.endswith(b"\n")
        if needs_newline:
            stream.seek(0, os.SEEK_END)
            stream.write(b"\n")
    return result


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


class Runner:
    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model
        self.out = Path(cfg["project"]["output_dir"])
        self.bg = cfg["budget"]["stage1_global_budget"]
        self.cache_path = self.out / "cache" / f"stage1_bg{self.bg}.jsonl"
        self.cache = records(self.cache_path)

    def run(self, samples, group, name, total, mode="local_only", selector=None):
        if mode not in {"local_only", "global_and_local", "local_and_global"}:
            raise ValueError(f"Unknown stage2 mode {mode}")
        if not name.startswith("single_stage") and total <= self.bg:
            raise ValueError("Two-stage total budget must exceed Stage 1 budget")
        path = self.out / group / f"{name}_{total}_{mode}" / "predictions.jsonl"
        saved = records(path)
        active_selector = selector
        for r in samples:
            sid = r["sample_id"]
            if sid in saved:
                continue
            im = Image.open(r["image_path"]).convert("RGB")
            frame = [0, 0, *im.size]
            gt = r["gt_bbox"]
            stage1 = None
            crops = []
            notes = {}
            if name.startswith("single_stage"):
                final = self.model.call(
                    [im], [total], prompt(r["expression"], "single"), [False]
                )
                prediction, _ = parse(final["raw_text"], frame)
            else:
                stage1 = self.cache.get(sid)
                if stage1 is None:
                    stage1 = self.model.call(
                        [im], [self.bg], prompt(r["expression"], "coarse"), [False]
                    )
                    c, refs = parse(stage1["raw_text"], frame, True)
                    stage1.update(
                        sample_id=sid,
                        split=r["split"],
                        candidates=c,
                        reference_objects=refs,
                        parse_failed=not c,
                    )
                    append(self.cache_path, stage1)
                    self.cache[sid] = stage1
                has_global = mode in {"global_and_local", "local_and_global"}
                # Reserve at least half the residual for local views at small budgets.
                repeat = min(self.bg, (total - self.bg) // 2) if has_global else 0
                extra = {
                    "has_relation": r["meta"]["has_relation"],
                    "image_path": r["image_path"],
                    "stage1": stage1,
                }
                if name == "oracle_gt_crop":
                    extra["gt_bbox"] = gt
                inp = SelectorInput(
                    sid,
                    im.size,
                    r["expression"],
                    stage1["candidates"] or [{"bbox": frame}],
                    stage1["reference_objects"],
                    total - self.bg - repeat,
                    extra,
                )
                sel = active_selector or RuleSelector(name, self.cfg)
                crops = [asdict(p) for p in sel.select(inp)]
                if (
                    not crops
                    or sum(p["token_budget"] for p in crops) > inp.budget_local
                ):
                    raise ValueError("Selector exceeded its local budget")
                crop_images = [im.crop(p["bbox"]) for p in crops]
                crop_budgets = [p["token_budget"] for p in crops]
                if mode == "global_and_local":
                    images = [im] + crop_images
                    budgets = [repeat] + crop_budgets
                    local_flags = [False] + [True] * len(crops)
                    target_frame = 2
                    view_note = None
                elif mode == "local_and_global":
                    images = crop_images + [im]
                    budgets = crop_budgets + [repeat]
                    local_flags = [True] * len(crops) + [False]
                    target_frame = 1
                    view_note = (
                        "Image 1 is the zoomed-in local crop containing the target; "
                        "the last image is the full scene for spatial context. "
                        "Return coordinates ONLY in image 1 (the zoomed-in local crop)."
                    )
                else:
                    images = crop_images
                    budgets = crop_budgets
                    local_flags = [True] * len(crops)
                    target_frame = 1
                    view_note = (
                        "Image 1 is the primary zoomed-in target crop; additional images show wider context. "
                        "Return coordinates ONLY in image 1."
                        if len(images) > 1
                        else None
                    )
                final = self.model.call(
                    images,
                    budgets,
                    prompt(r["expression"], "fine", target_frame, len(images), view_note),
                    local_flags,
                )
                prediction, _ = parse(final["raw_text"], crops[0]["bbox"])
                local_counts = (
                    final["visual_tokens_per_image"][1:]
                    if mode == "global_and_local"
                    else final["visual_tokens_per_image"][: len(crops)]
                )
                notes = diagnostics(
                    gt,
                    stage1["candidates"],
                    crops,
                    local_counts,
                )
            box = prediction[0]["bbox"] if prediction else None
            bg = stage1["total_visual_tokens"] if stage1 else 0
            row = dict(
                **r,
                method=name,
                budget=total,
                mode=mode,
                stage1=stage1,
                crops=crops,
                final=final,
                prediction=box,
                iou=iou(box, gt) if box else 0,
                parse_failed=not prediction or bool(stage1 and stage1["parse_failed"]),
                visual_tokens_stage1=bg,
                visual_tokens_stage2=final["total_visual_tokens"],
                visual_tokens_total=bg + final["total_visual_tokens"],
                latency_ms=final["latency_ms"]
                + (stage1["latency_ms"] if stage1 else 0),
                **notes,
            )
            append(path, row)
            saved[sid] = row
        result = summary([saved[r["sample_id"]] for r in samples])
        path.with_name("summary.json").write_text(json.dumps(result, indent=2))
        return result["overall"]
