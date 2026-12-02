import json
import re
from src.pipeline.geometry import project

COORDS = "Use integer [x1,y1,x2,y2] normalized to 0..1000. Return JSON only."
COARSE = (
    'Locate the requested target object. Return a JSON object with top-level keys '
    '"candidates" (1 to 3 plausible target boxes, highest confidence first) and '
    '"reference_objects" (0 to 2 landmark boxes useful for spatial disambiguation). '
    'Do not nest reference_objects inside candidates. '
    'Format: {"candidates":[{"bbox_2d":[x1,y1,x2,y2],"score":0.9}],"reference_objects":[{"bbox_2d":[x1,y1,x2,y2],"label":"name"}]}. '
)
FINE = 'Locate the requested object. Return {"bbox_2d":[x1,y1,x2,y2]}. '


def prompt(expression, stage, frame=1, images=1, view_note=None):
    task = COARSE if stage == "coarse" else FINE
    if images > 1:
        if view_note:
            task += f"{view_note} "
        else:
            task += f"Use all views for context. Return coordinates only in image {frame} (the target crop). "
    return f"{task}{COORDS}\nRequest: {expression}"


def _valid_box(b):
    return (
        isinstance(b, list)
        and len(b) == 4
        and all(type(n) in (float, int) and 0 <= n <= 1000 for n in b)
        and b[0] < b[2]
        and b[1] < b[3]
    )


def _extract_regex_boxes(text, frame):
    found = []
    seen = set()
    pattern = re.compile(
        r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
    )
    for m in pattern.finditer(text):
        nums = [float(x) if "." in x else int(x) for x in m.groups()]
        if not _valid_box(nums):
            continue
        key = tuple(nums)
        if key in seen:
            continue
        seen.add(key)
        found.append(dict(bbox=project(nums, frame), normalized=nums, score=None, label=None))
    return found


def parse(raw, frame, coarse=False):
    decoder = json.JSONDecoder()
    value = None
    for match in re.finditer(r"[\[{]", raw):
        try:
            value, _ = decoder.raw_decode(raw[match.start() :])
            break
        except ValueError:
            continue

    def make_box(item):
        b = item.get("bbox_2d") if isinstance(item, dict) else item
        if not _valid_box(b):
            return None
        return dict(
            bbox=project(b, frame),
            normalized=b,
            score=item.get("score") if isinstance(item, dict) else None,
            label=item.get("label") if isinstance(item, dict) else None,
        )

    def collect(items):
        found = []
        nested_refs = []
        seen = set()
        for item in items if isinstance(items, list) else []:
            entry = make_box(item)
            if entry is not None:
                key = tuple(entry["normalized"])
                if key not in seen:
                    seen.add(key)
                    found.append(entry)
            if isinstance(item, dict) and isinstance(item.get("reference_objects"), list):
                for ref_item in item["reference_objects"]:
                    ref_entry = make_box(ref_item)
                    if ref_entry is not None:
                        nested_refs.append(ref_entry)
        return found, nested_refs

    refs = []
    detected = []
    if isinstance(value, dict) and "candidates" in value:
        detected, nested_refs = collect(value["candidates"])
        top_refs, _ = collect(value.get("reference_objects", []))
        refs = top_refs + nested_refs
    elif value is not None:
        items = value if isinstance(value, list) else [value]
        detected, nested_refs = collect(items)
        if not detected and isinstance(value, list):
            detected, nested_refs = collect([value])
        refs = nested_refs

    # Fallback for truncated JSON (e.g., max_new_tokens cut off inside reference_objects)
    if coarse and '"reference_objects"' in raw and not refs:
        parts = raw.split('"reference_objects"', 1)
        if not detected:
            detected = _extract_regex_boxes(parts[0], frame)
        refs = _extract_regex_boxes(parts[1], frame)
    elif not detected and '"bbox_2d"' in raw:
        detected = _extract_regex_boxes(raw, frame)

    # Deduplicate reference objects while preserving order
    dedup_refs = []
    seen_refs = set()
    for r in refs:
        key = tuple(r["normalized"])
        if key not in seen_refs:
            seen_refs.add(key)
            dedup_refs.append(r)

    return detected[: 3 if coarse else 1], dedup_refs
