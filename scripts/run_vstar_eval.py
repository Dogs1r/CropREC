"""Unified V* Guided Visual Search evaluation runner for CropREC.

Runs matched same-session baselines (single_same, fixed_1.8) alongside V* variants:
  - Search-First dynamic routing: vstar_selective (0+B single-forward), vstar_cascade (0+B / on-demand 64+(B-64))
  - 64 + (B-64) Runner-compatible variants: vstar_vwm_fusion, vstar_gist_single, vstar_pure_search,
    vstar_no_decomp, vstar_gist_vwm
  - 0 + B Pure V* variant: vstar_direct (zero Qwen Stage-1 tokens; full budget B to VWM)

Reproducibility & diagnostic guarantees:
  - Full provenance binding: manifest_hash, batch_size, code_hash, variant_cfg, git_commit, gpu_name
  - Separate dirs for --coverage-only and --exp-tag; optional --stage1-tag isolation
  - Runs prepare() inside a temp dir and persists ONLY split manifests (never leaves data_check GT images in output_dir)
  - Full P0 + P1 intermediate telemetry embedded in each JSONL row for offline threshold sweeps & error taxonomy
  - Optional --local-staging-dir avoids Google Drive FUSE fsync stalls while treating Drive as canonical on resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.roborefit import prepare
from src.pipeline.cropvlm import (
    chunks,
    coarse_batch,
    coarse_input,
    digest,
    fine_outputs,
    guard_cache,
    image as load_rgb,
    load_config,
    score,
)
from src.pipeline.geometry import area, intersection
from src.pipeline.runner import append, records
from src.selectors.base import SelectorInput
from src.selectors.explicit_rules import FixedScaleSelector
from src.selectors.vstar_search import SigLIPCueScorer, build_vstar_selector
from src.vlm.prompts import parse, prompt
from src.vlm.qwen_batch import BatchQwen, batch_projection

DEFAULT_METHODS = (
    "single_same",
    "fixed_1.8",
    "vstar_selective",
    "vstar_cascade",
    "vstar_vwm_fusion",
    "vstar_direct",
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def _gpu_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "apple_mps"
    return "cpu"


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _guard_file_spec(spec_path: Path, data_path: Path, spec: dict[str, Any]) -> None:
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    if spec_path.exists():
        existing = json.loads(spec_path.read_text())
        if existing != spec:
            diff_keys = sorted(k for k in set(existing) | set(spec) if existing.get(k) != spec.get(k))
            details = "; ".join(
                f"{k}: existing={existing.get(k)!r} vs current={spec.get(k)!r}" for k in diff_keys
            )
            raise ValueError(
                f"Provenance mismatch in {spec_path} ({details}). "
                "Use a new --exp-tag (or --stage1-tag) or clean stale predictions before re-running."
            )
    elif data_path.exists() and data_path.stat().st_size > 0:
        raise ValueError(f"Missing provenance {spec_path} for existing {data_path}.")
    else:
        spec_path.write_text(json.dumps(spec, indent=2, allow_nan=False))


def _shared_config_invariants(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": cfg["project"]["seed"],
        "model_id": cfg["model"]["model_id"],
        "model_revision": cfg["model"].get("revision"),
        "dtype": cfg["model"]["dtype"],
        "enable_thinking": cfg["model"]["enable_thinking"],
        "max_new_tokens": cfg["model"]["max_new_tokens"],
        "dataset_source": cfg["dataset"]["source"],
        "dataset_revision": cfg["dataset"].get("revision"),
        "stage1_global_budget": cfg["budget"]["stage1_global_budget"],
        "min_crop_side_px": cfg["budget"]["min_crop_side_px"],
        "allow_upscale_global": cfg["budget"].get("allow_upscale_global", True),
        "allow_upscale_crop": cfg["budget"].get("allow_upscale_crop", True),
    }


def _primary_coverage(crops: list[dict[str, Any]], gt_box: list[float]) -> float:
    """Coverage strictly on crops[0] (the coordinate frame where Qwen predicts)."""
    if not crops:
        return 0.0
    return area(intersection(gt_box, crops[0]["bbox"])) / max(1e-12, area(gt_box))


def _any_crop_coverage(crops: list[dict[str, Any]], gt_box: list[float]) -> float:
    if not crops:
        return 0.0
    return max(area(intersection(gt_box, c["bbox"])) for c in crops) / max(1e-12, area(gt_box))


def _exact_union_area(boxes: list[list[float]]) -> float:
    """Exact pixel union area of rectangles (A1 + A2 - A_inter for 2 boxes; exact sweep for N)."""
    if not boxes:
        return 0.0
    if len(boxes) == 1:
        return float(area(boxes[0]))
    if len(boxes) == 2:
        return float(area(boxes[0]) + area(boxes[1]) - area(intersection(boxes[0], boxes[1])))
    xs = sorted({b[0] for b in boxes} | {b[2] for b in boxes})
    total = 0.0
    for x0, x1 in zip(xs, xs[1:]):
        if x1 <= x0:
            continue
        intervals = sorted((b[1], b[3]) for b in boxes if b[0] <= x0 and b[2] >= x1 and b[3] > b[1])
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        covered_y = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += (x1 - x0) * covered_y
    return total


def _crop_area_stats(crops: list[dict[str, Any]], width: int, height: int) -> dict[str, float | None]:
    img_area = max(1.0, float(width * height))
    if not crops:
        return {
            "crop_area_ratio": 1.0,
            "context_crop_area_ratio": None,
            "union_crop_area_ratio": 1.0,
        }
    primary = area(crops[0]["bbox"]) / img_area
    ctx = area(crops[1]["bbox"]) / img_area if len(crops) > 1 else None
    union_r = _exact_union_area([c["bbox"] for c in crops]) / img_area
    return {
        "crop_area_ratio": primary,
        "context_crop_area_ratio": ctx,
        "union_crop_area_ratio": union_r,
    }


def _vwm_telemetry(vwm: Any, fallback_ms: float) -> dict[str, Any]:
    if vwm is None:
        return {
            "search_ms": fallback_ms,
            "search_steps": 0,
            "siglip_views": 0,
            "kept_stage1": False,
            "jumped_from_stage1": False,
            "fusion_used": False,
            "last_margin": None,
            "search_confidence": None,
            "escalated": False,
            "used_context_fallback": False,
            "early_stop_reason": "none",
            "cues": None,
            "target_box": None,
            "best_search_box": None,
            "best_search_score": None,
            "semantic_score": None,
            "context_bonus": None,
            "peak_z": None,
            "stage1_eval_score": None,
            "stage1_matched_sem": None,
            "search_matched_sem": None,
            "score_margin": None,
            "matched_sem_margin": None,
            "landmark_box": None,
            "landmark_score": None,
            "landmark_z": None,
            "search_path_boxes": [],
            "step_traces": [],
        }
    return {
        "search_ms": vwm.search_ms,
        "search_steps": vwm.search_steps,
        "siglip_views": vwm.siglip_views,
        "kept_stage1": vwm.kept_stage1,
        "jumped_from_stage1": vwm.jumped_from_stage1,
        "fusion_used": vwm.fusion_used,
        "last_margin": vwm.last_margin,
        "search_confidence": vwm.search_confidence,
        "escalated": vwm.escalated,
        "used_context_fallback": vwm.used_context_fallback,
        "early_stop_reason": vwm.early_stop_reason,
        "cues": asdict(vwm.cues),
        "target_box": vwm.target_box,
        "best_search_box": vwm.best_search_box,
        "best_search_score": vwm.best_search_score,
        "semantic_score": vwm.semantic_score,
        "context_bonus": vwm.context_bonus,
        "peak_z": vwm.peak_z,
        "stage1_eval_score": vwm.stage1_eval_score,
        "stage1_matched_sem": vwm.stage1_matched_sem,
        "search_matched_sem": vwm.search_matched_sem,
        "score_margin": vwm.score_margin,
        "matched_sem_margin": vwm.matched_sem_margin,
        "landmark_box": vwm.landmark_box,
        "landmark_score": vwm.landmark_score,
        "landmark_z": vwm.landmark_z,
        "search_path_boxes": vwm.search_path_boxes,
        "step_traces": vwm.step_traces,
    }


def _ensure_manifests_and_images(
    cfg: dict[str, Any], split: str
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, set[str]], str]:
    """Ensure split manifests & local SSD images exist without leaving GT data_check images in output_dir."""
    out = Path(cfg["project"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    split_path = out / f"test_{split}.json"

    if not split_path.exists():
        print(f"[prep] Manifest {split_path} not found; preparing cleanly in temp dir...", flush=True)
        with tempfile.TemporaryDirectory() as tmp_out:
            tmp_cfg = json.loads(json.dumps(cfg))
            tmp_cfg["project"]["output_dir"] = tmp_out
            prepare(tmp_cfg)
            for name in ("test_train.json", "test_val.json", "test_sanity.json", "test_eval.json"):
                src = Path(tmp_out) / name
                dst = out / name
                if src.exists() and not dst.exists():
                    _atomic_copy(src, dst)

    rows = json.loads(split_path.read_text())
    if any(not Path(r["image_path"]).exists() for r in rows):
        print(
            "[prep] Local RoboRefIt images missing (e.g. fresh Colab runtime); "
            "re-extracting images to local SSD without modifying Drive manifests...",
            flush=True,
        )
        with tempfile.TemporaryDirectory() as tmp_out:
            tmp_cfg = json.loads(json.dumps(cfg))
            tmp_cfg["project"]["output_dir"] = tmp_out
            prepare(tmp_cfg)

    hash_cache: dict[str, str] = {}

    def get_hash(row: dict[str, Any]) -> str:
        sid = row["sample_id"]
        if sid not in hash_cache:
            hash_cache[sid] = _file_sha256(Path(row["image_path"]))
        return hash_cache[sid]

    # Bind full manifest contents (ID, image hash, expression, gt_bbox) into provenance
    manifest_records = [
        (r["sample_id"], get_hash(r), r["expression"], r["gt_bbox"]) for r in rows
    ]
    manifest_hash = digest(manifest_records)

    seen: dict[str, set[str]] = {"train": set(), "val": set()}
    for dev_split in ("train", "val"):
        dev_path = out / f"test_{dev_split}.json"
        if dev_path.exists():
            seen[dev_split] = {get_hash(r) for r in json.loads(dev_path.read_text())}
    return rows, hash_cache, seen, manifest_hash


class _StagedWriter:
    """Writes JSONL records to fast local SSD (if staging enabled) and syncs atomically to Drive."""

    def __init__(self, drive_path: Path, staging_path: Path | None):
        self.drive_path = drive_path
        self.staging_path = staging_path
        self.active_path = staging_path if staging_path is not None else drive_path
        self.drive_path.parent.mkdir(parents=True, exist_ok=True)
        if self.staging_path is not None:
            self.staging_path.parent.mkdir(parents=True, exist_ok=True)
            if self.drive_path.exists():
                shutil.copy2(self.drive_path, self.staging_path)
            elif self.staging_path.exists():
                self.staging_path.unlink()

    def load_saved(self) -> dict[str, dict[str, Any]]:
        return records(self.active_path)

    def append_row(self, row: dict[str, Any]) -> None:
        append(self.active_path, row)

    def sync_to_drive(self) -> None:
        if self.staging_path is not None and self.staging_path.exists():
            _atomic_copy(self.staging_path, self.drive_path)


def _load_or_run_stage1(
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    manifest_hash: str,
    model: BatchQwen | None,
    cache_path: Path,
    staging_cache_path: Path | None,
    batch_size: int,
    coverage_only: bool,
) -> dict[str, dict[str, Any]]:
    stage1_code_hash = digest(
        [
            _file_sha256(REPO_ROOT / "src/vlm/qwen_batch.py"),
            _file_sha256(REPO_ROOT / "src/vlm/prompts.py"),
        ]
    )
    stage1_spec = {
        "invariants": _shared_config_invariants(cfg),
        "manifest_hash": manifest_hash,
        "batch_size": batch_size,
        "stage1_code_hash": stage1_code_hash,
        "patch_projection": "stock" if os.getenv("CROPREC_STOCK_CONV") == "1" else "linear",
    }
    spec_path = cache_path.with_suffix(".spec.json")
    readonly_bs_mismatch = False
    cached_bs = batch_size
    if spec_path.exists():
        existing = json.loads(spec_path.read_text())
        core_keys = ("invariants", "manifest_hash", "stage1_code_hash", "patch_projection")
        if all(existing.get(k) == stage1_spec.get(k) for k in core_keys) and existing.get("batch_size") != batch_size:
            readonly_bs_mismatch = True
            cached_bs = existing.get("batch_size")
        else:
            _guard_file_spec(spec_path, cache_path, stage1_spec)
    else:
        _guard_file_spec(spec_path, cache_path, stage1_spec)

    writer = _StagedWriter(cache_path, staging_cache_path)
    stages = writer.load_saved()
    missing = [r for r in rows if r["sample_id"] not in stages]
    if missing:
        if readonly_bs_mismatch:
            _guard_file_spec(spec_path, cache_path, stage1_spec)
        if coverage_only:
            raise ValueError(
                f"--coverage-only requires existing Stage-1 cache at {cache_path} "
                f"(found {len(stages)}/{len(rows)}). Run Stage 1 on GPU first, or run "
                "--methods vstar_pure_search vstar_direct."
            )
        assert model is not None
        print(f"[stage1] Computing Stage-1 coarse cache for {len(missing)}/{len(rows)} samples...", flush=True)
        for batch in chunks(missing, batch_size):
            t0 = time.perf_counter()
            for item in coarse_batch(batch, cfg, model):
                writer.append_row(item)
                stages[item["sample_id"]] = item
            writer.sync_to_drive()
            print(
                f"[stage1] {len(stages)}/{len(rows)} cached ({time.perf_counter() - t0:.1f}s/batch)",
                flush=True,
            )
    else:
        bs_note = f" (cached at batch_size={cached_bs}, current batch_size={batch_size})" if readonly_bs_mismatch else ""
        print(f"[stage1] Reusing {len(stages)} cached Stage-1 records from {cache_path}{bs_note}", flush=True)
    return stages


def _run_single_same(
    rows: list[dict[str, Any]],
    method_spec: dict[str, Any],
    hash_cache: dict[str, str],
    seen: dict[str, set[str]],
    cfg: dict[str, Any],
    model: BatchQwen,
    dest: Path,
    staging_dest: Path | None,
    budget: int,
    batch_size: int,
) -> None:
    drive_path = dest / "single_same.jsonl"
    _guard_file_spec(dest / "single_same.spec.json", drive_path, method_spec)
    writer = _StagedWriter(drive_path, (staging_dest / "single_same.jsonl") if staging_dest else None)
    saved = writer.load_saved()
    pending = [r for r in rows if r["sample_id"] not in saved]
    if not pending:
        print(f"[single_same b={budget}] Already complete ({len(saved)}/{len(rows)})", flush=True)
        return
    print(f"[single_same b={budget}] Running {len(pending)}/{len(rows)}...", flush=True)
    for batch in chunks(pending, batch_size):
        images = [load_rgb(r) for r in batch]
        jobs = [(im, budget, prompt(r["expression"], "single"), False) for r, im in zip(batch, images, strict=True)]
        outputs = model.call_batch(jobs)
        for r, out in zip(batch, outputs, strict=True):
            frame = [0, 0, r["width"], r["height"]]
            pred, _ = parse(out["raw_text"], frame)
            box = pred[0]["bbox"] if pred else None
            if out["total_visual_tokens"] > budget:
                raise ValueError(f"Budget exceeded: {out['total_visual_tokens']} > {budget}")
            h = hash_cache[r["sample_id"]]
            rec = {
                "sample_id": r["sample_id"],
                "image_path": r["image_path"],
                "method": "single_same",
                "budget": budget,
                "slice": r["meta"]["slice"],
                "has_relation": r["meta"]["has_relation"],
                "image_hash": h,
                "seen_train": h in seen["train"],
                "seen_val": h in seen["val"],
                "gt_bbox": r["gt_bbox"],
                "prediction": box,
                "iou": score(box, r["gt_bbox"]),
                "parse_failed": box is None,
                "visual_tokens_stage1": 0,
                "visual_tokens_stage2": out["total_visual_tokens"],
                "visual_tokens_total": out["total_visual_tokens"],
                "stage2_raw_text": out["raw_text"],
                "stage2_resized_sizes": out["resized_sizes"],
                "stage2_visual_tokens_per_image": out["visual_tokens_per_image"],
                "latency_ms": out["latency_ms"],
                "latency_mode": "batched_amortized",
                "crops": [],
                **_crop_area_stats([], r["width"], r["height"]),
                "crop_target_coverage": 1.0,
                "any_crop_coverage": 1.0,
                "stage1_top1_iou": None,
                **_vwm_telemetry(None, 0.0),
            }
            writer.append_row(rec)
            saved[r["sample_id"]] = rec
        writer.sync_to_drive()
        print(f"[single_same b={budget}] {len(saved)}/{len(rows)}", flush=True)


def _run_two_stage_single_view(
    method: str,
    selector: Any,
    method_spec: dict[str, Any],
    rows: list[dict[str, Any]],
    stages: dict[str, dict[str, Any]] | None,
    hash_cache: dict[str, str],
    seen: dict[str, set[str]],
    cfg: dict[str, Any],
    model: BatchQwen | None,
    dest: Path,
    staging_dest: Path | None,
    budget: int,
    batch_size: int,
    zero_stage1: bool = False,
    coverage_only: bool = False,
) -> None:
    drive_path = dest / f"{method}.jsonl"
    _guard_file_spec(dest / f"{method}.spec.json", drive_path, method_spec)
    writer = _StagedWriter(drive_path, (staging_dest / f"{method}.jsonl") if staging_dest else None)
    saved = writer.load_saved()
    pending = [r for r in rows if r["sample_id"] not in saved]
    if not pending:
        print(f"[{method} b={budget}] Already complete ({len(saved)}/{len(rows)})", flush=True)
        return
    bg = 0 if zero_stage1 else int(cfg["budget"]["stage1_global_budget"])
    local_budget = budget - bg
    if local_budget <= 0:
        raise ValueError(f"Non-positive local budget for {method} at budget={budget}")
    print(f"[{method} b={budget}] Running {len(pending)}/{len(rows)} (bg={bg}, local={local_budget})...", flush=True)

    for batch in chunks(pending, batch_size):
        t_batch = time.perf_counter()
        images = [load_rgb(r) for r in batch]
        proposals_list = []
        vwm_meta = []
        s1_list = []
        for r, im in zip(batch, images, strict=True):
            frame = [0, 0, r["width"], r["height"]]
            if zero_stage1 or stages is None:
                s1 = None
                inp = SelectorInput(
                    r["sample_id"],
                    (r["width"], r["height"]),
                    r["expression"],
                    [{"bbox": frame}],
                    [],
                    local_budget,
                    {"has_relation": r["meta"]["has_relation"], "image_path": r["image_path"], "image": im},
                )
            else:
                s1 = stages[r["sample_id"]]
                inp = coarse_input(r, s1, local_budget)
                inp.extra["image"] = im

            t_sel = time.perf_counter()
            props = selector.select(inp)
            sel_ms = 1000.0 * (time.perf_counter() - t_sel)
            if len(props) != 1 or sum(p.token_budget for p in props) > local_budget:
                raise ValueError(f"Invalid single-view proposals from {method}: {props}")
            proposals_list.append(props)
            s1_list.append(s1)
            vwm_meta.append(_vwm_telemetry(getattr(selector, "last_vwm", None), sel_ms))

        if coverage_only:
            outputs = [None] * len(batch)
        else:
            assert model is not None
            if zero_stage1:
                jobs = []
                for r, im, props in zip(batch, images, proposals_list, strict=True):
                    frame = [0, 0, r["width"], r["height"]]
                    is_full = props[0].bbox == frame
                    view_img = im if is_full else im.crop(tuple(props[0].bbox))
                    jobs.append(
                        (
                            view_img,
                            local_budget,
                            prompt(r["expression"], "single" if is_full else "fine"),
                            not is_full,
                        )
                    )
                raw_outs = model.call_batch(jobs)
                outputs = []
                for props, out in zip(proposals_list, raw_outs, strict=True):
                    pred, _ = parse(out["raw_text"], props[0].bbox)
                    out["prediction"] = pred[0]["bbox"] if pred else None
                    outputs.append(out)
            else:
                boxes_nested = [[props[0].bbox] for props in proposals_list]
                nested = fine_outputs(batch, boxes_nested, cfg, model, budget, batch_size)
                outputs = [x[0] for x in nested]

        for r, s1, props, meta, out in zip(batch, s1_list, proposals_list, vwm_meta, outputs, strict=True):
            crops_dict = [asdict(p) for p in props]
            primary_cov = _primary_coverage(crops_dict, r["gt_bbox"])
            area_stats = _crop_area_stats(crops_dict, r["width"], r["height"])
            s1_tokens = 0 if s1 is None else int(s1["total_visual_tokens"])
            s1_iou = (
                score(s1["candidates"][0]["bbox"], r["gt_bbox"])
                if (s1 is not None and s1.get("candidates"))
                else None
            )
            if coverage_only:
                pred_box, pred_iou, s2_tokens, s2_ms, parse_failed = None, 0.0, 0, 0.0, False
                s2_raw, s2_sizes, s2_toks_per_img = None, None, None
            else:
                assert out is not None
                pred_box = out["prediction"]
                pred_iou = score(pred_box, r["gt_bbox"])
                s2_tokens = int(out["total_visual_tokens"])
                s2_ms = float(out["latency_ms"])
                s2_raw = out["raw_text"]
                s2_sizes = out["resized_sizes"]
                s2_toks_per_img = out["visual_tokens_per_image"]
                parse_failed = pred_box is None or bool(s1 and s1.get("parse_failed"))
                if s1_tokens + s2_tokens > budget:
                    raise ValueError(f"Budget exceeded for {method}: {s1_tokens + s2_tokens} > {budget}")
            h = hash_cache[r["sample_id"]]
            rec = {
                "sample_id": r["sample_id"],
                "image_path": r["image_path"],
                "method": method,
                "budget": budget,
                "slice": r["meta"]["slice"],
                "has_relation": r["meta"]["has_relation"],
                "image_hash": h,
                "seen_train": h in seen["train"],
                "seen_val": h in seen["val"],
                "gt_bbox": r["gt_bbox"],
                "stage1_top1_box": s1["candidates"][0]["bbox"] if (s1 and s1.get("candidates")) else None,
                "stage1_top1_iou": s1_iou,
                "crops": crops_dict,
                **area_stats,
                "crop_target_coverage": primary_cov,
                "any_crop_coverage": primary_cov,
                "prediction": pred_box,
                "iou": pred_iou,
                "parse_failed": parse_failed,
                "visual_tokens_stage1": s1_tokens,
                "visual_tokens_stage2": s2_tokens,
                "visual_tokens_total": s1_tokens + s2_tokens,
                "stage2_raw_text": s2_raw,
                "stage2_resized_sizes": s2_sizes,
                "stage2_visual_tokens_per_image": s2_toks_per_img,
                "latency_ms": s2_ms + (float(s1["latency_ms"]) if s1 else 0.0),
                "latency_mode": "coverage_only" if coverage_only else "batched_amortized",
                **meta,
            }
            writer.append_row(rec)
            saved[r["sample_id"]] = rec
        writer.sync_to_drive()
        print(
            f"[{method} b={budget}] {len(saved)}/{len(rows)} ({time.perf_counter() - t_batch:.1f}s/batch)",
            flush=True,
        )


def _run_two_stage_multi_view(
    method: str,
    selector: Any,
    method_spec: dict[str, Any],
    rows: list[dict[str, Any]],
    stages: dict[str, dict[str, Any]],
    hash_cache: dict[str, str],
    seen: dict[str, set[str]],
    cfg: dict[str, Any],
    model: BatchQwen | None,
    dest: Path,
    staging_dest: Path | None,
    budget: int,
    coverage_only: bool = False,
) -> None:
    """Run multi-crop VWM ablation via Qwen.call() with batch_projection speedup & strict audit."""
    drive_path = dest / f"{method}.jsonl"
    _guard_file_spec(dest / f"{method}.spec.json", drive_path, method_spec)
    writer = _StagedWriter(drive_path, (staging_dest / f"{method}.jsonl") if staging_dest else None)
    saved = writer.load_saved()
    pending = [r for r in rows if r["sample_id"] not in saved]
    if not pending:
        print(f"[{method} b={budget}] Already complete ({len(saved)}/{len(rows)})", flush=True)
        return
    bg = int(cfg["budget"]["stage1_global_budget"])
    local_budget = budget - bg
    print(f"[{method} b={budget}] Running {len(pending)}/{len(rows)} multi-view VWM...", flush=True)
    view_note = (
        "Image 1 is the primary zoomed-in target crop; additional images show wider context. "
        "Return coordinates ONLY in image 1."
    )
    t0 = time.perf_counter()
    for idx, r in enumerate(pending, start=1):
        im = load_rgb(r)
        s1 = stages[r["sample_id"]]
        inp = coarse_input(r, s1, local_budget)
        inp.extra["image"] = im
        t_sel = time.perf_counter()
        props = selector.select(inp)
        sel_ms = 1000.0 * (time.perf_counter() - t_sel)
        if not props or sum(p.token_budget for p in props) > local_budget:
            raise ValueError(f"Invalid VWM proposals: {props}")
        crops_dict = [asdict(p) for p in props]
        primary_cov = _primary_coverage(crops_dict, r["gt_bbox"])
        any_cov = _any_crop_coverage(crops_dict, r["gt_bbox"])
        area_stats = _crop_area_stats(crops_dict, r["width"], r["height"])
        s1_tokens = int(s1["total_visual_tokens"])
        s1_iou = score(s1["candidates"][0]["bbox"], r["gt_bbox"]) if s1.get("candidates") else None

        if coverage_only:
            pred_box, pred_iou, s2_tokens, s2_ms, parse_failed = None, 0.0, 0, 0.0, False
            s2_raw, s2_sizes, s2_toks_per_img = None, None, None
        else:
            assert model is not None
            crop_imgs = [im.crop(tuple(p.bbox)) for p in props]
            crop_budgets = [p.token_budget for p in props]
            with batch_projection(model.net):
                out = model.call(
                    crop_imgs,
                    crop_budgets,
                    prompt(r["expression"], "fine", 1, len(crop_imgs), view_note),
                    [True] * len(crop_imgs),
                )
            pred, _ = parse(out["raw_text"], props[0].bbox)
            pred_box = pred[0]["bbox"] if pred else None
            pred_iou = score(pred_box, r["gt_bbox"])
            s2_tokens = int(out["total_visual_tokens"])
            s2_ms = float(out["latency_ms"])
            s2_raw = out["raw_text"]
            s2_sizes = out["resized_sizes"]
            s2_toks_per_img = out["visual_tokens_per_image"]
            parse_failed = pred_box is None or bool(s1.get("parse_failed"))
            if s1_tokens + s2_tokens > budget:
                raise ValueError(f"Budget exceeded for {method}: {s1_tokens + s2_tokens} > {budget}")

        h = hash_cache[r["sample_id"]]
        rec = {
            "sample_id": r["sample_id"],
            "image_path": r["image_path"],
            "method": method,
            "budget": budget,
            "slice": r["meta"]["slice"],
            "has_relation": r["meta"]["has_relation"],
            "image_hash": h,
            "seen_train": h in seen["train"],
            "seen_val": h in seen["val"],
            "gt_bbox": r["gt_bbox"],
            "stage1_top1_box": s1["candidates"][0]["bbox"] if s1.get("candidates") else None,
            "stage1_top1_iou": s1_iou,
            "crops": crops_dict,
            **area_stats,
            "crop_target_coverage": primary_cov,
            "any_crop_coverage": any_cov,
            "prediction": pred_box,
            "iou": pred_iou,
            "parse_failed": parse_failed,
            "visual_tokens_stage1": s1_tokens,
            "visual_tokens_stage2": s2_tokens,
            "visual_tokens_total": s1_tokens + s2_tokens,
            "stage2_raw_text": s2_raw,
            "stage2_resized_sizes": s2_sizes,
            "stage2_visual_tokens_per_image": s2_toks_per_img,
            "latency_ms": s2_ms + float(s1["latency_ms"]),
            "latency_mode": "coverage_only" if coverage_only else "serial_s2_plus_amortized_s1",
            **_vwm_telemetry(getattr(selector, "last_vwm", None), sel_ms),
        }
        writer.append_row(rec)
        saved[r["sample_id"]] = rec
        if idx % 20 == 0 or idx == len(pending):
            writer.sync_to_drive()
            print(f"[{method} b={budget}] {len(saved)}/{len(rows)} ({time.perf_counter() - t0:.1f}s)", flush=True)


def _run_cascade(
    method: str,
    selector: Any,
    method_spec: dict[str, Any],
    rows: list[dict[str, Any]],
    stages_preloaded: dict[str, dict[str, Any]] | None,
    stage1_cache_path: Path,
    staging_s1: Path | None,
    manifest_hash: str,
    hash_cache: dict[str, str],
    seen: dict[str, set[str]],
    cfg: dict[str, Any],
    model: BatchQwen | None,
    dest: Path,
    staging_dest: Path | None,
    budget: int,
    batch_size: int,
    coverage_only: bool = False,
) -> None:
    """Run Search-First Cascade V*: zero-Stage-1 for high-conf samples, on-demand Stage-1 + fusion for low-conf."""
    drive_path = dest / f"{method}.jsonl"
    _guard_file_spec(dest / f"{method}.spec.json", drive_path, method_spec)
    writer = _StagedWriter(drive_path, (staging_dest / f"{method}.jsonl") if staging_dest else None)
    saved = writer.load_saved()
    pending = [r for r in rows if r["sample_id"] not in saved]
    if not pending:
        print(f"[{method} b={budget}] Already complete ({len(saved)}/{len(rows)})", flush=True)
        return

    bg = int(cfg["budget"]["stage1_global_budget"])
    local_budget_esc = budget - bg
    if local_budget_esc <= 0:
        raise ValueError(f"Non-positive escalated local budget for {method} at budget={budget} (bg={bg})")

    # Phase A: Search-First zero-token SigLIP search on all pending samples
    t_search = time.perf_counter()
    fast_items: list[tuple[dict[str, Any], list[Any], Any]] = []
    escalated_items: list[tuple[dict[str, Any], Any]] = []
    for r in pending:
        im = load_rgb(r)
        frame = [0, 0, r["width"], r["height"]]
        inp_search = SelectorInput(
            r["sample_id"],
            (r["width"], r["height"]),
            r["expression"],
            [{"bbox": frame}],
            [],
            budget,
            {"has_relation": r["meta"]["has_relation"], "image_path": r["image_path"], "image": im},
        )
        props = selector.select(inp_search)
        vwm = selector.last_vwm
        assert vwm is not None
        if vwm.escalated:
            escalated_items.append((r, vwm))
        else:
            if len(props) != 1 or sum(p.token_budget for p in props) > budget:
                raise ValueError(f"Invalid fast-branch proposals from {method}: {props}")
            fast_items.append((r, props, vwm))

    esc_pct = 100.0 * len(escalated_items) / max(1, len(pending))
    print(
        f"[{method} b={budget}] Phase-A search done in {time.perf_counter() - t_search:.1f}s: "
        f"{len(fast_items)} local (0+{budget}), {len(escalated_items)} escalated ({bg}+{local_budget_esc}, {esc_pct:.1f}%)",
        flush=True,
    )

    # Phase B: High-confidence branch (0 + budget single Qwen forward)
    for chunk in chunks(fast_items, batch_size):
        t_batch = time.perf_counter()
        if coverage_only:
            outputs = [None] * len(chunk)
        else:
            assert model is not None
            images = [load_rgb(r) for r, _, _ in chunk]
            jobs = [
                (im.crop(tuple(props[0].bbox)), budget, prompt(r["expression"], "fine"), True)
                for (r, props, _), im in zip(chunk, images, strict=True)
            ]
            raw_outs = model.call_batch(jobs)
            outputs = []
            for (_, props, _), out in zip(chunk, raw_outs, strict=True):
                pred, _ = parse(out["raw_text"], props[0].bbox)
                out["prediction"] = pred[0]["bbox"] if pred else None
                outputs.append(out)

        for (r, props, vwm), out in zip(chunk, outputs, strict=True):
            crops_dict = [asdict(p) for p in props]
            primary_cov = _primary_coverage(crops_dict, r["gt_bbox"])
            area_stats = _crop_area_stats(crops_dict, r["width"], r["height"])
            if coverage_only:
                pred_box, pred_iou, s2_tokens, s2_ms, parse_failed = None, 0.0, 0, 0.0, False
                s2_raw, s2_sizes, s2_toks_per_img = None, None, None
            else:
                assert out is not None
                pred_box = out["prediction"]
                pred_iou = score(pred_box, r["gt_bbox"])
                s2_tokens = int(out["total_visual_tokens"])
                s2_ms = float(out["latency_ms"])
                s2_raw = out["raw_text"]
                s2_sizes = out["resized_sizes"]
                s2_toks_per_img = out["visual_tokens_per_image"]
                parse_failed = pred_box is None
                if s2_tokens > budget:
                    raise ValueError(f"Budget exceeded for {method} fast branch: {s2_tokens} > {budget}")
            h = hash_cache[r["sample_id"]]
            rec = {
                "sample_id": r["sample_id"],
                "image_path": r["image_path"],
                "method": method,
                "budget": budget,
                "slice": r["meta"]["slice"],
                "has_relation": r["meta"]["has_relation"],
                "image_hash": h,
                "seen_train": h in seen["train"],
                "seen_val": h in seen["val"],
                "gt_bbox": r["gt_bbox"],
                "stage1_top1_box": None,
                "stage1_top1_iou": None,
                "crops": crops_dict,
                **area_stats,
                "crop_target_coverage": primary_cov,
                "any_crop_coverage": primary_cov,
                "prediction": pred_box,
                "iou": pred_iou,
                "parse_failed": parse_failed,
                "visual_tokens_stage1": 0,
                "visual_tokens_stage2": s2_tokens,
                "visual_tokens_total": s2_tokens,
                "stage2_raw_text": s2_raw,
                "stage2_resized_sizes": s2_sizes,
                "stage2_visual_tokens_per_image": s2_toks_per_img,
                "latency_ms": s2_ms,
                "latency_mode": "coverage_only" if coverage_only else "batched_amortized",
                **_vwm_telemetry(vwm, 0.0),
            }
            writer.append_row(rec)
            saved[r["sample_id"]] = rec
        writer.sync_to_drive()
        print(
            f"[{method} b={budget}] fast {len(saved)}/{len(rows)} ({time.perf_counter() - t_batch:.1f}s/batch)",
            flush=True,
        )

    # Phase C: Low-confidence escalated branch (on-demand Stage-1 + VWM fusion)
    if escalated_items:
        esc_rows = [r for r, _ in escalated_items]
        if stages_preloaded is not None and all(r["sample_id"] in stages_preloaded for r in esc_rows):
            stages_esc = stages_preloaded
        else:
            stages_esc = _load_or_run_stage1(
                esc_rows, cfg, manifest_hash, model, stage1_cache_path, staging_s1, batch_size, coverage_only
            )

        for chunk in chunks(escalated_items, batch_size):
            t_batch = time.perf_counter()
            chunk_rows = [r for r, _ in chunk]
            props_list = []
            s1_list = []
            for r, vwm in chunk:
                im = load_rgb(r)
                s1 = stages_esc[r["sample_id"]]
                inp_s1 = coarse_input(r, s1, local_budget_esc)
                inp_s1.extra["image"] = im
                props = selector.escalate_with_stage1(im, inp_s1, vwm)
                if len(props) != 1 or sum(p.token_budget for p in props) > local_budget_esc:
                    raise ValueError(f"Invalid escalated proposals from {method}: {props}")
                props_list.append(props)
                s1_list.append(s1)

            if coverage_only:
                outputs = [None] * len(chunk)
            else:
                assert model is not None
                boxes_nested = [[props[0].bbox] for props in props_list]
                nested = fine_outputs(chunk_rows, boxes_nested, cfg, model, budget, batch_size)
                outputs = [x[0] for x in nested]

            for (r, vwm), s1, props, out in zip(chunk, s1_list, props_list, outputs, strict=True):
                crops_dict = [asdict(p) for p in props]
                primary_cov = _primary_coverage(crops_dict, r["gt_bbox"])
                area_stats = _crop_area_stats(crops_dict, r["width"], r["height"])
                s1_tokens = int(s1["total_visual_tokens"])
                s1_iou = score(s1["candidates"][0]["bbox"], r["gt_bbox"]) if s1.get("candidates") else None
                if coverage_only:
                    pred_box, pred_iou, s2_tokens, s2_ms, parse_failed = None, 0.0, 0, 0.0, False
                    s2_raw, s2_sizes, s2_toks_per_img = None, None, None
                else:
                    assert out is not None
                    pred_box = out["prediction"]
                    pred_iou = score(pred_box, r["gt_bbox"])
                    s2_tokens = int(out["total_visual_tokens"])
                    s2_ms = float(out["latency_ms"])
                    s2_raw = out["raw_text"]
                    s2_sizes = out["resized_sizes"]
                    s2_toks_per_img = out["visual_tokens_per_image"]
                    parse_failed = pred_box is None or bool(s1.get("parse_failed"))
                    if s1_tokens + s2_tokens > budget:
                        raise ValueError(
                            f"Budget exceeded for {method} escalated branch: {s1_tokens + s2_tokens} > {budget}"
                        )
                h = hash_cache[r["sample_id"]]
                rec = {
                    "sample_id": r["sample_id"],
                    "image_path": r["image_path"],
                    "method": method,
                    "budget": budget,
                    "slice": r["meta"]["slice"],
                    "has_relation": r["meta"]["has_relation"],
                    "image_hash": h,
                    "seen_train": h in seen["train"],
                    "seen_val": h in seen["val"],
                    "gt_bbox": r["gt_bbox"],
                    "stage1_top1_box": s1["candidates"][0]["bbox"] if s1.get("candidates") else None,
                    "stage1_top1_iou": s1_iou,
                    "crops": crops_dict,
                    **area_stats,
                    "crop_target_coverage": primary_cov,
                    "any_crop_coverage": primary_cov,
                    "prediction": pred_box,
                    "iou": pred_iou,
                    "parse_failed": parse_failed,
                    "visual_tokens_stage1": s1_tokens,
                    "visual_tokens_stage2": s2_tokens,
                    "visual_tokens_total": s1_tokens + s2_tokens,
                    "stage2_raw_text": s2_raw,
                    "stage2_resized_sizes": s2_sizes,
                    "stage2_visual_tokens_per_image": s2_toks_per_img,
                    "latency_ms": s2_ms + float(s1["latency_ms"]),
                    "latency_mode": "coverage_only" if coverage_only else "batched_amortized",
                    **_vwm_telemetry(vwm, 0.0),
                }
                writer.append_row(rec)
                saved[r["sample_id"]] = rec
            writer.sync_to_drive()
            print(
                f"[{method} b={budget}] escalated {len(saved)}/{len(rows)} ({time.perf_counter() - t_batch:.1f}s/batch)",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase1_v2_calibrated.yaml")
    parser.add_argument("--vstar-config", default="configs/vstar_default.yaml")
    parser.add_argument("--output-dir", default="", help="Override project.output_dir (e.g. Drive path)")
    parser.add_argument(
        "--local-staging-dir",
        default="",
        help="Optional local SSD staging dir to avoid per-line fsync stalls on Google Drive FUSE",
    )
    parser.add_argument("--exp-tag", default="", help="Optional experiment suffix for hyperparameter sweeps")
    parser.add_argument("--stage1-tag", default="", help="Optional suffix to isolate Stage-1 coarse cache")
    parser.add_argument("--split", choices=["sanity", "val", "eval"], default="sanity")
    parser.add_argument("--budgets", type=int, nargs="+", default=[192])
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--scorer-device", default="auto")
    parser.add_argument("--coverage-only", action="store_true", help="Skip Qwen3.5-4B; evaluate crops & GT coverage only")
    parser.add_argument("--allow-eval", action="store_true", help="Required flag to run on blind test_eval.json")
    args = parser.parse_args()

    if args.split == "eval" and not args.allow_eval:
        raise SystemExit(
            "Refusing to touch held-out test_eval.json without --allow-eval. "
            "Tune hyperparameters strictly on --split val first!"
        )

    cfg = load_config(args.config)
    if args.output_dir:
        cfg["project"]["output_dir"] = args.output_dir.rstrip("/")
    vstar_yaml = yaml.safe_load(Path(args.vstar_config).read_text())

    rows, hash_cache, seen, manifest_hash = _ensure_manifests_and_images(cfg, args.split)
    vstar_root = Path(cfg["project"]["output_dir"]) / "vstar"
    vstar_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(args.local_staging_dir) if args.local_staging_dir else None

    vbase = vstar_yaml.get("vstar", {})
    vstar_code_hash = _file_sha256(REPO_ROOT / "src/selectors/vstar_search.py")
    git_rev = _git_commit()
    gpu = _gpu_name()

    needs_scorer = any(m.startswith("vstar_") for m in args.methods)
    scorer = (
        SigLIPCueScorer(
            model_id_or_path=vbase.get("scorer_model_id", "google/siglip-base-patch16-224"),
            revision=vbase.get("scorer_revision"),
            local_dir=vbase.get("scorer_local_dir", "data/siglip"),
            device=args.scorer_device if args.scorer_device != "auto" else vbase.get("scorer_device", "auto"),
            dtype=vbase.get("scorer_dtype", "auto"),
        )
        if needs_scorer
        else None
    )

    model = None if args.coverage_only else BatchQwen(cfg)

    def _method_needs_stage1(method_name: str) -> bool:
        if method_name == "fixed_1.8":
            return True
        if not method_name.startswith("vstar_"):
            return False
        v_over = (vstar_yaml.get("variants") or {}).get(method_name, {})
        if v_over.get("zero_stage1") or v_over.get("cascade_stage1"):
            return False
        # Fusion mode always needs Stage 1 (even though stage1_prior_weight == 0.0 during tree search!)
        if v_over.get("vwm_mode") == "fusion":
            return True
        # In coverage-only mode, zero-prior non-fusion V* variants do not need Stage 1!
        prior_w = float(v_over.get("stage1_prior_weight", vbase.get("stage1_prior_weight", 0.30)))
        if args.coverage_only and prior_w <= 0.0:
            return False
        return True

    def _method_binds_stage1(method_name: str) -> bool:
        if _method_needs_stage1(method_name):
            return True
        if method_name.startswith("vstar_"):
            v_over = (vstar_yaml.get("variants") or {}).get(method_name, {})
            return bool(v_over.get("cascade_stage1"))
        return False

    needs_stage1 = any(_method_needs_stage1(m) for m in args.methods)
    bg = int(cfg["budget"]["stage1_global_budget"])
    s1_suffix = f"_{args.stage1_tag}" if args.stage1_tag else ""
    stage1_cache_path = vstar_root / "cache" / f"stage1_{args.split}_bg{bg}{s1_suffix}.jsonl"
    staging_s1 = (staging_root / "cache" / f"stage1_{args.split}_bg{bg}{s1_suffix}.jsonl") if staging_root else None
    stages = (
        _load_or_run_stage1(
            rows, cfg, manifest_hash, model, stage1_cache_path, staging_s1, args.batch_size, args.coverage_only
        )
        if needs_stage1
        else None
    )

    prefix = "coverage_" if args.coverage_only else ""
    suffix = f"_{args.exp_tag}" if args.exp_tag else ""
    for budget in args.budgets:
        folder_name = f"{prefix}{args.split}_b{budget}{suffix}"
        dest = vstar_root / folder_name
        staging_dest = (staging_root / folder_name) if staging_root else None
        folder_spec = {
            "invariants": _shared_config_invariants(cfg),
            "manifest_hash": manifest_hash,
            "stage1_tag": args.stage1_tag,
            "split": args.split,
            "budget": budget,
            "coverage_only": args.coverage_only,
            "patch_projection": "stock" if os.getenv("CROPREC_STOCK_CONV") == "1" else "linear",
        }
        guard_cache(dest, folder_spec)
        # Save non-blocking run telemetry snapshot (git commit, gpu, full yaml) alongside spec
        (dest / "run_meta.json").write_text(
            json.dumps(
                {
                    "git_commit": git_rev,
                    "gpu_name": gpu,
                    "batch_size": args.batch_size,
                    "vstar_code_hash": vstar_code_hash,
                    "vstar_yaml": vstar_yaml,
                },
                indent=2,
            )
        )

        for method in args.methods:
            if method == "single_same":
                if not args.coverage_only:
                    assert model is not None
                    mspec = {
                        "method": method,
                        "budget": budget,
                        "batch_size": args.batch_size,
                        "manifest_hash": manifest_hash,
                        "invariants": _shared_config_invariants(cfg),
                    }
                    _run_single_same(
                        rows, mspec, hash_cache, seen, cfg, model, dest, staging_dest, budget, args.batch_size
                    )
            elif method == "fixed_1.8":
                sel = FixedScaleSelector(1.8, minimum=cfg["budget"]["min_crop_side_px"])
                mspec = {
                    "method": method,
                    "scale": 1.8,
                    "budget": budget,
                    "batch_size": args.batch_size,
                    "manifest_hash": manifest_hash,
                    "stage1_tag": args.stage1_tag,
                    "coverage_only": args.coverage_only,
                }
                _run_two_stage_single_view(
                    method, sel, mspec, rows, stages, hash_cache, seen, cfg, model, dest, staging_dest,
                    budget, args.batch_size, zero_stage1=False, coverage_only=args.coverage_only,
                )
            elif method.startswith("vstar_"):
                variant_cfg = (vstar_yaml.get("variants") or {}).get(method)
                if variant_cfg is None:
                    raise ValueError(f"Unknown V* variant {method} in {args.vstar_config}")
                merged_vcfg = dict(vbase, **variant_cfg)
                sel = build_vstar_selector(cfg, vstar_yaml, variant=method, scorer=scorer)
                mspec = {
                    "method": method,
                    "budget": budget,
                    "batch_size": args.batch_size,
                    "manifest_hash": manifest_hash,
                    "stage1_tag": args.stage1_tag if _method_binds_stage1(method) else "",
                    "coverage_only": args.coverage_only,
                    "code_hash": vstar_code_hash,
                    "variant_cfg": merged_vcfg,
                    "scorer": scorer.metadata() if scorer else None,
                }
                if variant_cfg.get("cascade_stage1") or variant_cfg.get("vwm_mode") == "cascade":
                    _run_cascade(
                        method, sel, mspec, rows, stages, stage1_cache_path, staging_s1, manifest_hash,
                        hash_cache, seen, cfg, model, dest, staging_dest, budget, args.batch_size,
                        coverage_only=args.coverage_only,
                    )
                elif variant_cfg.get("vwm_mode") == "vwm":
                    assert stages is not None
                    _run_two_stage_multi_view(
                        method, sel, mspec, rows, stages, hash_cache, seen, cfg, model, dest, staging_dest,
                        budget, coverage_only=args.coverage_only,
                    )
                else:
                    use_s1 = _method_needs_stage1(method)
                    _run_two_stage_single_view(
                        method, sel, mspec, rows, stages if use_s1 else None, hash_cache, seen, cfg, model,
                        dest, staging_dest, budget, args.batch_size,
                        zero_stage1=bool(variant_cfg.get("zero_stage1", False)),
                        coverage_only=args.coverage_only,
                    )
            else:
                raise ValueError(f"Unknown method: {method}")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if torch.cuda.is_available():
            peak_gib = torch.cuda.max_memory_allocated() / (2**30)
            print(f"[budget={budget}] CUDA peak allocated: {peak_gib:.2f} GiB", flush=True)

    print("ALL DONE ->", vstar_root, flush=True)


if __name__ == "__main__":
    main()
