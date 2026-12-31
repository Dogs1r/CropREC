"""Analyze V* evaluation outputs: strict split validation, dual-view area audit, Jump/Rescue breakdown & CIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.runner import records

PREFERRED_ORDER = (
    "single_same",
    "fixed_1.8",
    "vstar_selective",
    "vstar_cascade",
    "vstar_vwm_fusion",
    "vstar_vwm_fusion_tight",
    "vstar_gist_single",
    "vstar_pure_search",
    "vstar_no_decomp",
    "vstar_gist_vwm",
    "vstar_direct",
)


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    areas = [r.get("crop_area_ratio", 1.0) for r in rows]
    ctx_areas = [r["context_crop_area_ratio"] for r in rows if r.get("context_crop_area_ratio") is not None]
    union_areas = [r.get("union_crop_area_ratio", r.get("crop_area_ratio", 1.0)) for r in rows]
    confs = [r["search_confidence"] for r in rows if r.get("search_confidence") is not None]
    return {
        "n": len(rows),
        "acc05": mean(r["iou"] >= 0.5 for r in rows),
        "acc075": mean(r["iou"] >= 0.75 for r in rows),
        "miou": mean(r["iou"] for r in rows),
        "cov50": mean(r["crop_target_coverage"] >= 0.5 for r in rows),
        "cov95": mean(r["crop_target_coverage"] >= 0.95 for r in rows),
        "mean_cov": mean(r["crop_target_coverage"] for r in rows),
        "mean_crop_area": mean(areas),
        "mean_ctx_area": mean(ctx_areas) if ctx_areas else None,
        "mean_union_area": mean(union_areas),
        "pct_near_full": mean(a >= 0.75 for a in union_areas),
        "parse_fail": mean(r["parse_failed"] for r in rows),
        "tokens_total": mean(r["visual_tokens_total"] for r in rows),
        "tokens_s1": mean(r["visual_tokens_stage1"] for r in rows),
        "tokens_s2": mean(r["visual_tokens_stage2"] for r in rows),
        "latency_ms": mean(r["latency_ms"] for r in rows),
        "latency_mode": rows[0].get("latency_mode", "unknown"),
        "search_ms": mean(r.get("search_ms", 0.0) for r in rows),
        "total_ms": mean(float(r["latency_ms"]) + float(r.get("search_ms", 0.0)) for r in rows),
        "search_steps": mean(r.get("search_steps", 0.0) for r in rows),
        "siglip_views": mean(r.get("siglip_views", 0.0) for r in rows),
        "keep_s1_rate": mean(bool(r.get("kept_stage1", False)) for r in rows),
        "jump_rate": mean(bool(r.get("jumped_from_stage1", False)) for r in rows),
        "escalate_rate": mean(bool(r.get("escalated", False)) for r in rows),
        "fusion_rate": mean(bool(r.get("fusion_used", False)) for r in rows),
        "mean_confidence": mean(confs) if confs else None,
    }


def _paired_bootstrap(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    sample_ids: list[str],
    threshold: float = 0.5,
    draws: int = 2000,
) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    for sid in sample_ids:
        ra, rb = rows_a[sid], rows_b[sid]
        diff = int(ra["iou"] >= threshold) - int(rb["iou"] >= threshold)
        groups[ra["image_hash"]].append(diff)
    terms = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(42)
    sims = []
    for _ in range(draws):
        draw = rng.choices(terms, k=len(terms))
        sims.append(sum(x for x, _ in draw) / max(1, sum(n for _, n in draw)))
    sims.sort()
    total_n = sum(n for _, n in terms)
    return {
        "n": total_n,
        "unique_images": len(terms),
        "wins": sum(v.count(1) for v in groups.values()),
        "losses": sum(v.count(-1) for v in groups.values()),
        "delta": sum(x for x, _ in terms) / max(1, total_n),
        "ci95": [sims[int(draws * 0.025)], sims[int(draws * 0.975)]],
    }


def _stage1_bucket(iou_val: float | None) -> str:
    if iou_val is None:
        return "unknown"
    if iou_val <= 1e-9:
        return "stage1_zero_iou"
    if iou_val < 0.5:
        return "stage1_partial_iou"
    return "stage1_hit_iou05"


def _plot_methods(summary_all: dict[str, dict[str, Any]], out_path: Path, title: str, coverage_only: bool) -> None:
    methods = list(summary_all.keys())
    x = list(range(len(methods)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=180)
    if coverage_only:
        cov50 = [100.0 * summary_all[m]["cov50"] for m in methods]
        cov95 = [100.0 * summary_all[m]["cov95"] for m in methods]
        area_pct = [100.0 * summary_all[m]["mean_union_area"] for m in methods]
        bars_group = [
            ax.bar([i - width for i in x], cov50, width, label="Primary Crop Cov≥0.5 (%)", color="#10B981"),
            ax.bar(x, cov95, width, label="Primary Crop Cov≥0.95 (%)", color="#2563EB"),
            ax.bar([i + width for i in x], area_pct, width, label="Mean Union Crop Area (%)", color="#F59E0B"),
        ]
    else:
        acc05 = [100.0 * summary_all[m]["acc05"] for m in methods]
        cov50 = [100.0 * summary_all[m]["cov50"] for m in methods]
        area_pct = [100.0 * summary_all[m]["mean_union_area"] for m in methods]
        bars_group = [
            ax.bar([i - width for i in x], acc05, width, label="Acc@0.5 (%)", color="#2563EB"),
            ax.bar(x, cov50, width, label="Primary Crop Cov≥0.5 (%)", color="#10B981"),
            ax.bar([i + width for i in x], area_pct, width, label="Mean Union Crop Area (%)", color="#F59E0B"),
        ]

    for bars in bars_group:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h + 0.8),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=10)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_latency_pareto(summary_all: dict[str, dict[str, Any]], out_path: Path, title: str) -> None:
    methods = [m for m, st in summary_all.items() if "serial" not in st.get("latency_mode", "")]
    if len(methods) < 2:
        return
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=180)
    palette = {
        "single_same": "#475569",
        "fixed_1.8": "#94A3B8",
        "vstar_selective": "#2563EB",
        "vstar_cascade": "#059669",
        "vstar_vwm_fusion": "#D97706",
        "vstar_direct": "#7C3AED",
    }
    for m in methods:
        st = summary_all[m]
        x_ms = st["total_ms"]
        y_acc = 100.0 * st["acc05"]
        color = palette.get(m, "#0F766E")
        marker = "*" if m == "vstar_selective" else ("D" if m == "vstar_cascade" else "o")
        size = 220 if m == "vstar_selective" else 110
        ax.scatter(x_ms, y_acc, s=size, c=color, marker=marker, zorder=4, edgecolors="white", linewidths=1.0)
        ax.annotate(
            f"{m}\n({y_acc:.1f}%, {x_ms:.0f}ms)",
            (x_ms, y_acc),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
            fontweight="bold" if m in ("vstar_selective", "vstar_cascade") else "normal",
            color=color,
        )
    ax.set_xlabel("Total Per-Sample Latency: VLM + SigLIP Search (ms)", fontsize=10.5)
    ax.set_ylabel("Acc@0.5 (%)", fontsize=10.5)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _resolve_image_path(row: dict[str, Any]) -> Path | None:
    p = row.get("image_path")
    if p and Path(p).exists():
        return Path(p)
    sid = row["sample_id"]
    fallback = list(Path("data/roborefit/images/test").glob(f"{sid}.*"))
    return fallback[0] if fallback else None


def _plot_recovery_cases(
    by_method: dict[str, dict[str, dict[str, Any]]],
    vstar_method: str,
    control: str,
    out_dir: Path,
    max_cases: int = 6,
) -> list[str]:
    if vstar_method not in by_method or control not in by_method:
        return []
    saved_files: list[str] = []
    common = sorted(set(by_method[vstar_method]) & set(by_method[control]))
    wins = [
        sid
        for sid in common
        if by_method[vstar_method][sid]["iou"] >= 0.5 and by_method[control][sid]["iou"] < 0.5
    ]
    wins.sort(
        key=lambda sid: by_method[vstar_method][sid]["iou"] - by_method[control][sid]["iou"],
        reverse=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in wins[:max_cases]:
        rv = by_method[vstar_method][sid]
        rc = by_method[control][sid]
        img_path = _resolve_image_path(rv)
        if img_path is None:
            continue
        im = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle(rv["gt_bbox"], outline=(0, 220, 0), width=3)
        if rv.get("stage1_top1_box"):
            draw.rectangle(rv["stage1_top1_box"], outline=(50, 120, 255), width=2)
        if rv.get("crops"):
            draw.rectangle(rv["crops"][0]["bbox"], outline=(255, 210, 0), width=3)
        if rv.get("prediction"):
            draw.rectangle(rv["prediction"], outline=(255, 40, 40), width=3)
        cues = rv.get("cues") or {}
        caption = (
            f"ID={sid} | {vstar_method} IoU={rv['iou']:.2f} vs {control} IoU={rc['iou']:.2f} "
            f"| area={100 * rv.get('crop_area_ratio', 0):.0f}% | expr={cues.get('full_expr', '')[:45]}"
        )
        draw.rectangle((0, 0, im.width, 22), fill=(0, 0, 0))
        draw.text((6, 4), caption, fill=(255, 255, 255))
        fname = out_dir / f"case_vstar_win_{sid}.jpg"
        im.save(fname)
        saved_files.append(str(fname))
    return saved_files


def _find_manifest(dest: Path, split: str | None, manifest_override: Path | None) -> Path | None:
    if manifest_override is not None:
        return manifest_override
    if not split:
        return None
    for candidate in (dest.parents[1] / f"test_{split}.json", Path("outputs_v2") / f"test_{split}.json"):
        if candidate.exists():
            return candidate
    return None


def analyze_folder(
    dest: Path,
    manifest_path: Path | None = None,
    strict: bool = False,
    allow_partial: bool = False,
) -> dict[str, Any]:
    spec = json.loads((dest / "spec.json").read_text()) if (dest / "spec.json").exists() else {}
    coverage_only = bool(spec.get("coverage_only", False))
    split = spec.get("split")
    jsonl_files = sorted(dest.glob("*.jsonl"))
    if not jsonl_files:
        raise ValueError(f"No prediction JSONL files found in {dest}")

    by_method: dict[str, dict[str, dict[str, Any]]] = {fp.stem: records(fp) for fp in jsonl_files}
    counts_by_method = {m: len(rows) for m, rows in by_method.items()}

    # Validate against full split manifest (fixes P1-3: catches uniform partial runs & mismatched IDs/hashes!)
    warnings: list[str] = []
    manifest_file = _find_manifest(dest, split, manifest_path)
    expected_ids: set[str] | None = None
    if manifest_file is not None and manifest_file.exists():
        manifest_rows = json.loads(manifest_file.read_text())
        expected_ids = {r["sample_id"] for r in manifest_rows}
        # Verify image hashes if images are accessible locally
        expected_hashes = {
            r["sample_id"]: hashlib.sha256(Path(r["image_path"]).read_bytes()).hexdigest()
            for r in manifest_rows
            if Path(r["image_path"]).exists()
        }
        for m, rows in by_method.items():
            got_ids = set(rows.keys())
            missing = expected_ids - got_ids
            extra = got_ids - expected_ids
            if missing or extra:
                warnings.append(
                    f"Method `{m}` ID mismatch vs {manifest_file.name}: "
                    f"{len(got_ids)}/{len(expected_ids)} (missing={len(missing)}, extra={len(extra)})."
                )
            for sid, exp_h in expected_hashes.items():
                if sid in rows and rows[sid].get("image_hash") and rows[sid]["image_hash"] != exp_h:
                    raise ValueError(f"Image hash mismatch for sample {sid} in method {m}!")
    else:
        if (strict or split == "eval") and not allow_partial:
            raise ValueError(
                f"Strict/eval analysis requires the split manifest (test_{split}.json), but none was found."
            )
        max_n = max(counts_by_method.values())
        incomplete = {m: n for m, n in counts_by_method.items() if n < max_n}
        if incomplete:
            warnings.append(f"Incomplete methods detected (max n={max_n}): {incomplete}.")

    all_ids = sorted(set.intersection(*(set(m.keys()) for m in by_method.values())))
    if expected_ids is not None:
        all_ids = [sid for sid in all_ids if sid in expected_ids]
        if len(all_ids) < len(expected_ids):
            warnings.append(f"Matched intersection is partial: {len(all_ids)}/{len(expected_ids)} samples.")

    if warnings:
        for w in warnings:
            print(f"WARNING: {w}", file=sys.stderr, flush=True)
        if (strict or split == "eval") and not allow_partial:
            raise ValueError(
                "Aborting strict/eval analysis on incomplete split: " + " | ".join(warnings)
            )

    if not all_ids:
        raise ValueError(f"No overlapping sample_ids across methods in {dest}: {counts_by_method}")

    s1_iou_map: dict[str, float | None] = {}
    for sid in all_ids:
        for m in by_method.values():
            if m[sid].get("stage1_top1_iou") is not None:
                s1_iou_map[sid] = m[sid]["stage1_top1_iou"]
                break
        else:
            s1_iou_map[sid] = None

    first_method = next(iter(by_method.values()))
    subsets: dict[str, list[str]] = {
        "all": all_ids,
        "unseen_train": [sid for sid in all_ids if not first_method[sid]["seen_train"]],
        "unseen_train_val": [
            sid for sid in all_ids if not (first_method[sid]["seen_train"] or first_method[sid]["seen_val"])
        ],
        "stage1_zero_iou": [sid for sid in all_ids if _stage1_bucket(s1_iou_map[sid]) == "stage1_zero_iou"],
        "stage1_partial_iou": [sid for sid in all_ids if _stage1_bucket(s1_iou_map[sid]) == "stage1_partial_iou"],
        "stage1_hit_iou05": [sid for sid in all_ids if _stage1_bucket(s1_iou_map[sid]) == "stage1_hit_iou05"],
    }
    for sl in ("detail_heavy", "context_heavy", "both_hard", "other"):
        subsets[sl] = [sid for sid in all_ids if first_method[sid]["slice"] == sl]

    methods_order = [m for m in PREFERRED_ORDER if m in by_method] + [
        m for m in sorted(by_method) if m not in PREFERRED_ORDER
    ]

    scorer_info = {}
    for m in methods_order:
        sp = dest / f"{m}.spec.json"
        if sp.exists():
            ms = json.loads(sp.read_text())
            if ms.get("scorer"):
                scorer_info[m] = ms["scorer"]

    report: dict[str, Any] = {
        "spec": spec,
        "n_common": len(all_ids),
        "n_expected": len(expected_ids) if expected_ids is not None else None,
        "counts_by_method": counts_by_method,
        "warnings": warnings,
        "scorer_info": scorer_info,
        "groups": {},
    }
    for gname, sids in subsets.items():
        if not sids:
            continue
        scores = {m: _aggregate([by_method[m][sid] for sid in sids]) for m in methods_order}
        paired = {}
        if not coverage_only:
            for m in methods_order:
                if not m.startswith("vstar_"):
                    continue
                paired[m] = {}
                ctrls = ["single_same", "fixed_1.8"]
                if m in ("vstar_selective", "vstar_cascade"):
                    ctrls.extend(["vstar_vwm_fusion", "vstar_direct"])
                for ctrl in ctrls:
                    if ctrl in by_method and ctrl != m:
                        paired[m][ctrl] = _paired_bootstrap(by_method[m], by_method[ctrl], sids, threshold=0.5)
        report["groups"][gname] = {"scores": scores, "paired": paired}

    (dest / "summary.json").write_text(json.dumps(report, indent=2))

    fig_dir = dest / "figures"
    _plot_methods(
        report["groups"]["all"]["scores"],
        fig_dir / f"vstar_methods_b{spec.get('budget', 'x')}.png",
        f"V* Guided Visual Search ({spec.get('split', '?')}, budget={spec.get('budget', '?')}, n={len(all_ids)})",
        coverage_only=coverage_only,
    )
    if not coverage_only:
        _plot_latency_pareto(
            report["groups"]["all"]["scores"],
            fig_dir / f"vstar_latency_b{spec.get('budget', 'x')}.png",
            f"Accuracy vs. Total Latency ({spec.get('split', '?')}, budget={spec.get('budget', '?')}, n={len(all_ids)})",
        )
    primary_vstar = next(
        (m for m in ("vstar_selective", "vstar_cascade", "vstar_vwm_fusion", "vstar_gist_single", "vstar_direct") if m in by_method),
        None,
    )
    cases = (
        _plot_recovery_cases(by_method, primary_vstar, "fixed_1.8", fig_dir / "cases")
        if (not coverage_only and primary_vstar and "fixed_1.8" in by_method)
        else []
    )

    exp_str = f" / {len(expected_ids)} expected" if expected_ids is not None else ""
    lines = [
        f"# CropREC V* Evaluation Report ({spec.get('split', '?')}, budget={spec.get('budget', '?')})",
        "",
        f"- Matched samples: **{len(all_ids)}{exp_str}** (per-method counts: `{counts_by_method}`)",
        f"- Mode: `{'coverage_only (no Qwen)' if coverage_only else 'full Qwen3.5-4B BF16 evaluation'}`",
    ]
    if warnings:
        lines += ["", *[f"> **WARNING**: {w}" for w in warnings]]
    if scorer_info:
        first_sc = next(iter(scorer_info.values()))
        lines.append(
            f"- External scorer: `{first_sc.get('model_source')}` "
            f"({first_sc.get('num_parameters', 0):,} params, `{first_sc.get('dtype', '?')}` on `{first_sc.get('device', '?')}`)"
        )

    lines += [
        "",
        "## 1. Overall Results (Including Dual-View Area Audit & External Search Cost)",
        "",
        "| Method | n | Acc@0.5 | Acc@0.75 | mIoU | Cov≥0.5 | Cov≥0.95 | Primary Area | Union Area | Ctx Area | Near-Full (≥75%) | Qwen Tokens | SigLIP Views | Search ms | VLM ms | Tot ms | Esc% | Jump% |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for m, st in report["groups"]["all"]["scores"].items():
        vlm_note = f"{st['latency_ms']:.1f}*" if "serial" in st["latency_mode"] else f"{st['latency_ms']:.1f}"
        ctx_str = f"{st['mean_ctx_area']:.1%}" if st["mean_ctx_area"] is not None else "—"
        lines.append(
            f"| `{m}` | {st['n']} | {st['acc05']:.1%} | {st['acc075']:.1%} | {st['miou']:.4f} | "
            f"{st['cov50']:.1%} | {st['cov95']:.1%} | {st['mean_crop_area']:.1%} | {st['mean_union_area']:.1%} | "
            f"{ctx_str} | {st['pct_near_full']:.1%} | "
            f"{st['tokens_total']:.1f} ({st['tokens_s1']:.0f}+{st['tokens_s2']:.0f}) | "
            f"{st['siglip_views']:.1f} | {st['search_ms']:.1f} | {vlm_note} | {st['total_ms']:.1f} | "
            f"{st['escalate_rate']:.1%} | {st['jump_rate']:.1%} |"
        )
    lines.append(
        "\n> `*` = serial multi-view Stage-2 (`Qwen.call`) + amortized Stage-1. `Cov≥0.5` is strictly on `crops[0]` (prediction frame). `Esc%` = Search-First low-confidence escalation rate (`search_confidence < tau`, full-image fallback for `vstar_selective` or on-demand Stage-1+fusion for `vstar_cascade`). `Jump%` = fraction of samples where V* moved off Stage 1 (`IoU < 0.25`), NOT guaranteed rescue."
    )

    if not coverage_only and report["groups"]["all"]["paired"]:
        lines += [
            "",
            "## 2. Paired Acc@0.5 Differences (2000x Image-Grouped Bootstrap)",
            "",
            "| V* Variant | Control | Wins / Losses | Δ Acc@0.5 (pp) | 95% CI (pp) |",
            "|:--|:--|--:|--:|:--|",
        ]
        for m, ctrls in report["groups"]["all"]["paired"].items():
            for ctrl, q in ctrls.items():
                a, b = q["ci95"]
                lines.append(
                    f"| `{m}` | `{ctrl}` | {q['wins']} / {q['losses']} | {100 * q['delta']:+.2f} | [{100 * a:+.2f}, {100 * b:+.2f}] |"
                )

    if "stage1_zero_iou" in report["groups"]:
        lines += [
            "",
            "## 3. True Rescue vs. Mis-Override Breakdown by Stage-1 Bucket (vs. `fixed_1.8`)",
            "",
            "| Bucket | Method | n | Acc@0.5 | Cov≥0.5 | Union Area | Jump% | Rescues / Harms vs fixed_1.8 (Net) |",
            "|:--|:--|--:|--:|--:|--:|--:|--:|",
        ]
        for bname in ("stage1_zero_iou", "stage1_partial_iou", "stage1_hit_iou05"):
            if bname not in report["groups"]:
                continue
            grp = report["groups"][bname]
            for m, st in grp["scores"].items():
                q = grp["paired"].get(m, {}).get("fixed_1.8")
                rh = f"+{q['wins']} / -{q['losses']} ({q['wins'] - q['losses']:+d})" if q else "—"
                lines.append(
                    f"| `{bname}` | `{m}` | {st['n']} | {st['acc05']:.1%} | {st['cov50']:.1%} | "
                    f"{st['mean_union_area']:.1%} | {st['jump_rate']:.1%} | {rh} |"
                )

    unseen_key = "unseen_train_val" if split == "eval" else "unseen_train"
    lines += [
        "",
        f"## 4. Per-Slice {'Cov≥0.5' if coverage_only else 'Acc@0.5'} (Including `{unseen_key}`)",
        "",
        f"| Method | detail_heavy | context_heavy | both_hard | other | {unseen_key} |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    metric_key = "cov50" if coverage_only else "acc05"
    for m in methods_order:
        vals = [
            f"{report['groups'][g]['scores'][m][metric_key]:.1%}" if g in report["groups"] else "—"
            for g in ("detail_heavy", "context_heavy", "both_hard", "other", unseen_key)
        ]
        lines.append(f"| `{m}` | " + " | ".join(vals) + " |")

    if cases:
        lines += ["", "## 5. Saved Qualitative Recovery Cases", ""] + [f"- `{c}`" for c in cases]

    md = "\n".join(lines) + "\n"
    (dest / "REPORT.md").write_text(md)
    print(md)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True, help="e.g. outputs_v2/vstar/val_b192")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional explicit split manifest path")
    parser.add_argument("--strict", action="store_true", help="Abort if any method is incomplete vs manifest")
    parser.add_argument("--allow-partial", action="store_true", help="Allow partial report even on eval split")
    args = parser.parse_args()
    analyze_folder(args.dest, manifest_path=args.manifest, strict=args.strict, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
