"""Recompute metrics, paired deltas, post-hoc oracle, and diagnostic figures."""

import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from src.eval.metrics import summary
from src.eval.visualize import save_comparison
from src.pipeline.geometry import iou
from src.pipeline.runner import records
from src.selectors.oracle import BestOfFixedScalesOracle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="configs/phase1_default.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["project"]["output_dir"])
    figure_dir = out / "figures"
    case_dir = figure_dir / "qualitative_cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    expected = json.loads(
        (out / f"{cfg['dataset']['eval_split']}_eval.json").read_text()
    )
    expected_ids = {r["sample_id"] for r in expected}
    experiments = []
    for path in sorted((out / "eval").glob("*/predictions.jsonl")):
        if not path.with_name("summary.json").exists():
            continue
        rows = list(records(path).values())
        if {r["sample_id"] for r in rows} != expected_ids:
            continue
        result = summary(rows)
        path.with_name("summary.json").write_text(json.dumps(result, indent=2))
        experiments.append(dict(name=path.parent.name, rows=rows, summary=result))
    validate_groups(cfg, out, experiments, expected_ids)
    main_budget = cfg["budget"]["main_total_budget"]
    fixed = [
        e
        for e in experiments
        if e["rows"][0]["method"].startswith("fixed_")
        and e["rows"][0]["budget"] == main_budget
    ]
    fixed.sort(key=lambda e: float(e["rows"][0]["method"].split("_")[1]))
    if len(fixed) == len(cfg["selectors"]["fixed_scales"]):
        indexed = [{r["sample_id"]: r for r in e["rows"]} for e in fixed]
        oracle = []
        for sample in expected:
            best = copy.deepcopy(
                BestOfFixedScalesOracle.choose(
                    [index[sample["sample_id"]] for index in indexed]
                )
            )
            best["selected_fixed_method"] = best["method"]
            best["method"] = "best_of_fixed_scales_oracle"
            oracle.append(best)
        path = out / "eval" / f"best_of_fixed_scales_oracle_{main_budget}_local_only"
        path.mkdir(exist_ok=True)
        (path / "predictions.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in oracle)
        )
        result = summary(oracle)
        (path / "summary.json").write_text(json.dumps(result, indent=2))
        experiments = [
            e
            for e in experiments
            if e["rows"][0]["method"] != "best_of_fixed_scales_oracle"
        ]
        experiments.append(dict(name=path.name, rows=oracle, summary=result))
    baselines = {
        e["rows"][0]["budget"]: e["summary"]
        for e in experiments
        if e["rows"][0]["method"] == "single_stage_same_budget"
    }
    for experiment in experiments:
        rows = experiment["rows"]
        base = baselines.get(rows[0]["budget"])
        if base:
            for key in ["overall", "slices"]:
                pairs = (
                    [(experiment["summary"]["overall"], base["overall"])]
                    if key == "overall"
                    else [
                        (experiment["summary"]["slices"][s], base["slices"][s])
                        for s in base["slices"]
                    ]
                )
                for result, reference in pairs:
                    if result["n"] and reference["n"]:
                        result["delta_acc05"] = result["acc05"] - reference["acc05"]
                        result["delta_acc075"] = result["acc075"] - reference["acc075"]
            (out / "eval" / experiment["name"] / "summary.json").write_text(
                json.dumps(experiment["summary"], indent=2)
            )
    plot_scales(fixed, figure_dir)
    plot_budgets(experiments, figure_dir)
    case_counts = qualitative(fixed, case_dir)
    write_report(cfg, out, expected, experiments, fixed, case_counts)


def validate_groups(cfg, out, experiments, ids):
    budget = cfg["budget"]
    cap = budget["main_total_budget"]
    bg = budget["stage1_global_budget"]
    ordinary = [f"fixed_{s}" for s in cfg["selectors"]["fixed_scales"]]
    ordinary += ["candidate_union", "relation_aware_heuristic", "multi_crop_split"]
    required = {
        ("single_stage_low_res", bg),
        ("single_stage_high_res", budget["high_res_upper_bound_budget"]),
        ("oracle_gt_crop", cap),
        *(("single_stage_same_budget", b) for b in budget["total_budgets"]),
        *((method, cap) for method in ordinary),
    }
    grouped = {(e["rows"][0]["method"], e["rows"][0]["budget"]): e for e in experiments}
    missing = required - grouped.keys()
    if missing:
        raise ValueError(f"Missing experiment groups: {sorted(missing)}")
    ranked = sorted(
        ordinary,
        key=lambda name: (
            grouped[name, cap]["summary"]["overall"]["acc05"],
            grouped[name, cap]["summary"]["overall"]["miou"],
        ),
        reverse=True,
    )
    for name in ranked[:2]:
        for b in budget["total_budgets"]:
            if (name, b) not in grouped:
                raise ValueError(f"Missing budget sweep for {name} at {b}")
    split = cfg["dataset"]["eval_split"]
    sanity = json.loads((out / f"{split}_sanity.json").read_text())
    if not ids.isdisjoint(r["sample_id"] for r in sanity):
        raise ValueError("Overlapping sanity and evaluation samples")
    cache = records(out / "cache" / f"stage1_bg{bg}.jsonl")
    for e in experiments:
        for r in e["rows"]:
            sid = r["sample_id"]
            stage1 = r["stage1"]
            final_tokens = sum(r["final"]["visual_tokens_per_image"])
            coarse_tokens = sum(stage1["visual_tokens_per_image"]) if stage1 else 0
            if stage1 and stage1 != cache.get(sid):
                raise ValueError(f"Stage 1 cache mismatch for {sid}")
            score = iou(r["prediction"], r["gt_bbox"]) if r["prediction"] else 0
            if (
                final_tokens != r["visual_tokens_stage2"]
                or coarse_tokens != r["visual_tokens_stage1"]
                or coarse_tokens + final_tokens != r["visual_tokens_total"]
                or r["visual_tokens_total"] > r["budget"]
                or abs(score - r["iou"]) > 1e-10
            ):
                raise ValueError(f"Token or IoU audit failed for {sid} in {e['name']}")


def plot_scales(fixed, destination):
    if not fixed:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    scales = [float(e["rows"][0]["method"].split("_")[1]) for e in fixed]
    for label in ["detail_heavy", "context_heavy", "both_hard"]:
        values = [e["summary"]["slices"][label] for e in fixed]
        axes[0].plot(
            scales,
            [v.get("acc05", float("nan")) for v in values],
            marker="o",
            label=label,
        )
        axes[1].plot(
            scales,
            [v.get("effective_target_tokens", float("nan")) for v in values],
            marker="o",
            label=label,
        )
    for axis in axes:
        axis.set_xlabel("Crop scale")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Acc@0.5")
    axes[1].set_ylabel("Estimated target visual tokens")
    fig.tight_layout()
    fig.savefig(destination / "tradeoff_scale_vs_slice.png", dpi=160)
    plt.close(fig)


def plot_budgets(experiments, destination):
    methods = sorted(
        {
            e["rows"][0]["method"]
            for e in experiments
            if not e["rows"][0]["method"].endswith("oracle")
            and not e["rows"][0]["method"].startswith("oracle_")
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in methods:
        points = sorted(
            [
                (e["rows"][0]["budget"], e["summary"]["overall"])
                for e in experiments
                if e["rows"][0]["method"] == method
            ],
            key=lambda p: p[0],
        )
        for axis, metric in zip(axes, ["acc05", "acc075"], strict=True):
            axis.plot(
                [p[0] for p in points],
                [p[1][metric] for p in points],
                marker="o",
                label=method,
            )
            axis.set_xlabel("Cumulative visual token cap")
            axis.set_ylabel("Acc@0.5" if metric == "acc05" else "Acc@0.75")
            axis.grid(alpha=0.2)
    axes[1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(destination / "budget_vs_acc.png", dpi=160)
    plt.close(fig)


def qualitative(fixed, destination):
    if len(fixed) < 2:
        return {}
    tight = {r["sample_id"]: r for r in fixed[0]["rows"]}
    expanded = {r["sample_id"]: r for r in fixed[-1]["rows"]}
    groups = {"expanded_corrected": [], "tight_corrected": [], "shared_failure": []}
    for sid, first in tight.items():
        second = expanded[sid]
        if first["iou"] < 0.5 <= second["iou"]:
            groups["expanded_corrected"].append(sid)
        elif second["iou"] < 0.5 <= first["iou"]:
            groups["tight_corrected"].append(sid)
        elif first["iou"] < 0.5 and second["iou"] < 0.5:
            groups["shared_failure"].append(sid)
    chosen = []
    for group, ids in groups.items():
        for sid in ids[: 4 if group != "shared_failure" else 2]:
            chosen.append((group, sid))
    if len(chosen) < 10:
        used = {sid for _, sid in chosen}
        chosen.extend(("comparison", sid) for sid in tight if sid not in used)
    for i, (group, sid) in enumerate(chosen[:10]):
        save_comparison(
            tight[sid], expanded[sid], destination / f"{i:02d}_{group}_{sid}.jpg"
        )
    return {key: len(value) for key, value in groups.items()}


def write_report(cfg, out, samples, experiments, fixed, case_counts):
    from collections import Counter

    counts = Counter(r["meta"]["slice"] for r in samples)
    report = [
        "# CropVLM 第一阶段实验报告",
        "",
        f"公开数据源 {cfg['dataset']['source']}，划分 test，共 2,000 条表达。固定版本 {cfg['dataset']['revision']}。",
        f"冻结模型 {cfg['model']['model_id']}，版本 {cfg['model']['revision']}，BF16，关闭 thinking，种子 42。",
        "",
        f"标准评测集为 {len(samples)} 条分层样本，分桶数量为 {dict(counts)}。50 条冒烟样本从标准集以外抽取。",
        "分桶由词典和目标面积规则生成，是机理诊断弱标签。context_heavy 桶排除了 both_hard，后者单独列出。",
        "",
        "## 数据和环境核验",
        "",
        "原始框为像素 xyxy。10 张随机检查图已视觉核验。7 条原始框越界 1 像素，按用户确认保留并截到图像边缘。meta.raw_bbox 保留原标注。",
        "Step 0 的显存峰值、patch/merge 因子、单图推理时间见 step0.json。",
        "",
        "## Stage 2 模式选择",
        "",
    ]
    selection_path = out / "stage2_selection.json"
    if selection_path.exists():
        selected = json.loads(selection_path.read_text())
        report.append(f"50 条冒烟集选定 {selected['mode']}。以下为实际结果。")
        report.extend(
            [
                "",
                "| 输入方式 | Acc@0.5 | Acc@0.75 | 解析失败率 |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, result in [
            ("低分全图", selected["low"]),
            ("高分全图", selected["high"]),
            *selected["modes"].items(),
        ]:
            report.append(
                f"| {name} | {result['acc05']:.3f} | {result['acc075']:.3f} | {result['parse_fail_rate']:.3f} |"
            )
        report.extend(
            [
                "",
                "双图模式的低准确率提示跨视图输出坐标存在系统性偏差。当前主实验采用 local_only。此比较同时改变了局部 token 分配，需结合案例理解差异。",
            ]
        )
    report.extend(
        [
            "",
            "## 预算口径",
            "",
            "图中横轴为累计视觉 token 上限。Stage 1 与 Stage 2 均从 processor.image_grid_thw 审计，并与 input_ids 中图像 token 数交叉核验。",
            "受图像整数 patch 网格与宽高比影响，同一预算上限下的实际消耗可能不同，表中同时报告审计均值。净增益按同一上限比较，尚有实际 token 利用率差异。",
            "每图预先独立缩放并关闭 processor 二次缩放。允许局部上采样，上采样增加输入网格密度，原始有效像素由裁剪框面积确定。",
            "Stage 1 缓存跨规则共享，预算与端到端等效延迟仍计入粗定位调用。Oracle 不进入常规方法排名。",
            "",
            "## 标准集总体结果",
            "",
            "| 方法 | 预算上限 | 实际 token 均值 | Acc@0.5 | Acc@0.75 | mIoU | ΔAcc@0.5 | ΔAcc@0.75 | 解析失败率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for e in experiments:
        r = e["summary"]["overall"]
        first = e["rows"][0]
        delta05 = f"{r['delta_acc05']:+.3f}" if "delta_acc05" in r else "—"
        delta075 = f"{r['delta_acc075']:+.3f}" if "delta_acc075" in r else "—"
        report.append(
            f"| {first['method']} | {first['budget']} | {r['avg_visual_tokens_total']:.1f} | {r['acc05']:.3f} | {r['acc075']:.3f} | {r['miou']:.3f} | {delta05} | {delta075} | {r['parse_fail_rate']:.3f} |"
        )
    report.extend(
        [
            "",
            "## 主预算分桶结果",
            "",
            "| 方法 | Detail Acc@0.5 | Context Acc@0.5 | Both Acc@0.5 |",
            "|---|---:|---:|---:|",
        ]
    )
    for e in experiments:
        if e["rows"][0]["budget"] != cfg["budget"]["main_total_budget"]:
            continue
        cells = [
            f"{e['summary']['slices'][s].get('acc05', float('nan')):.3f}"
            for s in ["detail_heavy", "context_heavy", "both_hard"]
        ]
        report.append("| " + e["rows"][0]["method"] + " | " + " | ".join(cells) + " |")
    report.extend(
        [
            "",
            "## 粗定位与裁剪诊断",
            "",
            "| 方法 | Top1 Acc@0.5 | Recall@K IoU≥0.3 | Recall@K IoU≥0.5 | 覆盖率 | 完全覆盖比例 | 目标等效 tokens | 平均毫秒 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for e in experiments:
        r = e["summary"]["overall"]
        if "crop_target_coverage" not in r:
            continue
        keys = [
            "stage1_top1_acc05",
            "stage1_recall_at_k",
            "stage1_recall_at_k_iou05",
            "crop_target_coverage",
            "fully_covered",
            "effective_target_tokens",
            "avg_latency_ms",
        ]
        report.append(
            "| " + e["name"] + " | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |"
        )
    report.extend(["", "## 上限与观察", ""])
    oracle = next(
        (
            e
            for e in experiments
            if e["rows"][0]["method"] == "best_of_fixed_scales_oracle"
        ),
        None,
    )
    if fixed and oracle:
        best = max(fixed, key=lambda e: e["summary"]["overall"]["acc05"])
        gain = (
            oracle["summary"]["overall"]["acc05"] - best["summary"]["overall"]["acc05"]
        )
        report.append(
            f"事后固定倍率 Oracle 相比最优单一倍率 {best['rows'][0]['method']} 的 Acc@0.5 提升 {gain:.3f}。它利用 GT 选择结果，作为第二阶段决策空间的描述性上限。"
        )
        report.append(
            "Oracle 记录单一被选策略的预算，生成监督数据所耗的四路推理总成本另计。该结果使用测试标签，后续学习选择器应在独立训练数据上训练。"
        )
    cap = cfg["budget"]["main_total_budget"]
    ordinary = [
        e
        for e in experiments
        if e["rows"][0]["budget"] == cap
        and e["rows"][0]["crops"]
        and "oracle" not in e["rows"][0]["method"]
    ]
    if ordinary:
        best = max(ordinary, key=lambda e: e["summary"]["overall"]["acc05"])
        r = best["summary"]["overall"]
        if "delta_acc05" in r:
            report.append(
                f"在 {cap} token 上限下，按 Acc@0.5 选出的最佳普通策略为 {best['name']}。"
                f"相对同预算全图，其 Acc@0.5 和 Acc@0.75 分别相差 "
                f"{100 * r['delta_acc05']:+.1f} 和 {100 * r['delta_acc075']:+.1f} 个百分点。"
            )
        report.extend(
            [
                "",
                "### 错误分解",
                "",
                "以各方法全体样本为分母，按目标覆盖是否达到 95% 分解 IoU 低于 0.5 的失败。覆盖充分仍可能缺少消歧参照物。",
                "",
                "| 策略 | 覆盖不足且失败 | 充分覆盖仍失败 |",
                "|---|---:|---:|",
            ]
        )
        for e in ordinary:
            r = e["summary"]["overall"]
            report.append(
                f"| {e['name']} | {r['crop_exclusion_failure_rate']:.1%} | {r['fully_covered_failure_rate']:.1%} |"
            )
        report.extend(
            [
                "",
                "256 和 768 的扩展实验采用标准集主预算上表现最好的两种规则，属于探索性比较。",
                "",
            ]
        )
    if len(fixed) >= 2:
        differences = [
            fixed[-1]["summary"]["slices"][label]["acc05"]
            - fixed[0]["summary"]["slices"][label]["acc05"]
            for label in ("detail_heavy", "context_heavy")
        ]
        d, c = differences
        finding = (
            "端点变化方向符合紧裁有利细节、扩裁有利上下文的假设"
            if d < 0 < c
            else "端点结果未显示预期的相反变化方向"
        )
        report.append(
            f"从最紧到最宽倍率，细节桶和上下文桶的 Acc@0.5 分别变化 {100 * d:+.1f} 和 {100 * c:+.1f} 个百分点。{finding}。上下文桶只有 29 条，每条约占 3.45 个百分点。"
        )
        report.append(
            "第二阶段可用独立训练集生成逐倍率 IoU 监督，训练只读取表达与粗定位信息的轻量选择器；用独立验证集选超参，再冻结策略做同预算比较。"
        )
    for label in ["detail_heavy", "context_heavy", "both_hard"]:
        available = [e for e in fixed if e["summary"]["slices"][label]["n"]]
        if available:
            best = max(available, key=lambda e: e["summary"]["slices"][label]["acc05"])
            report.append(
                f"{label} 最高 Acc@0.5 为 {best['summary']['slices'][label]['acc05']:.3f}，对应 {best['rows'][0]['method']}。"
            )
    report.append(
        f"紧裁/扩裁配对案例统计为 {case_counts}。案例图片展示 IoU 与裁剪覆盖率，参照物缺失和细节模糊的因果归因需要逐图结合表达复核。"
    )
    report.extend(
        [
            "",
            "## 图表与案例",
            "",
            "![倍率与分桶](figures/tradeoff_scale_vs_slice.png)",
            "",
            "![预算与准确率](figures/budget_vs_acc.png)",
            "",
            "qualitative_cases 目录中每张对比图显示原图、紧裁策略和扩裁策略的框。绿色为 GT，蓝色为粗定位，黄色为裁剪，红色为最终预测。",
            "",
            "## 复现与当前完成情况",
            "",
            f"当前完整标准集实验为 {len(experiments)} 组，每组均覆盖全部 {len(samples)} 个固定 ID。未完成的 JSONL 不进入总表。",
            "运行方式和环境说明见项目 README.md。模型、提示词、数据或预算规则变化时使用新输出目录。",
        ]
    )
    (out / "PHASE1_REPORT.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
