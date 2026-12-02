from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from transformers import set_seed
from src.pipeline.runner import Runner
from src.vlm.qwen_vlm import Qwen


def main(step):
    cfg = yaml.safe_load(
        Path(
            sys.argv[1] if len(sys.argv) > 1 else "configs/phase1_default.yaml"
        ).read_text()
    )
    set_seed(cfg["project"]["seed"])
    out = Path(cfg["project"]["output_dir"])
    group = "sanity" if step == 1 else "eval"
    rows = json.loads(
        (out / f"{cfg['dataset']['eval_split']}_{group}.json").read_text()
    )
    runner = Runner(cfg, Qwen(cfg))
    budget = cfg["budget"]
    cap = budget["main_total_budget"]

    def run(name, b, mode="local_only"):
        return runner.run(rows, group, name, b, mode)

    selection = out / "stage2_selection.json"
    if step == 1:
        low = run("single_stage_low_res", runner.bg)
        high = run("single_stage_high_res", budget["high_res_upper_bound_budget"])
        candidate_modes = budget.get(
            "sanity_modes", ["local_only", "local_and_global", "global_and_local"]
        )
        modes = {m: run("fixed_1.8", cap, m) for m in candidate_modes}
        best = max(
            modes,
            key=lambda m: (
                -modes[m]["parse_fail_rate"],
                modes[m]["acc05"],
                modes[m]["miou"],
            ),
        )
        selection.write_text(
            json.dumps(dict(mode=best, modes=modes, low=low, high=high), indent=2)
        )
        if min(x["parse_fail_rate"] for x in modes.values()) >= 0.05 or max(
            low["parse_fail_rate"], high["parse_fail_rate"]
        ) >= 0.05:
            raise ValueError("Sanity parse failure threshold exceeded")
        return
    mode = json.loads(selection.read_text())["mode"]
    if step == 2:
        run("single_stage_low_res", runner.bg)
        for b in budget["total_budgets"]:
            run("single_stage_same_budget", b)
        run("single_stage_high_res", budget["high_res_upper_bound_budget"])
        run("oracle_gt_crop", cap, mode)
    else:
        names = [f"fixed_{s}" for s in cfg["selectors"]["fixed_scales"]]
        names += ["candidate_union", "relation_aware_heuristic", "multi_crop_split"]
        scores = {name: run(name, cap, mode) for name in names}
        best = sorted(
            names, key=lambda n: (scores[n]["acc05"], scores[n]["miou"]), reverse=True
        )[:2]
        for name in best:
            for b in budget["total_budgets"]:
                if b != cap:
                    run(name, b, mode)
