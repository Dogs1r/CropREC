"""Time frozen CPU selectors with cached coarse predictions. No VLM inference."""

import json
import statistics
import time
from pathlib import Path

import torch

from src.pipeline.cropvlm import coarse_input, load_config
from src.selectors.cropvlm_continuous import load_continuous_selector
from src.selectors.cropvlm_learning import load_selector

folder = Path("outputs_v2/cropvlm_evaluation/eval_b192")
rows = [json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()]
cfg = load_config()
data = {r["sample_id"]: r for r in json.loads(Path("outputs_v2/test_eval.json").read_text())}
inputs = [coarse_input(data[p["sample_id"]], p["stage1"], 128) for p in rows]
torch.set_num_threads(1)
res = {}
for key in ["geom_sft", "geom_grpo", "continuous_sft", "continuous_grpo"]:
    if key.startswith("continuous"):
        model = load_continuous_selector(cfg, "outputs_v2/cropvlm_continuous/" + key[11:] + ".pt")
    else:
        model = load_selector(cfg, Path("outputs_v2/cropvlm_models") / (key + ".pt"))
    for x in inputs[:20]:
        model.select(x)
    elapsed = []
    for _ in range(5):
        start = time.perf_counter()
        sel = [model.select(x)[0].bbox for x in inputs]
        elapsed.append((time.perf_counter() - start) * 1000 / len(inputs))
        for s, r in zip(sel, rows, strict=True):
            target = (
                r["continuous"][key]["box"]
                if key.startswith("continuous")
                else r["boxes"][r["actions"][key]]
            )
            assert s == target
    res[key] = {"mean_ms_by_pass": elapsed, "median_ms_per_selector": statistics.median(elapsed)}
res["batch_amortized_ms"] = {
    "single": statistics.mean(r["single_ms"] for r in rows),
    "coarse": statistics.mean(r["stage1"]["latency_ms"] for r in rows),
    "discrete_selected_local": statistics.mean(
        r["fine_ms"][r["actions"]["geom_text_vision_grpo"]] for r in rows
    ),
    "siglip": statistics.mean(r["encoder_ms"] for r in rows),
    "continuous_grpo_local": statistics.mean(
        r["continuous"]["continuous_grpo"]["fine_ms"] for r in rows
    ),
}
print(res)
(folder / "selector_time.json").write_text(json.dumps(res, indent=2))
