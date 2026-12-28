#!/usr/bin/env bash
# Separate development from final evaluation to avoid test feedback.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTHONUNBUFFERED=1
PY=${PYTHON:-.venv/bin/python}
batch=${BATCH_SIZE:-64}
cache=outputs_v2/cropvlm_cache
log=outputs_v2/logs
mkdir -p "$log"

run() {
  echo "$(date -u) $*" | tee -a "$log/b_dispatch.log"
  local name=$1
  shift
  "$PY" "$@" 2>&1 | tee -a "$log/$name.log"
}

continuous=()
if [ "${INCLUDE_CONTINUOUS:-0}" = 1 ]; then
  continuous=(--continuous-dir outputs_v2/cropvlm_continuous)
fi
case "${1:-help}" in
  check)
    run tests -m pytest -q
    run check scripts/05_check_cropvlm.py --batch-size "$batch"
    ;;
  pilot)
    run pilot scripts/05_build_cropvlm_rewards.py --batch-size "$batch" --limit "$batch" --split train
    "$PY" - "$cache" "$batch" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])/"offline_rewards_train.jsonl"
rows = [json.loads(line) for line in path.read_text().splitlines()][:int(sys.argv[2])]
fail = sum(r["coarse_failed"] for r in rows)/len(rows)
fine = sum(sum(r["parse_failed"]) for r in rows)/(6*len(rows))
print("Pilot failure rates", fail, fine, "rows", len(rows))
if fail >= .2 or fine >= .2:
    raise SystemExit("Check the model and parsed outputs before continuing.")
PY
    ;;
  train)
    run rewards scripts/05_build_cropvlm_rewards.py --batch-size "$batch"
    run geometry scripts/06_train_cropvlm.py --modes geom --out outputs_v2/b_geometry_first
    for part in train val; do
      run features_$part scripts/05_cache_features.py --model data/siglip \
        --rewards "$cache/offline_rewards_$part.jsonl" --out "$cache/features_$part.jsonl"
    done
    run train scripts/06_train_cropvlm.py
    ;;
  continuous)
    run continuous scripts/06_train_continuous.py --batch-size "$batch" --hard-count 64
    ;;
  verify)
    run verify scripts/07_eval_cropvlm.py --batch-size "$batch" --split sanity --live-check 4 "${continuous[@]}"
    run verify_report scripts/08_report_cropvlm.py --dest outputs_v2/cropvlm_evaluation/sanity_b192
    ;;
  eval)
    run eval scripts/07_eval_cropvlm.py --batch-size "$batch" --split eval "${continuous[@]}"
    run report scripts/08_report_cropvlm.py
    run plot scripts/08_plot_cropvlm.py
    ;;
  *) echo "Usage: bash scripts/run_cropvlm_b.sh {check|pilot|train|continuous|verify|eval}" >&2; exit 2 ;;
esac
