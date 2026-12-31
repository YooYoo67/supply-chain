#!/usr/bin/env bash
# One multi-view, multi-seed evaluation on Dev or CMMLU, reusing the project's own
# 8-NPU diagnostic runner and scorer. Only wraps run_qwen35_4b_diagnostic_8npu.sh
# with explicit paths; writes nothing the project scripts don't already write.
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-${XIAMEN_SCI_ROOT:-/workspace/xiamen_sci}}"
ADAPTER_PATH="${ADAPTER_PATH:?path to the trained checkpoint-* directory}"
OUTPUT_DIR="${OUTPUT_DIR:?}"
RUN_NAME="${RUN_NAME:-$(basename "${OUTPUT_DIR}")}"
EVAL_SEEDS="${EVAL_SEEDS:-11 22 33 44 55}"

# EVAL_SET selects which frozen views/shards to score against:
#   dev    -> 300-item development set (analysis_outputs/diagnostic)
#   cmmlu  -> CMMLU neighboring-domain test (experiments_v3/test_v3)
EVAL_SET="${EVAL_SET:?set EVAL_SET to dev or cmmlu}"
case "${EVAL_SET}" in
  dev)
    INPUT_DIR="${ROOT_DIR}/analysis_outputs/diagnostic/shards"
    VIEWS_PATH="${ROOT_DIR}/analysis_outputs/diagnostic/diagnostic_views.jsonl"
    ;;
  cmmlu)
    INPUT_DIR="${ROOT_DIR}/experiments_v3/test_v3/inputs/shards"
    VIEWS_PATH="${ROOT_DIR}/experiments_v3/test_v3/inputs/test_v3_views.jsonl"
    ;;
  *)
    echo "unsupported EVAL_SET: ${EVAL_SET}" >&2; exit 2 ;;
esac
[[ -f "${ADAPTER_PATH}/adapter_model.safetensors" ]] || { echo "no adapter at ${ADAPTER_PATH}" >&2; exit 2; }

if [[ -s "${OUTPUT_DIR}/report/metrics.json" ]]; then
  echo "skip: ${OUTPUT_DIR}/report/metrics.json already exists"
  exit 0
fi
RUN_NAME="${RUN_NAME}" INPUT_DIR="${INPUT_DIR}" VIEWS_PATH="${VIEWS_PATH}" \
OUTPUT_DIR="${OUTPUT_DIR}" ADAPTER_PATH="${ADAPTER_PATH}" SEEDS="${EVAL_SEEDS}" SKIP_SEMANTIC=1 \
  bash "${ROOT_DIR}/scripts/run_qwen35_4b_diagnostic_8npu.sh"

python3 -c "
import json
m = json.load(open('${OUTPUT_DIR}/report/metrics.json'))
assert m.get('error_rows') == 0, m.get('error_rows')
print(json.dumps({k: m[k] for k in ('consistent_accuracy','original_accuracy','auto_task_coverage') if k in m}, indent=2))
"
