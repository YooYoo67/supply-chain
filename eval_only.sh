#!/usr/bin/env bash
# Evaluate one already-trained arm (dev + cmmlu), for use as a standalone job's
# command once its training job's pod is gone. One positional arg: arm name.
set -u
SUP="${SUP:-/workspace/xiamen_sci_supplement}"
SEED="${SEED:-42}"
ARM="${1:?arm name required}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh

output_dir="${SUP}/lora_runs/${ARM}_seed${SEED}"
adapter_path="$(find "${output_dir}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
if [[ -z "${adapter_path}" || ! -f "${adapter_path}/adapter_model.safetensors" ]]; then
  echo "no adapter found under ${output_dir}" >&2
  exit 2
fi

failed=0
for eval_set in dev cmmlu; do
  echo "=== starting eval arm=${ARM} set=${eval_set} $(date -u +%FT%TZ) ==="
  ADAPTER_PATH="${adapter_path}" \
  OUTPUT_DIR="${SUP}/eval/${ARM}_seed${SEED}_${eval_set}" \
  RUN_NAME="${ARM}_seed${SEED}_${eval_set}" \
  EVAL_SET="${eval_set}" \
  bash "${SUP}/evaluate.sh"
  status=$?
  echo "=== finished eval arm=${ARM} set=${eval_set} status=${status} $(date -u +%FT%TZ) ==="
  [[ "${status}" == "0" ]] || failed=1
done
exit "${failed}"
