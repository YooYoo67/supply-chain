#!/usr/bin/env bash
# Run several arms sequentially inside one 8-NPU allocation, so we only compete
# for the scheduler once per job instead of once per arm. Each arm still gets its
# own output dir and its own run_complete.json; one arm failing does not stop the
# rest (failures are recorded and the job exits non-zero at the end if any failed).
set -uo pipefail

SUP="${SUP:-/workspace/xiamen_sci_supplement}"
SEED="${SEED:?}"
ARMS="${ARMS:?space-separated list of arm names under ${SUP}/manifests}"

failed=()
for arm in ${ARMS}; do
  output_dir="${SUP}/lora_runs/${arm}_seed${SEED}"
  echo "=== starting arm=${arm} seed=${SEED} $(date -u +%FT%TZ) ==="
  TRAIN_FILE="${SUP}/manifests/${arm}/train.jsonl" \
  OUTPUT_DIR="${output_dir}" \
  SEED="${SEED}" \
  bash "${SUP}/train.sh"
  status=$?
  echo "=== finished training arm=${arm} status=${status} $(date -u +%FT%TZ) ==="
  if [[ "${status}" != "0" ]]; then
    failed+=("${arm}")
    continue
  fi

  adapter_path="$(find "${output_dir}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
  if [[ -z "${adapter_path}" || ! -f "${adapter_path}/adapter_model.safetensors" ]]; then
    echo "no adapter found after training arm=${arm}; skipping its evaluation" >&2
    failed+=("${arm}:eval_skipped_no_adapter")
    continue
  fi

  for eval_set in dev cmmlu; do
    echo "=== starting eval arm=${arm} set=${eval_set} $(date -u +%FT%TZ) ==="
    ADAPTER_PATH="${adapter_path}" \
    OUTPUT_DIR="${SUP}/eval/${arm}_seed${SEED}_${eval_set}" \
    RUN_NAME="${arm}_seed${SEED}_${eval_set}" \
    EVAL_SET="${eval_set}" \
    bash "${SUP}/evaluate.sh"
    eval_status=$?
    echo "=== finished eval arm=${arm} set=${eval_set} status=${eval_status} $(date -u +%FT%TZ) ==="
    if [[ "${eval_status}" != "0" ]]; then
      failed+=("${arm}:eval_${eval_set}_failed")
    fi
  done
done

if [[ "${#failed[@]}" -gt 0 ]]; then
  echo "failed arms: ${failed[*]}" >&2
  exit 1
fi
echo "all arms completed: ${ARMS}"
