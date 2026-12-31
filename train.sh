#!/usr/bin/env bash
# One LoRA run. Hyperparameters copied from scripts/run_qwen35_4b_v3_lora_sft.sh;
# only TRAIN_FILE, OUTPUT_DIR, MODEL_PATH and SEED vary.
set -euo pipefail

TRAIN_FILE="${TRAIN_FILE:?}"
OUTPUT_DIR="${OUTPUT_DIR:?}"
SEED="${SEED:?}"
MODEL_PATH="${MODEL_PATH:-/workspace/models/Qwen3.5-4B}"
ASCEND_SET_ENV_SCRIPT="${ASCEND_SET_ENV_SCRIPT:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"

[[ -s "${TRAIN_FILE}" ]] || { echo "missing train file: ${TRAIN_FILE}" >&2; exit 2; }
if [[ -s "${OUTPUT_DIR}/run_complete.json" ]]; then echo "skip completed run: ${OUTPUT_DIR}"; exit 0; fi
if [[ -d "${OUTPUT_DIR}" && -n "$(ls -A "${OUTPUT_DIR}")" ]]; then
  echo "refusing to reuse a partial output directory: ${OUTPUT_DIR}" >&2; exit 4
fi

set +u; source "${ASCEND_SET_ENV_SCRIPT}"; set -u
mkdir -p "${OUTPUT_DIR}"
sha256sum "${TRAIN_FILE}" > "${OUTPUT_DIR}/train_file.sha256"

export HCCL_OP_BASE_FFTS_MODE_ENABLE=TRUE
export MULTI_STREAM_MEMORY_REUSE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2
export CPU_AFFINITY_CONF=2
export USE_HF=1

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
swift sft \
  --model "${MODEL_PATH}" --use_hf true --dataset "${TRAIN_FILE}" \
  --tuner_type lora --torch_dtype bfloat16 \
  --num_train_epochs 2 --max_steps -1 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.05 \
  --weight_decay 0.01 --max_grad_norm 1.0 \
  --lora_rank 8 --lora_alpha 32 --lora_dropout 0.05 --target_modules all-linear \
  --freeze_vit true --freeze_aligner true --freeze_llm false \
  --enable_thinking false --add_non_thinking_prefix true --loss_scale ignore_empty_think \
  --max_length 2048 --truncation_strategy delete \
  --gradient_checkpointing true --packing false --split_dataset_ratio 0 \
  --dataset_shuffle true --dataset_num_proc 8 --dataloader_num_workers 8 \
  --logging_steps 1 --save_strategy epoch --save_total_limit 1 \
  --save_only_model false --create_checkpoint_symlink false --add_version false \
  --report_to none --seed "${SEED}" --data_seed "${SEED}" \
  --output_dir "${OUTPUT_DIR}" --ddp_find_unused_parameters false 2>&1 | tee "${OUTPUT_DIR}/train.log"

compgen -G "${OUTPUT_DIR}/checkpoint-*/adapter_model.safetensors" >/dev/null \
  || { echo "training exited without an adapter: ${OUTPUT_DIR}" >&2; exit 1; }
printf '{"status":"completed","completed_at_utc":"%s"}\n' "$(date -u +%FT%TZ)" > "${OUTPUT_DIR}/run_complete.json"
