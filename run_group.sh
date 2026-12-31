#!/usr/bin/env bash
# Runs INSIDE a cluster pod (called via `kubectl exec`), one argument: group name.
# Only one group ("g1") is defined: it runs every supplementary arm sequentially on
# a single 8-NPU allocation, scoring+building the IFD baseline first if needed.
# Split further groups out of the ARMS list below if you have more than one node.
set -u
SUP="${SUP:-/workspace/xiamen_sci_supplement}"
GROUP="${1:?group name required}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh

case "${GROUP}" in
  g1)
    ARMS="breadth_half_x2 depth_3view_x2 bfr_full_600k boundary_fullmix_600k random_fullmix_600k boundary_fullmix_1800k random_fullmix_1800k"
    if [[ -f "${SUP}/manifests/ifd_scores.jsonl" && -f "${SUP}/manifests/ifd/train.jsonl" ]]; then
      echo "$(date -u +%FT%TZ) g1: IFD scores+manifest already built, skipping"
      ARMS="${ARMS} ifd"
    else
      echo "$(date -u +%FT%TZ) g1: scoring IFD"
      python3 -B "${SUP}/compute_ifd_scores.py" --output "${SUP}/manifests/ifd_scores.jsonl"
      score_status=$?
      if [[ "${score_status}" != "0" ]]; then
        echo "IFD scoring failed (status=${score_status}); dropping ifd arm" >&2
      else
        echo "$(date -u +%FT%TZ) g1: building IFD manifest"
        python3 -B -I "${SUP}/build_manifests.py" scored --output-dir "${SUP}/manifests" \
          --score-file "${SUP}/manifests/ifd_scores.jsonl" --name ifd --budget 1200000
        if [[ "$?" == "0" ]]; then
          ARMS="${ARMS} ifd"
        else
          echo "IFD manifest build failed; dropping ifd arm" >&2
        fi
      fi
    fi
    ;;
  *) echo "unknown group: ${GROUP}" >&2; exit 2 ;;
esac

# Three training seeds for multi-seed CIs; train.sh/evaluate.sh skip work already
# done, so re-running this for a seed that already finished is a no-op.
for seed in 42 43 44; do
  echo "$(date -u +%FT%TZ) ${GROUP}: training arms (seed=${seed}): ${ARMS}"
  SUP="${SUP}" SEED="${seed}" ARMS="${ARMS}" bash "${SUP}/train_sequence.sh"
done
