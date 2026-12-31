#!/usr/bin/env bash
# Runs ON THIS MACHINE, drives the remote cluster over `ssh ${REMOTE_HOST:?set to your cluster login-node ssh alias}`.
# Polls the 4 sleep jobs; the moment a pod is Running, starts its arm group via a
# detached exec inside the pod (survives the exec session ending) and logs to
# ${SUP:-/workspace/xiamen_sci_supplement}/lora_runs/<group>/exec.log.
# Does not delete/release any job itself.
set -u
SUP="${SUP:-/workspace/xiamen_sci_supplement}"
started=()
bfr1800k_eval_submitted=0
deadline=$(( $(date +%s) + 3 * 3600 ))
while [[ $(date +%s) -lt ${deadline} ]]; do
  # bfr_full_1800k runs as a one-shot job (its own pod exits after training, no
  # eval step): once it completes, submit a separate job to evaluate it.
  if [[ "${bfr1800k_eval_submitted}" == "0" ]]; then
    phase=$(ssh -o ConnectTimeout=20 ${REMOTE_HOST:?set to your cluster login-node ssh alias} "kubectl get vcjob bfrsupp-bfr-full-1800k-s42 -o jsonpath='{.status.state.phase}'" 2>/dev/null)
    if [[ "${phase}" == "Completed" ]]; then
      echo "$(date -u +%FT%TZ) bfr_full_1800k training job Completed -> submitting its eval job"
      ssh -o ConnectTimeout=20 ${REMOTE_HOST:?set to your cluster login-node ssh alias} "cd ${SUP} && python3 gen_eval_job.py bfr_full_1800k 42 && kubectl apply -f jobs_eval/bfrsupp-eval-bfr-full-1800k-s42.yaml"
      bfr1800k_eval_submitted=1
    fi
  fi

  all_started=1
  for g in g1; do
    if [[ " ${started[*]:-} " == *" ${g} "* ]]; then continue; fi
    all_started=0
    pod="bfrsupp-sleep-${g}-master-0"
    phase=$(ssh -o ConnectTimeout=20 ${REMOTE_HOST:?set to your cluster login-node ssh alias} "kubectl get pod ${pod} -o jsonpath='{.status.phase}'" 2>/dev/null)
    if [[ "${phase}" == "Running" ]]; then
      echo "$(date -u +%FT%TZ) ${g} pod Running -> launching run_group.sh ${g}"
      ssh -o ConnectTimeout=20 ${REMOTE_HOST:?set to your cluster login-node ssh alias} "kubectl exec ${pod} -- bash -c '
        mkdir -p ${SUP}/lora_runs/${g}
        nohup setsid bash ${SUP}/run_group.sh ${g} \
          > ${SUP}/lora_runs/${g}/exec.log 2>&1 < /dev/null &
        disown
        sleep 2
      '"
      started+=("${g}")
    fi
  done
  if [[ "${all_started}" == "1" && "${bfr1800k_eval_submitted}" == "1" ]]; then
    echo "$(date -u +%FT%TZ) all groups launched and bfr_full_1800k eval submitted"
    break
  fi
  sleep 45
done
echo "$(date -u +%FT%TZ) watcher exiting; started=${started[*]:-none}"
