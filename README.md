# Supplementary Experiment Code

Supplementary-experiment code for *The Equivalent Semantic Consistency Boundary of
Knowledge-Intensive Vertical Domain Large Models under Budget Constraints*
(submitted to *Application Research of Computers*).

This repo holds the data-configuration, training, evaluation, and statistical-analysis
scripts for the revision's supplementary arms: the width/depth ablation
(`breadth_half_x2`, `depth_3view_x2`), the IFD baseline, and the 600k/1200k/1800k
budget-curve arms. It is meant to be read alongside the main paper and its primary
codebase, not run standalone — paths below assume you have that codebase's data
(`analysis_outputs/repair_probe/report/knowledge_metrics.jsonl`, the anchor set, and
the frozen V3 multiseed manifests) available locally.

## Environment

All scripts take their paths from environment variables, with placeholder defaults
pointing at `/workspace/...`. Set these for your own cluster before running anything:

- `XIAMEN_SCI_ROOT` — path to the main project's root (read-only input: knowledge
  metrics, anchor data, frozen multiseed manifests).
- `SUP` — path to this supplementary workspace (manifests, LoRA checkpoints, eval
  outputs all get written here).
- `MODEL_PATH` — local path or HF repo id for the base model (Qwen3.5-4B).
- `REMOTE_HOST` — only for `watch_and_launch.sh`: an SSH alias (set up in your own
  `~/.ssh/config`) for your cluster's login/bastion node.

Training/eval ran on 8× Ascend 910B via `ms-swift 4.3.0` (`swift sft`), same
hyperparameters as the main codebase's LoRA SFT script (BF16 LoRA, r=8, alpha=32,
dropout 0.05, all-linear, 2 epochs, global batch 64, lr 1e-4 cosine, max_length 2048).
Volcano Job / Kubernetes specifics (`job_template.yaml`, `watch_and_launch.sh`) are
included for reproducibility of the scheduling setup; swap them for your own job
runner if your cluster differs.

## Files

| File | Purpose |
|---|---|
| `build_manifests.py` | Builds the supplementary arm manifests: `breadth_half_x2`, `depth_3view_x2`, the 600k/1800k budget variants of `bfr_full` / `boundary_fullmix` / `random_fullmix`, and (via the `scored` subcommand) a top-K manifest from arbitrary per-example scores (used for the IFD arm). |
| `compute_ifd_scores.py` | Computes IFD (Instruction-Following Difficulty, Li et al., NAACL 2024) scores for the training candidate pool via raw forward passes, for use as an `ifd` arm's ranking. |
| `train.sh` | Trains one arm/seed via `swift sft`; idempotent (skips if `run_complete.json` already exists). |
| `evaluate.sh` | Evaluates one trained adapter on the Dev or CMMLU set; idempotent (skips if `report/metrics.json` already exists). |
| `eval_only.sh` | Standalone wrapper around `evaluate.sh` for an arm whose training job has already exited (both Dev and CMMLU). |
| `train_sequence.sh` | Trains + evaluates a list of arms (`ARMS` env var) back to back for one seed. |
| `run_group.sh` | Entry point run inside a cluster pod: builds the IFD manifest if needed, then runs `train_sequence.sh` for seeds 42/43/44 across all eight supplementary arms. |
| `gen_eval_job.py` | Fills `job_template.yaml` to produce a standalone Volcano Job that evaluates one already-trained arm. |
| `job_template.yaml` | Volcano Job template: 8× Ascend910 allocation, mounts the shared data volume, runs one command. |
| `watch_and_launch.sh` | Polls the cluster from a local machine; launches `run_group.sh` inside a pod once it's `Running`, and auto-submits `bfr_full_1800k`'s eval job once its training job completes. |
| `bootstrap_analysis.py` | Paired hierarchical bootstrap (10,000 resamples): given each method's per-seed `scored_predictions.jsonl` files, computes the observed difference in knowledge-item "Consistent" rate and a 95% CI / `p(diff>0)`, resampling seed-positions and item-indices jointly across the two methods being compared (fixes a narrower-than-true-CI bug in resampling item indices independently per seed slot). |

## Reproducing the bootstrap results in the revision response

```bash
python3 bootstrap_analysis.py \
  --a-scored path/to/method_a_seed42/report/scored_predictions.jsonl path/to/method_a_seed43/.../scored_predictions.jsonl ... \
  --b-scored path/to/method_b_seed42/report/scored_predictions.jsonl ...
```

Each `scored_predictions.jsonl` is the per-item, per-view scored output produced by
the main codebase's `score_bfr_diagnostic.py`.
