#!/usr/bin/env python3
"""Build the training manifests of the supplementary experiments (pure Python, no NPU).

Reuses the frozen probe results and the helpers in <root>/scripts, and writes only
under --output-dir. Arms:

  reproduce   rebuild bfr_full / boundary_fullmix / random_fullmix at 1.2M and check
              their SHA-256 against the frozen files (run this first)
  controls    breadth_half_x2 : half the BFR-Full items, 6 views, each row twice
              depth_3view_x2  : the same BFR-Full items, 3 views, each row twice
  budget      bfr_full / boundary_fullmix / random_fullmix at 0.6M and 1.8M
  scored      items ranked by an external score file (IFD or LESS), 6 views
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

sys.dont_write_bytecode = True  # never leave __pycache__ inside the project
SELECTION_SEED = 20260802       # V2 seed: reused for bfr_full / boundary_fullmix rankings
RANDOM_SELECTION_SEED = 20260803  # V3's own seed, used only for the random_fullmix digest
BASE_BUDGET = 1_200_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["reproduce", "controls", "budget", "scored"])
    ap.add_argument("--root", type=Path, default=Path("${XIAMEN_SCI_ROOT:-/workspace/xiamen_sci}"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, default=Path(
        "analysis_outputs/repair_probe/predictions/qwen35_4b_repair_probe_seed5/report/knowledge_metrics.jsonl"))
    ap.add_argument("--views", type=Path, default=Path(
        "analysis_outputs/repair_probe/repair_probe_views_qwen35_4b.jsonl"))
    ap.add_argument("--anchor", type=Path, default=Path("experiments/data/anchor_train_6m.jsonl"))
    ap.add_argument("--score-file", type=Path, help="jsonl: {knowledge_id, score}; higher is better")
    ap.add_argument("--name", help="arm name for 'scored', e.g. ifd or less")
    ap.add_argument("--budget", type=int, default=BASE_BUDGET, help="budget for 'scored'")
    args = ap.parse_args()

    root = args.root.resolve()
    sys.path.insert(0, str(root / "scripts"))
    from bfr_diagnostic_common import read_jsonl, stable_digest, write_jsonl
    from select_bfr_training_manifests import VIEW_ORDER, anchor_messages, effective_cost
    from select_v2_ablation_manifests import full_group, repair_row, select_under_budget, strict_group

    at = lambda p: p if p.is_absolute() else root / p
    out = args.output_dir.resolve()
    frozen_dirs = [root / d for d in ("experiments", "experiments_v2", "experiments_v3")]
    if any(out == d or d in out.parents for d in frozen_dirs):
        sys.exit(f"refusing to write into a frozen experiment directory: {out}")

    views = defaultdict(dict)
    for row in read_jsonl(at(args.views)):
        views[row["knowledge_id"]][row["view_id"]] = row
    items = []
    for m in read_jsonl(at(args.metrics)):
        p = {v: float(m["view_probabilities"][v]) for v in VIEW_ORDER}
        pbar = mean(p.values())
        items.append({
            "knowledge_id": m["knowledge_id"], "bucket": m["bucket"], "source_group": m["source_group"],
            "view_probabilities": p, "mean_probability": pbar, "boundary_score": 4 * pbar * (1 - pbar),
            "format_gap": pstdev(p.values()), "accessibility": max(p.values()), "views": views[m["knowledge_id"]],
        })
    if len(items) != 4693 or any(set(i["views"]) != set(VIEW_ORDER) for i in items):
        sys.exit(f"incomplete probe: {len(items)} items")
    item_map = {i["knowledge_id"]: i for i in items}
    anchors = read_jsonl(at(args.anchor))
    anchor_rows = [anchor_messages(r) for r in anchors]

    def tie(kid, seed=SELECTION_SEED):
        return stable_digest(seed, kid)

    def bfr_full_ranking():
        strict = [g for i in items if (g := strict_group(i)) is not None]
        strict.sort(key=lambda g: (-g["rank_score"], tie(g["knowledge_id"])))
        return [full_group(item_map[g["knowledge_id"]], g["rank_score"], "strict_rank_full_views") for g in strict]

    def boundary_ranking():
        groups = [full_group(i, i["boundary_score"], "boundary_rank_full_views") for i in items]
        return sorted(groups, key=lambda g: (-g["rank_score"], tie(g["knowledge_id"])))

    def random_ranking():
        groups = [full_group(i, 0.0, "uniform_random_full_views") for i in items]
        return sorted(groups, key=lambda g: stable_digest(RANDOM_SELECTION_SEED, "random_fullmix", g["knowledge_id"]))

    rankings = {"bfr_full": bfr_full_ranking, "boundary_fullmix": boundary_ranking,
                "random_fullmix": random_ranking}
    summary = {}

    def emit(arm, method, groups, budget, repeat=1, tolerance=0.005):
        sort_seed = SELECTION_SEED
        if method == "random_fullmix" or arm.startswith("random_fullmix"):
            sort_seed = RANDOM_SELECTION_SEED
            for rank, g in enumerate(groups, 1):  # matches the frozen V3 manifest
                g["rank_score"] = rank
        rows = [repair_row(r, method, g, item_map[g["knowledge_id"]]) for g in groups for r in g["rows"]]
        rows = rows * repeat
        tokens = effective_cost(rows)
        if abs(tokens - budget) > budget * tolerance:
            sys.exit(f"{arm}: repair tokens {tokens} differ from budget {budget} by more than {tolerance:.1%}")
        training = anchor_rows + rows
        training.sort(key=lambda r: stable_digest(
            sort_seed, method, json.dumps(r.get("meta") or {}, ensure_ascii=False, sort_keys=True)))
        directory = out / arm
        write_jsonl(directory / "repair.jsonl", rows)
        write_jsonl(directory / "train.jsonl", training)
        summary[arm] = {
            "knowledge_items": len(groups), "repair_rows": len(rows), "repair_tokens": tokens,
            "budget": budget, "repeat": repeat, "anchor_tokens": effective_cost(anchors),
            "train_sha256": sha256(directory / "train.jsonl"),
        }

    if args.arm == "reproduce":
        for name, ranking in rankings.items():
            groups, _ = select_under_budget(ranking(), BASE_BUDGET)
            emit(name, name, groups, BASE_BUDGET)
            stage = "experiments_v3/multiseed" if name == "random_fullmix" else "experiments_v2/ablation"
            frozen = root / stage / name / "train.jsonl"
            summary[name]["matches_frozen"] = summary[name]["train_sha256"] == sha256(frozen)
    elif args.arm == "controls":
        half, _ = select_under_budget(bfr_full_ranking(), BASE_BUDGET // 2)
        emit("breadth_half_x2", "breadth_half_x2", half, BASE_BUDGET, repeat=2, tolerance=0.01)
        full, _ = select_under_budget(bfr_full_ranking(), BASE_BUDGET)
        three = []
        for g in full:
            kid = g["knowledge_id"]
            keep = sorted(VIEW_ORDER, key=lambda v: stable_digest(SELECTION_SEED, "depth", kid, v))[:3]
            picked = [item_map[kid]["views"][v] for v in VIEW_ORDER if v in keep]
            three.append(dict(g, rows=picked, cost=effective_cost(picked), selection_stage="three_views"))
        emit("depth_3view_x2", "depth_3view_x2", three, BASE_BUDGET, repeat=2, tolerance=0.01)
    elif args.arm == "budget":
        for budget, tag in ((600_000, "600k"), (1_800_000, "1800k")):
            for name, ranking in rankings.items():
                groups, _ = select_under_budget(ranking(), budget)
                emit(f"{name}_{tag}", name, groups, budget)
    else:
        if not args.score_file or not args.name:
            sys.exit("'scored' needs --score-file and --name")
        scores = {r["knowledge_id"]: float(r["score"]) for r in read_jsonl(args.score_file)}
        unknown = set(scores) - set(item_map)
        if unknown:
            sys.exit(f"score file has {len(unknown)} unknown knowledge_id values")
        groups = [full_group(item_map[k], s, f"{args.name}_rank_full_views") for k, s in scores.items()]
        groups.sort(key=lambda g: (-g["rank_score"], tie(g["knowledge_id"])))
        chosen, _ = select_under_budget(groups, args.budget)
        emit(args.name, args.name, chosen, args.budget)

    (out / f"summary_{args.name or args.arm}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
