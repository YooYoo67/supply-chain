#!/usr/bin/env python3
"""Paired, shared-item hierarchical bootstrap over scored_predictions.jsonl files.

Fixes the narrowness in analyze_v3_paired_uncertainty.py: that script draws a fresh
independent set of item_indices for every (replicate, seed-slot) pair, so the three
training seeds end up resampling different item subsets even though they all score
the same 300 dev items. Here item_indices is drawn once per replicate, shared across
the three seed positions, matching what the paper claims ("paired resampling").

No numpy dependency; pure Python, read-only against the server's scored_predictions.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


AUTO_VIEW_IDS = {"V0_original", "V1_perm_0", "V1_perm_1", "V1_perm_2", "V2_numeric", "V3_answer_text"}


def consistent_by_item(scored_rows: list[dict]) -> dict[str, list[bool]]:
    """knowledge_id -> list of per-eval-seed Consistent booleans (6-view AND)."""
    by_item_seed: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    for row in scored_rows:
        if row["view_id"] in AUTO_VIEW_IDS and row.get("scored"):
            by_item_seed[(row["knowledge_id"], str(row["seed"]))][row["view_id"]] = bool(row["correct"])
    out: dict[str, list[bool]] = defaultdict(list)
    for (kid, _seed), views in by_item_seed.items():
        if AUTO_VIEW_IDS.issubset(views):
            out[kid].append(all(views[v] for v in AUTO_VIEW_IDS))
    return out


def load_method(score_paths: list[Path]) -> list[dict[str, list[bool]]]:
    """One dict per training seed: knowledge_id -> [bool per eval seed]."""
    return [consistent_by_item(read_jsonl(p)) for p in score_paths]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-scored", nargs="+", type=Path, required=True,
                     help="scored_predictions.jsonl for method A, one file per training seed")
    ap.add_argument("--b-scored", nargs="+", type=Path, required=True,
                     help="same, for method B; A - B is reported")
    ap.add_argument("--replicates", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    a_seeds = load_method(args.a_scored)
    b_seeds = load_method(args.b_scored)
    if len(a_seeds) != len(b_seeds):
        sys.exit(f"method A has {len(a_seeds)} training seeds, method B has {len(b_seeds)}")
    shared_items = sorted(set.intersection(*(set(d) for d in a_seeds + b_seeds)))
    if not shared_items:
        sys.exit("no knowledge_id is complete (all 6 views scored) across both methods and all seeds")
    n_seed, n_item = len(a_seeds), len(shared_items)

    def consistent_rate(data: list[dict[str, list[bool]]], item_subset: list[str]) -> float:
        vals = [v for d in data for kid in item_subset for v in d.get(kid, [])]
        return mean(vals) if vals else float("nan")

    observed_a = consistent_rate(a_seeds, shared_items)
    observed_b = consistent_rate(b_seeds, shared_items)
    observed_diff = 100 * (observed_a - observed_b)

    rng = random.Random(args.seed)
    diffs = []
    for _ in range(args.replicates):
        seed_positions = [rng.randrange(n_seed) for _ in range(n_seed)]
        item_indices = [rng.randrange(n_item) for _ in range(n_item)]  # shared across seed slots
        item_subset = [shared_items[i] for i in item_indices]
        a_sub = [a_seeds[p] for p in seed_positions]
        b_sub = [b_seeds[p] for p in seed_positions]
        diffs.append(100 * (consistent_rate(a_sub, item_subset) - consistent_rate(b_sub, item_subset)))
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs)) - 1]
    p_positive = mean(d > 0 for d in diffs)

    print(json.dumps({
        "shared_knowledge_items": n_item,
        "training_seeds": n_seed,
        "observed_consistent_a_pct": round(100 * observed_a, 4),
        "observed_consistent_b_pct": round(100 * observed_b, 4),
        "observed_diff_pp": round(observed_diff, 4),
        "bootstrap_95ci_pp": [round(lo, 4), round(hi, 4)],
        "p_diff_gt_0": round(p_positive, 4),
        "replicates": args.replicates,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
