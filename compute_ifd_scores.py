#!/usr/bin/env python3
"""Compute IFD (Instruction-Following Difficulty) scores for the 4,693 frozen
repair-probe knowledge items, using the base model (no training), on one NPU.

IFD(instruction, answer) = PPL(answer | instruction) / PPL(answer)
  = exp(mean_nll_conditioned - mean_nll_unconditioned)

Higher IFD = the instruction helps less in predicting the answer = harder /
more informative sample (Li et al., "From Quantity to Quality", NAACL 2024).
Read-only against the frozen V0_original views; writes only its own score file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("${XIAMEN_SCI_ROOT:-/workspace/xiamen_sci}"))
    ap.add_argument("--views", type=Path, default=Path(
        "analysis_outputs/repair_probe/repair_probe_views_qwen35_4b.jsonl"))
    ap.add_argument("--model", type=Path, default=Path("${MODEL_PATH:-/workspace/models/Qwen3.5-4B}"))
    ap.add_argument("--output", type=Path, required=True, help="jsonl: {knowledge_id, score}")
    ap.add_argument("--limit", type=int, default=0, help="for a quick smoke test; 0 = all items")
    args = ap.parse_args()

    root = args.root.resolve()
    views_path = args.views if args.views.is_absolute() else root / args.views
    rows = [r for r in read_jsonl(views_path) if r["view_id"] == "V0_original"]
    if len(rows) != 4693:
        sys.exit(f"expected 4693 V0_original rows, got {len(rows)}")
    if args.limit:
        rows = rows[: args.limit]

    import torch
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        sys.exit("no Ascend NPU visible; run inside a training pod with the Ascend env sourced")
    os.environ.setdefault("USE_HF", "1")
    from swift import TransformersEngine

    engine = TransformersEngine(
        str(args.model), torch_dtype=torch.bfloat16, device_map="auto", use_hf=True,
    )
    model = engine.model
    tokenizer = engine.tokenizer
    model.eval()
    device = next(model.parameters()).device

    def sequence_nll(prefix_ids: list[int], target_ids: list[int]) -> float:
        """Mean per-token NLL of target_ids, teacher-forced, conditioned on prefix_ids."""
        if not target_ids:
            return float("nan")
        ids = prefix_ids + target_ids
        input_ids = torch.tensor([ids], device=device)
        labels = torch.tensor([[-100] * len(prefix_ids) + target_ids], device=device)
        with torch.no_grad():
            out = model(input_ids=input_ids, labels=labels)
        return float(out.loss)

    results = []
    with open(args.output, "w", encoding="utf-8") as out_f:
        for i, row in enumerate(rows):
            messages = row["messages"]
            instruction = next(m["content"] for m in messages if m["role"] == "user")
            answer = next(m["content"] for m in messages if m["role"] == "assistant")
            instruction_ids = tokenizer(instruction, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
            if not answer_ids:
                continue
            nll_cond = sequence_nll(instruction_ids, answer_ids)
            nll_uncond = sequence_nll([], answer_ids)
            score = math.exp(nll_cond - nll_uncond)
            results.append(score)
            out_f.write(json.dumps({
                "knowledge_id": row["knowledge_id"], "score": score,
                "nll_conditioned": nll_cond, "nll_unconditioned": nll_uncond,
            }, ensure_ascii=False) + "\n")
            if (i + 1) % 200 == 0:
                out_f.flush()
                print(f"scored {i + 1}/{len(rows)}", flush=True)

    print(json.dumps({
        "scored_items": len(results),
        "mean_ifd": sum(results) / len(results) if results else None,
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
