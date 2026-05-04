"""Experiment 16 — Fuzzy / Generalized Induction.

Olsson et al. 2022 argue induction heads handle approximate matches, not
just exact-token copying. We test the top induction head (L1 H6 on
attn-only-2l) on prompt families where the second occurrence is a near
match rather than exact.

For each family we measure
  (a) the head's attention from the *target* position (the position whose
      next-token prediction is the test) back to the *expected source*,
  (b) the head's per-token logit effect on the expected continuation.

These small attention-only checkpoints will fail at most fuzzy variants
(they're tiny, English-only, no MLPs); the experiment is the harness
itself plus baseline numbers, not a triumphant positive result.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR  # noqa: E402

LAYER, HEAD = 1, 6


@dataclass
class FuzzyPrompt:
    name: str
    text: str           # full prompt up to the model's "next prediction" position
    expected: str       # the expected next-token continuation (string)
    target_idx: int = -1   # position to measure attention from (default = last)
    src_match: str = ""    # substring whose first token-position is the "source" we hope is attended to
    notes: str = ""


PROMPTS: list[FuzzyPrompt] = [
    FuzzyPrompt(
        name="exact_copy",
        text="The capital of France is Paris. The capital of France is",
        expected=" Paris",
        src_match=" Paris",
    ),
    FuzzyPrompt(
        name="capitalization",
        text='John said "hello". john said "',
        expected="hello",
        src_match='hello"',  # the first occurrence
        notes="case-shifted name + lowercased close-quote target",
    ),
    FuzzyPrompt(
        name="synonym_cat_feline",
        text="The cat sat on the mat. The feline sat on the",
        expected=" mat",
        src_match=" mat",
        notes="needs synonym-fuzzy match cat <-> feline",
    ),
    FuzzyPrompt(
        name="translation_dog_chien",
        text="dog : chien, cat : chat, dog :",
        expected=" chien",
        src_match=" chien",
        notes="needs cross-lingual identity",
    ),
    FuzzyPrompt(
        name="type_shift",
        text="apple is a fruit. orange is a",
        expected=" fruit",
        src_match=" fruit",
        notes="needs class-of-X induction",
    ),
]


@torch.no_grad()
def measure(model, layer: int, head: int, p: FuzzyPrompt) -> dict:
    tok = model.tokenizer
    text = p.text
    ids = tok.encode(text, add_special_tokens=False)
    tokens = torch.tensor(ids, device=device()).unsqueeze(0)  # [1, seq]

    # Find a candidate "source" position: first occurrence of src_match's first token.
    src_id = tok.encode(p.src_match, add_special_tokens=False)[0] if p.src_match else None
    src_pos = -1
    if src_id is not None:
        for i, t in enumerate(ids):
            if t == src_id:
                src_pos = i
                break

    target_idx = p.target_idx if p.target_idx >= 0 else len(ids) - 1

    # run with cache and per-head result
    model.set_use_attn_result(True)
    try:
        logits, cache = model.run_with_cache(tokens, return_type="logits")
    finally:
        model.set_use_attn_result(False)

    attn = cache["pattern", layer][0, head]      # [seq, seq]
    attn_to_src = float(attn[target_idx, src_pos]) if src_pos >= 0 else float("nan")

    # logit-effect of this head at the target position on the expected next token
    expected_id = tok.encode(p.expected, add_special_tokens=False)[0]
    res = cache["result", layer][0, target_idx, head]  # [d_model]
    logit_effect = float((res @ model.W_U)[expected_id])

    # what the model would actually predict (top-1 next token)
    pred_id = int(logits[0, target_idx].argmax())
    pred_str = tok.decode([pred_id])
    expected_str = p.expected
    rank = int((logits[0, target_idx] > logits[0, target_idx, expected_id]).sum())  # 0 means top-1

    return {
        "name": p.name,
        "text": text,
        "expected": expected_str,
        "target_idx": target_idx,
        "src_pos": src_pos,
        "attn_target_to_src": attn_to_src,
        "logit_effect": logit_effect,
        "model_top1_next": pred_str,
        "expected_rank": rank,
        "notes": p.notes,
    }


def main() -> None:
    print(f"[exp16] device: {device()}")
    model = load("attn-only-2l")
    rows = []
    for p in PROMPTS:
        row = measure(model, LAYER, HEAD, p)
        rows.append(row)
        print(f"\n[{row['name']}]  expected: {row['expected']!r}  model top-1: {row['model_top1_next']!r}  "
              f"(rank of expected = {row['expected_rank']})")
        print(f"   attn[target -> src] = {row['attn_target_to_src']:.3f}   "
              f"head logit-effect on expected = {row['logit_effect']:+.3f}")
        if row["notes"]:
            print(f"   note: {row['notes']}")

    csv = os.path.join(DATA_DIR, "exp16_fuzzy_induction.csv")
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"\n[exp16] wrote {csv}")


if __name__ == "__main__":
    main()
