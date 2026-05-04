"""Experiment 1 — Zero-Layer Transformer = Bigram Model.

The 0-layer "model" collapses to logits = W_U^T W_E^T x = (W_E W_U) row,
i.e. row j of B := W_E @ W_U gives the direct-path log-bigram-style scores
for source token j.

Convention here: B has shape [d_vocab, d_vocab]; B[j, i] is the contribution
to logit-of-token-i when the source token is j. Top destinations for source
token j are the largest entries of row B[j, :].

Since there's no pretrained 0L checkpoint, we use the (W_E, W_U) of the 1L
model — these are the direct-path components of its residual-stream → logit
map, and produce the same kind of bigram structure the framework paper
demonstrates with a freshly-trained 0L model.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import torch
from tqdm import tqdm

# allow `python scripts/exp01_bigram.py` to find the circuits package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR  # noqa: E402

SOURCE_TOKENS = [
    " Barack",
    " New",
    " Mr",
    " once",
    " happy",
    " United",
    " Sherlock",
    " Donald",
    " electric",
    " banana",
]

TOPK = 5


def main() -> None:
    print(f"[exp01] device: {device()}")
    model = load("attn-only-1l")
    tok = model.tokenizer

    W_E = model.W_E  # [d_vocab, d_model]
    W_U = model.W_U  # [d_model, d_vocab]
    print(f"[exp01] W_E: {tuple(W_E.shape)}  W_U: {tuple(W_U.shape)}")

    rows = []
    for src in tqdm(SOURCE_TOKENS, desc="bigram top-k"):
        ids = tok.encode(src, add_special_tokens=False)
        if len(ids) != 1:
            print(f"[exp01] WARN: {src!r} tokenises to {ids}; using first sub-token")
        src_id = ids[0]

        # B[j, :] = W_E[j, :] @ W_U
        logits = W_E[src_id] @ W_U  # [d_vocab]
        topk = torch.topk(logits, TOPK)

        for rank, (val, idx) in enumerate(
            zip(topk.values.tolist(), topk.indices.tolist()), start=1
        ):
            tok_str = tok.decode([idx])
            rows.append(
                {
                    "source": src,
                    "source_id": src_id,
                    "rank": rank,
                    "destination": tok_str,
                    "destination_id": idx,
                    "score": val,
                }
            )

    df = pd.DataFrame(rows)
    csv = os.path.join(DATA_DIR, "exp01_bigram_topk.csv")
    df.to_csv(csv, index=False)
    print(f"\n[exp01] wrote {csv}")

    # human-readable dump
    print("\n=== top-{k} bigram destinations ===".format(k=TOPK))
    for src in SOURCE_TOKENS:
        sub = df[df["source"] == src]
        dests = ", ".join(f"{r['destination']!r}" for _, r in sub.iterrows())
        print(f"  {src!r:14} -> {dests}")


if __name__ == "__main__":
    main()
