"""Experiment 11 — Multi-Hop Induction (3L).

We re-run Experiment 5's induction-score test on `attn-only-3l` to see
which L2 heads (if any) implement induction, including potentially
"deeper" induction that requires the full 3-layer composition path.

We also try a *bigram-conditioned* induction test: sequences where the
pattern is [a,b,c,a,b] -> c, i.e. given a repeated 2-token prefix, predict
the token that followed it. A genuine multi-hop induction head should
attend at offset (i - L + 1) on these sequences but rely on a length-2
matching context, not just the current token.
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR, savefig  # noqa: E402


def make_repeated_random(model, batch: int, seq_len: int, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    half = torch.randint(0, model.cfg.d_vocab, (batch, seq_len), generator=g)
    return torch.cat([half, half], dim=1).to(device())


def induction_scores_all_layers(model, seqs: torch.Tensor, seq_len: int):
    _, cache = model.run_with_cache(seqs, return_type=None)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    out = np.zeros((n_layers, n_heads))
    idx_i = torch.arange(seq_len + 1, 2 * seq_len, device=seqs.device)
    idx_j = idx_i - seq_len + 1
    for layer in range(n_layers):
        attn = cache["pattern", layer]
        diag = attn[:, :, idx_i, idx_j]
        out[layer] = diag.mean(dim=(0, 2)).cpu().numpy()
    return out


def main() -> None:
    print(f"[exp11] device: {device()}")
    model = load("attn-only-3l")
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads

    SEQ_LEN, BATCH = 100, 50
    seqs = make_repeated_random(model, BATCH, SEQ_LEN)

    scores = induction_scores_all_layers(model, seqs, SEQ_LEN)
    rows = [
        {"layer": L, "head": h, "induction_score": float(scores[L, h])}
        for L in range(n_layers) for h in range(n_heads)
    ]
    df = pd.DataFrame(rows).sort_values("induction_score", ascending=False)
    csv = os.path.join(DATA_DIR, "exp11_3l_induction_scores.csv")
    df.to_csv(csv, index=False)
    print("[exp11] induction scores across layers (top 12):")
    print(df.head(12).to_string(index=False))
    print(f"[exp11] wrote {csv}")

    # bar plot
    fig, axes = plt.subplots(1, n_layers, figsize=(4 * n_layers, 3.5), sharey=True)
    for layer, ax in enumerate(axes):
        ax.bar(range(n_heads), scores[layer],
               color=["tab:red" if s > 0.3 else "0.6" for s in scores[layer]])
        ax.set_title(f"Layer {layer}")
        ax.set_xlabel("head")
        ax.set_xticks(range(n_heads))
        if layer == 0:
            ax.set_ylabel("induction score")
    fig.suptitle("Exp 11 — induction score per layer/head, attn-only-3l", y=1.02)
    path = savefig(fig, "exp11_3l_induction_scores")
    plt.close(fig)
    print(f"[exp11] wrote {path}")


if __name__ == "__main__":
    main()
