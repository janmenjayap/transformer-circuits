"""Experiment 5 — Induction-Head Behavioral Score.

Generate B random sequences of length L, concatenate each with itself to
length 2L. For an induction head, on the second half (positions L..2L-1),
attention should land at offset (i - L + 1), i.e. one past the previous
occurrence of the current token. We measure

    induction_score[layer, head] = mean over i in [L+1, 2L-1] of
                                   attention_pattern[batch, head, i, i - L + 1]

then identify the top induction head(s) for use in Experiments 6 and 7.

Cross-check: the top induction head should also be one of the high
K-composition pairs from Experiment 4 (it K-composes with a previous-token
head in layer 0).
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

BATCH = 50      # number of random sequences
SEQ_LEN = 100   # half-length; total seq is 2 * SEQ_LEN
SEED = 0


def make_repeated_random(model, batch: int, seq_len: int, seed: int = 0) -> torch.Tensor:
    """Generate B sequences of [random L tokens || same L tokens]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    vocab = model.cfg.d_vocab
    half = torch.randint(0, vocab, (batch, seq_len), generator=g)
    full = torch.cat([half, half], dim=1)  # [B, 2L]
    return full.to(device())


def main() -> None:
    print(f"[exp05] device: {device()}")
    model = load("attn-only-2l")
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    seq_len = SEQ_LEN
    print(f"[exp05] n_layers={n_layers}, n_heads={n_heads}, seq_len={2*seq_len}")

    seqs = make_repeated_random(model, BATCH, seq_len, SEED)

    # Caches all activations; we want hook_pattern at every layer.
    _, cache = model.run_with_cache(seqs, return_type="loss")

    # Range of destination positions on which to score induction.
    # Start at L+1 so we always have a "previous occurrence + 1" position
    # strictly inside the second half; end at 2L-1 inclusive.
    dest_lo, dest_hi = seq_len + 1, 2 * seq_len  # python-exclusive upper

    rows = []
    induction_scores = np.zeros((n_layers, n_heads))
    for layer in range(n_layers):
        attn = cache["pattern", layer]  # [B, n_heads, seq, seq]
        # for each i in [dest_lo, dest_hi), j = i - seq_len + 1
        idxs_i = torch.arange(dest_lo, dest_hi, device=attn.device)
        idxs_j = idxs_i - seq_len + 1
        # gather attn[:, :, idxs_i, idxs_j]
        diag = attn[:, :, idxs_i, idxs_j]  # [B, n_heads, n_dest]
        head_score = diag.mean(dim=(0, 2)).cpu().numpy()  # [n_heads]
        induction_scores[layer] = head_score
        for h, s in enumerate(head_score):
            rows.append({"layer": layer, "head": h, "induction_score": float(s)})

    df = pd.DataFrame(rows).sort_values("induction_score", ascending=False)
    csv = os.path.join(DATA_DIR, "exp05_induction_scores.csv")
    df.to_csv(csv, index=False)
    print(f"\n[exp05] induction scores (sorted):")
    print(df.to_string(index=False))
    print(f"\n[exp05] wrote {csv}")

    # Bar plot per layer
    fig, axes = plt.subplots(1, n_layers, figsize=(4 * n_layers, 3.5), sharey=True)
    if n_layers == 1:
        axes = [axes]
    for layer, ax in enumerate(axes):
        scores = induction_scores[layer]
        ax.bar(range(n_heads), scores, color=["tab:red" if s > 0.3 else "0.6" for s in scores])
        ax.set_title(f"Layer {layer} induction scores")
        ax.set_xlabel("head")
        ax.set_xticks(range(n_heads))
        if layer == 0:
            ax.set_ylabel("mean attention[i, i-L+1] (i in second half)")
        ax.axhline(1.0 / (2 * seq_len), ls="--", lw=1, color="k", alpha=0.5,
                   label="uniform attention floor")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Exp 5 — Induction-head behavioral score, attn-only-2l", y=1.03)
    path = savefig(fig, "exp05_induction_scores_2l")
    plt.close(fig)
    print(f"[exp05] wrote {path}")

    # Save the top induction head (layer, head) for downstream experiments.
    top = df.iloc[0]
    print(f"\n[exp05] top induction head: L{int(top['layer'])} H{int(top['head'])} "
          f"(induction score = {top['induction_score']:.3f})")


if __name__ == "__main__":
    main()
