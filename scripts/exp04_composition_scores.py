"""Experiment 4 — Two-Layer Q/K/V Composition Scores.

For each pair (h0 in layer 0, h1 in layer 1) and each input matrix M of h1
(M ∈ {W_Q, W_K, W_V}[1, h1]) and h0's OV output W_OV[0, h0] = W_V[0, h0] @ W_O[0, h0],

    comp(M, W_OV) = ||M^T W_OV||_F / (||M||_F ||W_OV||_F)

bounded in [0, 1]. Frobenius norm is invariant under transpose so the
TransformerLens convention ([d_model, d_head] for W_Q/W_K/W_V) produces the
same score as the paper's notation up to an overall transpose.

Heads with high K-composition with a layer-0 "previous-token" head are the
induction-head candidates per Section 5 of the framework paper.

Random-Gaussian baseline: for each (h0, h1, kind) we resample the input
matrix M and W_OV from the same shape and report the mean+/-std composition
score, so the actual scores can be flagged as significant or noise.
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

KINDS = ["Q", "K", "V"]
N_BASELINE_SAMPLES = 50


def comp_score(input_mat: torch.Tensor, ov_mat: torch.Tensor) -> float:
    """Composition score for residual-row TransformerLens convention.

    Paper formula: c(W_K, W_OV) = ||W_K @ W_OV||_F / (||W_K||_F * ||W_OV||_F)
    where paper W_K is [d_head, d] and paper W_OV is [d, d] (column-vector resid).

    In TL (row-vector resid), TL_W_K = paper_W_K.T and TL_W_OV = paper_W_OV.T,
    so paper(W_K @ W_OV) = (TL_W_OV @ TL_W_K).T  and Frobenius is
    transpose-invariant. The correct TL formula is therefore

        c = ||W_OV @ W_K||_F / (||W_K||_F * ||W_OV||_F).

    `input_mat` is TL W_Q/W_K/W_V (shape [d, d_head]) and `ov_mat` is the L0
    OV matrix W_V @ W_O (shape [d, d]).
    """
    num = torch.linalg.norm(ov_mat @ input_mat)
    denom = torch.linalg.norm(input_mat) * torch.linalg.norm(ov_mat)
    return float(num / denom) if denom > 1e-12 else 0.0


def random_baseline(input_shape, ov_shape, n_samples: int = N_BASELINE_SAMPLES, dev=None):
    """Mean / std of composition score for two Gaussian matrices."""
    dev = dev or device()
    scores = []
    for _ in range(n_samples):
        M = torch.randn(*input_shape, device=dev)
        W = torch.randn(*ov_shape, device=dev)
        scores.append(comp_score(M, W))
    return float(np.mean(scores)), float(np.std(scores))


def main() -> None:
    print(f"[exp04] device: {device()}")
    model = load("attn-only-2l")
    n_heads = model.cfg.n_heads
    print(f"[exp04] n_heads = {n_heads}")

    # Stack OV matrices for layer 0
    W_OV0 = torch.stack(
        [model.W_V[0, h].float() @ model.W_O[0, h].float() for h in range(n_heads)]
    )  # [n_heads, d_model, d_model]

    score_mats = {k: np.zeros((n_heads, n_heads)) for k in KINDS}
    rows = []

    for kind in KINDS:
        W_in1 = getattr(model, f"W_{kind}")[1].float()  # [n_heads, d_model, d_head]
        for h0 in range(n_heads):
            for h1 in range(n_heads):
                s = comp_score(W_in1[h1], W_OV0[h0])
                score_mats[kind][h0, h1] = s
                rows.append({"kind": kind, "h0_layer0": h0, "h1_layer1": h1, "score": s})

    # Random Gaussian baseline (one number per kind, since shapes are identical for all heads).
    base = {}
    for kind in KINDS:
        m_shape = tuple(getattr(model, f"W_{kind}")[1, 0].shape)
        ov_shape = tuple(W_OV0[0].shape)
        base_mean, base_std = random_baseline(m_shape, ov_shape)
        base[kind] = (base_mean, base_std)
        print(f"[exp04] random baseline {kind}-comp: {base_mean:.4f} ± {base_std:.4f}")

    df = pd.DataFrame(rows)
    csv = os.path.join(DATA_DIR, "exp04_composition_scores.csv")
    df.to_csv(csv, index=False)
    print(f"[exp04] wrote {csv}")

    # Heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, kind in zip(axes, KINDS):
        m = score_mats[kind]
        bmean, bstd = base[kind]
        # vmax: a hair above max so the colorbar is informative
        vmax = max(0.05, m.max() * 1.05)
        im = ax.imshow(m, cmap="viridis", vmin=0.0, vmax=vmax, origin="lower")
        ax.set_title(f"{kind}-composition\nbaseline {bmean:.3f}±{bstd:.3f}")
        ax.set_xlabel("layer-1 head h1")
        ax.set_ylabel("layer-0 head h0")
        ax.set_xticks(range(n_heads))
        ax.set_yticks(range(n_heads))
        # annotate cells whose score > baseline_mean + 3*std
        thr = bmean + 3 * bstd
        for h0 in range(n_heads):
            for h1 in range(n_heads):
                if m[h0, h1] > thr:
                    ax.text(h1, h0, f"{m[h0, h1]:.2f}", ha="center", va="center", color="white", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Exp 4 — Composition scores, attn-only-2l (cells > 3σ over random baseline annotated)", y=1.02)
    path = savefig(fig, "exp04_composition_scores_2l")
    plt.close(fig)
    print(f"[exp04] wrote {path}")


if __name__ == "__main__":
    main()
