"""Experiment 13 — Path-Norm Budget.

Path expansion of an L-layer attention-only transformer's residual-stream
->logit map produces terms of length 1 (direct embedding -> unembedding)
through length L+1 (L heads chained via OV).

We measure each path's "interpretable mass" by the Frobenius norm of its
parameter matrix:

    length 1:        ||W_E @ W_U||_F
    length 2 (head h, layer L):
                     ||W_E @ W_OV[L, h] @ W_U||_F
    length 3 (h0 in L0, h1 in L1):
                     ||W_E @ W_OV[L0, h0] @ W_OV[L1, h1] @ W_U||_F
    length k (chain of k-1 heads in causal-allowed layers):
                     ||W_E @ W_OV[...] @ W_U||_F

We sum all norms within each length and plot the share of mass per length
across attn-only-2l, attn-only-3l, attn-only-4l.

These norms ignore attention coefficients (which depend on input);
they measure parameter-space *capacity* per path, the right view for
"is depth k actually being used".
"""
from __future__ import annotations

import itertools
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR, savefig  # noqa: E402

MODELS = ["attn-only-2l", "attn-only-3l", "attn-only-4l"]


def precompute_outer(model):
    """Precompute small d×d Gram matrices so we never materialise the V×V product.

        G_E = W_E^T W_E   ∈ R^{d×d}
        G_U = W_U W_U^T   ∈ R^{d×d}

    Then for any inner d×d matrix M,
        ||W_E M W_U||_F^2 = trace((W_E M W_U)^T (W_E M W_U))
                          = trace(W_U^T M^T G_E M W_U)
                          = trace(M^T G_E M G_U)
    which costs four d×d matmuls and a trace.
    """
    W_E = model.W_E.float()
    W_U = model.W_U.float()
    G_E = W_E.T @ W_E
    G_U = W_U @ W_U.T
    return G_E, G_U


def fro_inner(M: torch.Tensor, G_E: torch.Tensor, G_U: torch.Tensor) -> float:
    """sqrt(trace(M^T G_E M G_U))."""
    val = torch.trace(M.T @ G_E @ M @ G_U)
    val = torch.clamp(val, min=0.0)
    return float(torch.sqrt(val))


def fro_path_norm(model, layer_chain: tuple[int, ...], head_chain: tuple[int, ...],
                  G_E: torch.Tensor, G_U: torch.Tensor) -> float:
    """||W_E @ W_OV[L_1, h_1] @ ... @ W_OV[L_k, h_k] @ W_U||_F via the trace trick.

    In TL row-vector convention, residual r flows as
        r @ W_OV[L_1] @ W_OV[L_2] @ ... @ W_OV[L_k]
    so the path's left-to-right operator is M = W_OV[L_1] @ ... @ W_OV[L_k]
    (post-multiply on each iteration).
    """
    M = torch.eye(model.cfg.d_model, device=G_E.device)
    for layer, head in zip(layer_chain, head_chain):
        W_OV = model.W_V[layer, head].float() @ model.W_O[layer, head].float()
        M = M @ W_OV
    return fro_inner(M, G_E, G_U)


def length1_norm(model) -> float:
    """||W_E @ W_U||_F via the trace trick: sqrt(trace(G_E G_U))."""
    G_E, G_U = precompute_outer(model)
    return float(torch.sqrt(torch.clamp(torch.trace(G_E @ G_U), min=0.0)))


def all_strict_chains(n_layers: int, n_heads: int, k: int):
    """Iterate over all causal layer chains of length k and head choices.

    A chain of length k consists of k strictly-increasing layer indices in
    [0, n_layers) and an arbitrary head per layer.
    """
    for layers in itertools.combinations(range(n_layers), k):
        for heads in itertools.product(range(n_heads), repeat=k):
            yield layers, heads


def main() -> None:
    print(f"[exp13] device: {device()}")
    summary_rows = []
    per_path_rows = []

    for name in MODELS:
        model = load(name)
        n_layers = model.cfg.n_layers
        n_heads = model.cfg.n_heads
        max_path_length = n_layers + 1
        print(f"\n[exp13] === {name}: n_layers={n_layers} n_heads={n_heads} ===")

        G_E, G_U = precompute_outer(model)

        # length 1
        n1 = length1_norm(model)
        summary_rows.append({"model": name, "path_length": 1, "n_paths": 1, "total_fro_norm": n1})
        per_path_rows.append({"model": name, "path_length": 1, "layers": "[]", "heads": "[]", "fro_norm": n1})
        print(f"  length 1  norm = {n1:.2f}  (1 path)")

        # length k (k >= 2): k-1 heads chained
        for k in range(2, max_path_length + 1):
            n_chained = k - 1
            total = 0.0
            count = 0
            for layers, heads in all_strict_chains(n_layers, n_heads, n_chained):
                fro = fro_path_norm(model, layers, heads, G_E, G_U)
                total += fro
                count += 1
                per_path_rows.append({"model": name, "path_length": k,
                                      "layers": str(layers), "heads": str(heads),
                                      "fro_norm": fro})
            summary_rows.append({"model": name, "path_length": k,
                                 "n_paths": count, "total_fro_norm": total})
            print(f"  length {k}  norm = {total:.2f}  ({count} paths)")

    summary = pd.DataFrame(summary_rows)
    pd.DataFrame(per_path_rows).to_csv(os.path.join(DATA_DIR, "exp13_path_norms_per_path.csv"), index=False)
    csv = os.path.join(DATA_DIR, "exp13_path_norm_budget.csv")
    summary.to_csv(csv, index=False)
    print(f"\n[exp13] wrote {csv}")

    # bar plot of share-per-length
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    xs = sorted({r["path_length"] for r in summary_rows})
    for i, name in enumerate(MODELS):
        sub = summary[summary["model"] == name].set_index("path_length")
        total = sub["total_fro_norm"].sum()
        shares = [sub["total_fro_norm"].get(L, 0.0) / total if total > 0 else 0.0
                  for L in xs]
        offs = (i - 1) * width
        ax.bar([x + offs for x in xs], shares, width=width, label=name)
    ax.set_xlabel("path length")
    ax.set_ylabel("share of total Frobenius norm")
    ax.set_xticks(xs)
    ax.legend()
    ax.set_title("Exp 13 — Path-norm budget per path length")
    path = savefig(fig, "exp13_path_norm_budget")
    plt.close(fig)
    print(f"[exp13] wrote {path}")


if __name__ == "__main__":
    main()
