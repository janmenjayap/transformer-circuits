"""Experiment 9 — Virtual Attention Heads (V-composition path).

A 2L attention-only model expands into the original heads plus one
"virtual head" per (L0, L1) pair via the V-composition path:

    Virtual OV[h0, h1] = W_OV[L1, h1] @ W_OV[L0, h0]                 (acts on residuals)
    Virtual OV in token space = W_E @ W_OV[L0, h0] @ W_OV[L1, h1] @ W_U

We compute the eigenvalue copying score (Exp 2 trick) for each virtual
head and rank them; an interpretable virtual head should score well above
the random-baseline.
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


def virtual_eigvals(model, h0: int, h1: int) -> np.ndarray:
    """Eigenvalues of the virtual head OV in token space.

    M = W_E @ W_OV[0,h0] @ W_OV[1,h1] @ W_U
        = W_E @ W_V[0,h0] @ W_O[0,h0] @ W_V[1,h1] @ W_O[1,h1] @ W_U
    M is [V, V] but rank ≤ d_head, so use M = AB with
        A = W_E @ W_V[0,h0]                 # [V, d_head]
        B = W_O[0,h0] @ W_V[1,h1] @ W_O[1,h1] @ W_U   # [d_head, V]
    eig(AB)_nz = eig(BA), and BA is [d_head, d_head].
    """
    W_E = model.W_E.float()
    W_U = model.W_U.float()
    W_V0 = model.W_V[0, h0].float()
    W_O0 = model.W_O[0, h0].float()
    W_V1 = model.W_V[1, h1].float()
    W_O1 = model.W_O[1, h1].float()

    A = W_E @ W_V0                              # [V, d_head]
    B = W_O0 @ W_V1 @ W_O1 @ W_U                # [d_head, V]
    BA = B @ A                                  # [d_head, d_head]
    return torch.linalg.eigvals(BA).cpu().numpy()


def copying_score(eigs: np.ndarray) -> float:
    pos = float(eigs.real[eigs.real > 0].sum())
    den = float(np.abs(eigs).sum())
    return pos / den if den > 1e-12 else 0.0


def main() -> None:
    print(f"[exp09] device: {device()}")
    model = load("attn-only-2l")
    n = model.cfg.n_heads

    rows = []
    for h0 in range(n):
        for h1 in range(n):
            eigs = virtual_eigvals(model, h0, h1)
            cs = copying_score(eigs)
            rows.append({"h0_layer0": h0, "h1_layer1": h1, "virtual_copying_score": cs})

    df = pd.DataFrame(rows).sort_values("virtual_copying_score", ascending=False)
    csv = os.path.join(DATA_DIR, "exp09_virtual_copying.csv")
    df.to_csv(csv, index=False)
    print("[exp09] top-10 virtual heads by copying score:")
    print(df.head(10).to_string(index=False))
    print(f"[exp09] wrote {csv}")

    # heatmap
    mat = np.zeros((n, n))
    for r in rows:
        mat[r["h0_layer0"], r["h1_layer1"]] = r["virtual_copying_score"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(mat, cmap="viridis", origin="lower", vmin=0, vmax=max(0.5, mat.max() * 1.05))
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xlabel("layer-1 head h1")
    ax.set_ylabel("layer-0 head h0")
    ax.set_title("Exp 9 — virtual-head OV copying score, attn-only-2l")
    for h0 in range(n):
        for h1 in range(n):
            if mat[h0, h1] > 0.5:
                ax.text(h1, h0, f"{mat[h0, h1]:.2f}", ha="center", va="center",
                        color="white", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path = savefig(fig, "exp09_virtual_copying")
    plt.close(fig)
    print(f"[exp09] wrote {path}")


if __name__ == "__main__":
    main()
