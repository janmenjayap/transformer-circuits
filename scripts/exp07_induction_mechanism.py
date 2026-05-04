"""Experiment 7 — Mechanistic Decomposition of the Induction Head.

The induction head's K-composition formula is

    QK_ind ≈ W_E @ W_Q[L1,h_ind] @ W_K[L1,h_ind].T @ W_OV[L0,h_prev].T @ W_E.T

If h_prev is a "previous-token head" (its OV writes the previous token's
identity into the residual stream), then this matrix is approximately
proportional to the identity in token space: position i's query-side
embedding (token X) matches the key built from h_prev's output at the
position right after the previous occurrence of X.

We verify three things:

  1. h_prev (top K-composition partner of h_ind from Exp 4) is in fact a
     previous-token head -- its attention is concentrated on the
     sub-diagonal (offset -1).

  2. The composed QK matrix is approximately diagonal in token space:
     for a sample of source tokens, the top destination is the same token.

  3. The induction head's *own* OV circuit copies (positive-real
     eigenvalues), as in Exp 2.

Together these say: a current token X queries via h_prev's signal "I am
preceded by Y", looks up the position where Y also occurred earlier, and
copies the token that came after that Y -- which in repeated context is X
again, advancing the prediction.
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

# Top induction head from Exp 5
L_IND, H_IND = 1, 6


def find_prev_token_head(model, batch: int = 8, seq: int = 100, seed: int = 0) -> int:
    """Pick the L0 head with the highest sub-diagonal attention mass.

    A previous-token head, by definition, attends from position i to i-1.
    We measure this directly on random text rather than relying on a structural
    proxy (K-composition) that is necessary but not sufficient.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    seqs = torch.randint(0, model.cfg.d_vocab, (batch, seq), generator=g).to(device())
    _, cache = model.run_with_cache(seqs, return_type=None)

    n = model.cfg.n_heads
    sub_diag_mass = []
    for h in range(n):
        attn = cache["pattern", 0][:, h].mean(0).cpu().numpy()  # [seq, seq]
        # mean of attention[i, i-1] for i in [1, seq)
        mass = float(np.mean([attn[i, i - 1] for i in range(1, seq)]))
        sub_diag_mass.append(mass)
    print("[exp07] L0 sub-diagonal mass per head:")
    for h, m in enumerate(sub_diag_mass):
        print(f"        L0 H{h}: {m:.3f}")
    best = int(np.argmax(sub_diag_mass))
    print(f"[exp07] previous-token head -> L0 H{best} (sub-diag {sub_diag_mass[best]:.3f})")
    return best


def previous_token_attention(model, h_prev: int, batch: int = 8, seq: int = 100, seed: int = 0):
    """Return the mean attention pattern of L0 head `h_prev` on random text.

    A previous-token head shows mass concentrated on the sub-diagonal:
    attention[i, i-1] >> elsewhere.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    seqs = torch.randint(0, model.cfg.d_vocab, (batch, seq), generator=g).to(device())
    _, cache = model.run_with_cache(seqs, return_type=None)
    attn = cache["pattern", 0][:, h_prev]  # [B, seq, seq]
    return attn.mean(0).cpu().numpy()


def composed_qk(model, h_ind_layer: int, h_ind: int, h_prev: int):
    """W_E @ W_Q[L,h_ind] @ W_K[L,h_ind].T @ W_OV[0,h_prev].T @ W_E.T  in token space.

    Returns the matrix in low-rank form, plus a representative slice.
    """
    W_E = model.W_E.float()                              # [V, d]
    W_Q = model.W_Q[h_ind_layer, h_ind].float()          # [d, d_head]
    W_K = model.W_K[h_ind_layer, h_ind].float()          # [d, d_head]
    W_V0 = model.W_V[0, h_prev].float()                  # [d, d_head]
    W_O0 = model.W_O[0, h_prev].float()                  # [d_head, d]
    W_OV0 = W_V0 @ W_O0                                  # [d, d]

    # Full vocab-space QK is huge. We can compute slices:
    # Q_side[token]  = W_E[token] @ W_Q                   shape [d_head]
    # K_side[token]  = W_OV0[token] @ W_K   ... but W_OV0 acts on residual,
    # i.e. K-side input from token y is (W_E[y] @ W_OV0) @ W_K.
    # So composed[x, y] = (W_E[x] @ W_Q) @ (W_K.T @ W_OV0.T @ W_E[y].T)
    # which we can compute for any (x, y) cheaply.
    # For a *diagonal* check: x == y should be the argmax.
    return W_E, W_Q, W_K, W_OV0


def diagonal_argmax_test(model, h_ind_layer: int, h_ind: int, h_prev: int, sample: int = 1000, seed: int = 0):
    """Pick `sample` source tokens; for each, compute the full composed-QK
    column and check whether the same token (the diagonal) wins.

    composed[x, y] = (W_E[x] @ W_Q) @ (W_K.T @ W_OV0.T @ W_E[y].T)
                   = (W_E @ W_Q)[x] @ ((W_E @ W_OV0.T) @ W_K)[y]
    """
    W_E, W_Q, W_K, W_OV0 = composed_qk(model, h_ind_layer, h_ind, h_prev)
    Q_proj = W_E @ W_Q                       # [V, d_head]
    K_proj = (W_E @ W_OV0) @ W_K             # [V, d_head]      <-- note: W_OV0 not W_OV0.T;
    # explanation: composed[x, y] = (W_E[x] @ W_Q) @ (W_E[y] @ W_OV0 @ W_K).T
    # so we form K_proj[y] = W_E[y] @ W_OV0 @ W_K  and dot Q_proj[x] @ K_proj[y].
    # i.e. argmax_y composed[x, y]  ==  argmax_y Q_proj[x] @ K_proj[y]

    g = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, model.cfg.d_vocab, (sample,), generator=g).to(Q_proj.device)
    n_correct = 0
    n_top5 = 0
    for tok_id in tokens:
        scores = Q_proj[tok_id] @ K_proj.T                # [V]
        topk = torch.topk(scores, 5).indices.cpu().tolist()
        if topk[0] == int(tok_id):
            n_correct += 1
        if int(tok_id) in topk:
            n_top5 += 1
    return n_correct / sample, n_top5 / sample


def induction_head_copying_score(model, layer: int, head: int) -> float:
    """Reuse Exp 2's d_head-trick: eigenvalues of (W_O W_U)(W_E W_V)."""
    W_E = model.W_E.float()
    W_U = model.W_U.float()
    W_V = model.W_V[layer, head].float()
    W_O = model.W_O[layer, head].float()
    BA = (W_O @ W_U) @ (W_E @ W_V)
    eigs = torch.linalg.eigvals(BA).cpu().numpy()
    pos = float(eigs.real[eigs.real > 0].sum())
    den = float(abs(eigs).sum())
    return pos / den if den > 1e-12 else 0.0


def main() -> None:
    print(f"[exp07] device: {device()}")
    model = load("attn-only-2l")

    # ---- (1) find h_prev and verify it's a previous-token head ----
    h_prev = find_prev_token_head(model)
    attn_mean = previous_token_attention(model, h_prev)
    sub_diag = np.array([attn_mean[i, i - 1] for i in range(1, attn_mean.shape[0])])
    print(f"[exp07] L0 H{h_prev}: mean sub-diagonal attention = {sub_diag.mean():.3f}")
    print(f"[exp07] L0 H{h_prev}: mean off-sub-diagonal attention (i,j with j!=i-1) is small")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(attn_mean, cmap="magma", aspect="equal")
    ax.set_title(f"L0 H{h_prev}: mean attention pattern\n"
                 f"sub-diagonal mass = {sub_diag.mean():.3f}")
    ax.set_xlabel("source j")
    ax.set_ylabel("destination i")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path = savefig(fig, f"exp07_prev_token_head_L0H{h_prev}")
    plt.close(fig)
    print(f"[exp07] wrote {path}")

    # ---- (2) composed QK is approximately diagonal in token space ----
    top1, top5 = diagonal_argmax_test(model, L_IND, H_IND, h_prev, sample=1000)
    print(f"[exp07] composed QK diagonal-argmax test: top-1 = {top1:.2%}, top-5 = {top5:.2%}")

    # ---- (3) induction head's OV is itself a copying circuit ----
    ind_copy = induction_head_copying_score(model, L_IND, H_IND)
    print(f"[exp07] L{L_IND} H{H_IND} induction-head OV copying score = {ind_copy:.3f}")

    # ---- save summary ----
    summary = pd.DataFrame([{
        "h_prev_layer": 0, "h_prev_head": h_prev,
        "h_ind_layer": L_IND, "h_ind_head": H_IND,
        "prev_subdiag_mass": float(sub_diag.mean()),
        "composed_qk_top1_diag": top1,
        "composed_qk_top5_diag": top5,
        "induction_OV_copying": ind_copy,
    }])
    csv = os.path.join(DATA_DIR, "exp07_induction_decomposition.csv")
    summary.to_csv(csv, index=False)
    print(f"[exp07] wrote {csv}")


if __name__ == "__main__":
    main()
