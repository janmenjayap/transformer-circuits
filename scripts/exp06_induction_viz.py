"""Experiment 6 — Induction Head Visualization (raw + value-weighted + logit effect).

Three views of the top induction head from Experiment 5:

  (a) Raw attention pattern on a length-200 repeated-random sequence:
      the iconic off-diagonal stripe at offset L-1 in the second half.

  (b) Value-weighted attention on the same input: A[i, j] * ||v_j||
      where v_j = embedding @ W_V. Shows "how big a vector is moved"
      from each position (Kobayashi et al. 2020). Resting-position mass
      drops out under value-weighting.

  (c) Per-token logit effect on a real-text passage (the opening of
      Harry Potter and the Philosopher's Stone -- this is a well-known
      passage from the framework / 2022 papers):

          logit_effect[i] = ( W_U^T @ W_O[h] @ r[h, i] )[ token_{i+1} ]

      where r[h, i] is the head's value-weighted output at position i,
      and token_{i+1} is the actual next token. Positive bars = the head
      pushed correctly toward the true next token.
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

# --- Top induction head (from Exp 5) ---
LAYER, HEAD = 1, 6

BATCH, SEQ_LEN, SEED = 4, 100, 0

HARRY_POTTER = (
    "Mr. and Mrs. Dursley, of number four, Privet Drive, were proud to say "
    "that they were perfectly normal, thank you very much. They were the last "
    "people you'd expect to be involved in anything strange or mysterious, "
    "because they just didn't hold with such nonsense. Mr. Dursley was the "
    "director of a firm called Grunnings, which made drills. He was a big, "
    "beefy man with hardly any neck, although he did have a very large mustache. "
    "Mrs. Dursley was thin and blonde and had nearly twice the usual amount of "
    "neck, which came in very useful as she spent so much of her time craning "
    "over garden fences, spying on the neighbors. The Dursleys had a small son "
    "called Dudley and in their opinion there was no finer boy anywhere."
)


# ---------- helpers ----------
def make_repeated_random(model, batch: int, seq_len: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    half = torch.randint(0, model.cfg.d_vocab, (batch, seq_len), generator=g)
    return torch.cat([half, half], dim=1).to(device())


def get_attn_and_value_norms(model, tokens: torch.Tensor, layer: int, head: int):
    """Run model with cache, return (attention pattern, ||v_j||) for one head.

    Returns:
      attn:      [batch, seq, seq]   attention from i (dest) to j (src)
      v_norm:    [batch, seq]        L2 norm of head's value vector at each src
    """
    _, cache = model.run_with_cache(tokens, return_type=None)
    attn = cache["pattern", layer][:, head]      # [B, seq, seq]
    v = cache["v", layer][:, :, head]            # [B, seq, d_head]
    v_norm = torch.linalg.norm(v, dim=-1)        # [B, seq]
    return attn, v_norm


def head_logit_effect(model, tokens: torch.Tensor, layer: int, head: int):
    """Per-position logit attribution for one head, evaluated on the *true* next token.

    For each position i and head h:
        r_h_i  = attn @ v_j @ W_O   (i.e. the head's residual-stream write at i)
        delta  = (W_U^T r_h_i)[ token_{i+1} ]

    `cache["result", layer]` already gives the per-head residual contribution
    (after W_O), so we just need to dot it with W_U[:, next_tok] for each i.
    """
    # Need use_attn_result so the per-head result is exposed.
    model.set_use_attn_result(True)
    try:
        _, cache = model.run_with_cache(tokens, return_type=None)
    finally:
        model.set_use_attn_result(False)

    # cache['result', layer] has shape [B, seq, n_heads, d_model]
    res = cache["result", layer][:, :, head]                # [B, seq, d_model]
    W_U = model.W_U                                         # [d_model, d_vocab]
    logits_from_head = res @ W_U                            # [B, seq, d_vocab]

    # For each i, we want logits_from_head[b, i, tokens[b, i+1]].
    next_tok = tokens[:, 1:]                                # [B, seq-1]
    take = logits_from_head[:, :-1, :].gather(             # [B, seq-1, 1]
        dim=2, index=next_tok.unsqueeze(-1)
    ).squeeze(-1)
    return take                                             # [B, seq-1]


# ---------- plots ----------
def plot_repeated(model, layer: int, head: int):
    seqs = make_repeated_random(model, BATCH, SEQ_LEN, SEED)
    attn, v_norm = get_attn_and_value_norms(model, seqs, layer, head)
    # average across batch
    attn_mean = attn.mean(0).cpu().numpy()
    vw = (attn * v_norm.unsqueeze(1)).mean(0).cpu().numpy()  # [seq, seq]

    seq = seqs.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, mat, title in zip(
        axes,
        [attn_mean, vw],
        ["raw attention pattern", "value-weighted attention\n(scaled by ||v_src||)"],
    ):
        im = ax.imshow(mat, cmap="magma", aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("source position j")
        ax.set_ylabel("destination position i")
        # mark second-half boundary and the induction stripe i - L + 1
        ax.axhline(SEQ_LEN, lw=0.5, color="cyan", alpha=0.5)
        ax.axvline(SEQ_LEN, lw=0.5, color="cyan", alpha=0.5)
        # induction stripe runs along (i, i-L+1) for i in [L, 2L)
        xs = np.arange(SEQ_LEN, seq)
        ys = xs - SEQ_LEN + 1
        ax.plot(ys, xs, "c--", lw=0.6, alpha=0.6, label="induction offset")
        ax.legend(loc="lower right", fontsize=7)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Exp 6a/b — repeated-random sequence, head L{layer} H{head}", y=1.02)
    path = savefig(fig, f"exp06_repeated_L{layer}H{head}")
    plt.close(fig)
    print(f"[exp06] wrote {path}")


def plot_real_text(model, layer: int, head: int):
    tok = model.tokenizer
    ids = tok.encode(HARRY_POTTER, add_special_tokens=False)
    tokens = torch.tensor(ids, device=device()).unsqueeze(0)  # [1, seq]
    seq = tokens.shape[1]
    print(f"[exp06] HP passage: {seq} tokens")

    attn, v_norm = get_attn_and_value_norms(model, tokens, layer, head)
    attn = attn[0].cpu().numpy()                 # [seq, seq]
    vw = (attn * v_norm[0].unsqueeze(0).cpu().numpy())   # broadcast [seq, seq]

    logit_effect = head_logit_effect(model, tokens, layer, head)[0].cpu().numpy()  # [seq-1]

    # token labels truncated to a reasonable length per tick
    labels = [tok.decode([t]).replace("\n", "\\n") for t in ids]

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[5, 5, 1.5], width_ratios=[20, 1])

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[2, 0])
    ax_cb_a = fig.add_subplot(gs[0, 1])
    ax_cb_b = fig.add_subplot(gs[1, 1])

    im_a = ax_a.imshow(attn, cmap="magma", aspect="auto")
    ax_a.set_title(f"(a) raw attention — L{layer} H{head} on Harry Potter ch.1")
    ax_a.set_ylabel("destination position i")
    plt.colorbar(im_a, cax=ax_cb_a)

    im_b = ax_b.imshow(vw, cmap="magma", aspect="auto")
    ax_b.set_title(f"(b) value-weighted attention A[i,j]·||v_j||")
    ax_b.set_ylabel("destination position i")
    plt.colorbar(im_b, cax=ax_cb_b)

    # logit-effect strip
    pos_color = ["tab:green" if x > 0 else "tab:red" for x in logit_effect]
    ax_c.bar(range(len(logit_effect)), logit_effect, color=pos_color, width=1.0)
    ax_c.axhline(0, color="k", lw=0.5)
    ax_c.set_xlim(-0.5, seq - 0.5)
    ax_c.set_title("(c) per-token logit effect on the *true* next token "
                   "(W_U^T · W_O · r_h_i)[token_{i+1}]")
    ax_c.set_xlabel("position i")

    fig.suptitle(f"Exp 6 — induction head L{layer} H{head}", y=1.00)
    path = savefig(fig, f"exp06_harry_potter_L{layer}H{head}")
    plt.close(fig)
    print(f"[exp06] wrote {path}")

    # Save logit effect as CSV alongside tokens
    df = pd.DataFrame({
        "position": list(range(len(logit_effect))),
        "token": labels[:-1],
        "next_token": labels[1:],
        "logit_effect": logit_effect,
    })
    csv = os.path.join(DATA_DIR, f"exp06_logit_effect_L{layer}H{head}.csv")
    df.to_csv(csv, index=False)
    print(f"[exp06] wrote {csv}")
    print(f"[exp06] logit-effect summary: mean={logit_effect.mean():+.3f}  "
          f"max={logit_effect.max():+.3f}  positive_frac={(logit_effect > 0).mean():.2%}")


def main() -> None:
    print(f"[exp06] device: {device()}")
    model = load("attn-only-2l")
    print(f"[exp06] inspecting head L{LAYER} H{HEAD}")
    plot_repeated(model, LAYER, HEAD)
    plot_real_text(model, LAYER, HEAD)


if __name__ == "__main__":
    main()
