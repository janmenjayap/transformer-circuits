"""Experiment 14 — In-Context Learning (ICL) Score.

Olsson et al. 2022 metric: average per-token cross-entropy loss at position
500 minus the same at position 50, averaged over many contexts. Strong models
have large negative ICL scores (loss at late positions << loss at early ones).

We sample contexts from `stas/openwebtext-10k` (small HF dataset, OpenWebText
subset), tokenise with each model's own tokenizer, run with `loss_per_token`,
and report the score for attn-only-2l (and any other model passed via --model).
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR, savefig  # noqa: E402

EARLY_LO, EARLY_HI = 40, 60        # token indices for "early" baseline
LATE_LO, LATE_HI = 450, 550        # token indices for "late" measurement
SEQ_LEN = 600
N_CONTEXTS = 100


def load_contexts(model, n_contexts: int, seq_len: int) -> torch.Tensor:
    """Pull text from openwebtext-10k, tokenise, and pack into [n_contexts, seq_len]."""
    from datasets import load_dataset

    ds = load_dataset("NeelNanda/pile-10k", split="train", streaming=False)
    tok = model.tokenizer
    bos = tok.bos_token_id if tok.bos_token_id is not None else 0

    contexts: list[list[int]] = []
    for sample in ds:
        text = sample["text"]
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) >= seq_len:
            contexts.append([bos] + ids[: seq_len - 1])
        if len(contexts) >= n_contexts:
            break
    if len(contexts) < n_contexts:
        raise RuntimeError(f"only got {len(contexts)} long-enough contexts")

    return torch.tensor(contexts, dtype=torch.long, device=device())


@torch.no_grad()
def loss_curve(model, tokens: torch.Tensor, batch_size: int = 16) -> np.ndarray:
    """Mean per-token loss across contexts. Returns shape [seq_len-1]."""
    n = tokens.shape[0]
    losses = []
    for i in tqdm(range(0, n, batch_size), desc="ICL eval"):
        batch = tokens[i : i + batch_size]
        per_token = model(batch, return_type="loss", loss_per_token=True)  # [B, seq-1]
        losses.append(per_token.cpu())
    return torch.cat(losses, dim=0).mean(dim=0).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="attn-only-2l")
    ap.add_argument("--n_contexts", type=int, default=N_CONTEXTS)
    ap.add_argument("--seq_len", type=int, default=SEQ_LEN)
    args = ap.parse_args()

    print(f"[exp14] device: {device()} model: {args.model}")
    model = load(args.model)
    print(f"[exp14] n_ctx = {model.cfg.n_ctx}")
    seq_len = min(args.seq_len, model.cfg.n_ctx)
    if seq_len < args.seq_len:
        print(f"[exp14] WARN: clipping seq_len to model.cfg.n_ctx = {model.cfg.n_ctx}")
    tokens = load_contexts(model, args.n_contexts, seq_len)
    curve = loss_curve(model, tokens)

    early = float(curve[EARLY_LO:EARLY_HI].mean())
    late_idx_hi = min(LATE_HI, len(curve))
    late = float(curve[LATE_LO:late_idx_hi].mean())
    icl_score = late - early
    print(f"[exp14] early loss [{EARLY_LO}:{EARLY_HI}]    = {early:.3f}")
    print(f"[exp14] late  loss [{LATE_LO}:{late_idx_hi}]  = {late:.3f}")
    print(f"[exp14] ICL score (late - early)              = {icl_score:+.3f}")

    df = pd.DataFrame({"position": range(len(curve)), "mean_loss": curve, "model": args.model})
    csv = os.path.join(DATA_DIR, f"exp14_loss_curve_{args.model}.csv")
    df.to_csv(csv, index=False)

    summary = pd.DataFrame([{
        "model": args.model, "early_loss": early, "late_loss": late, "icl_score": icl_score,
        "n_contexts": args.n_contexts, "seq_len": seq_len,
    }])
    csv_summary = os.path.join(DATA_DIR, f"exp14_icl_score_{args.model}.csv")
    summary.to_csv(csv_summary, index=False)
    print(f"[exp14] wrote {csv}, {csv_summary}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(curve, color="tab:blue", lw=1.2)
    ax.axvspan(EARLY_LO, EARLY_HI, color="tab:red", alpha=0.18, label="early window")
    ax.axvspan(LATE_LO, late_idx_hi, color="tab:green", alpha=0.18, label="late window")
    ax.axhline(early, color="tab:red", ls="--", lw=0.8)
    ax.axhline(late, color="tab:green", ls="--", lw=0.8)
    ax.set_xlabel("position in context")
    ax.set_ylabel("mean cross-entropy loss")
    ax.set_title(f"Exp 14 — Loss curve, {args.model}\nICL score = late-early = {icl_score:+.3f}")
    ax.legend()
    path = savefig(fig, f"exp14_loss_curve_{args.model}")
    plt.close(fig)
    print(f"[exp14] wrote {path}")


if __name__ == "__main__":
    main()
