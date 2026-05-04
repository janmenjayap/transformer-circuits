"""Experiment 15 — Direct Ablation of Induction Heads.

We take the top induction head from Experiment 5 (L1 H6 on attn-only-2l),
re-run the ICL evaluation from Exp 14 with that head zero-ablated, and
compare against the baseline ICL score and against ablating randomly
chosen non-induction heads. If induction heads cause in-context learning,
ablating them should drop the ICL score (i.e. raise late-context loss)
substantially more than ablating control heads of similar baseline norm.

Zero-ablation: replace the head's per-token result vector with zeros so
its contribution to the residual stream is removed.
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

# replicate Exp 14 settings so the comparison is apples-to-apples
EARLY_LO, EARLY_HI = 40, 60
LATE_LO, LATE_HI = 450, 550
SEQ_LEN = 600
N_CONTEXTS = 100

INDUCTION_HEADS = [(1, 6)]   # from Exp 5
CONTROL_HEADS_RANDOM_SEED = 0
N_CONTROL = 3


def load_contexts(model, n_contexts: int, seq_len: int):
    from datasets import load_dataset
    ds = load_dataset("NeelNanda/pile-10k", split="train", streaming=False)
    tok = model.tokenizer
    bos = tok.bos_token_id if tok.bos_token_id is not None else 0
    contexts: list[list[int]] = []
    for sample in ds:
        ids = tok.encode(sample["text"], add_special_tokens=False)
        if len(ids) >= seq_len:
            contexts.append([bos] + ids[: seq_len - 1])
        if len(contexts) >= n_contexts:
            break
    return torch.tensor(contexts, dtype=torch.long, device=device())


def make_zero_ablate_hook(head_idx: int):
    """Return a hook that zeros out the per-head 'z' value for one head.

    Hook target: 'blocks.<L>.attn.hook_z' which has shape [B, seq, n_heads, d_head].
    Setting z[..., head_idx, :] = 0 removes that head's contribution before W_O.
    """
    def hook(z, hook):
        z[..., head_idx, :] = 0.0
        return z
    return hook


@torch.no_grad()
def loss_curve(model, tokens: torch.Tensor, fwd_hooks=None, batch_size: int = 16):
    fwd_hooks = fwd_hooks or []
    losses = []
    for i in tqdm(range(0, tokens.shape[0], batch_size), desc="eval"):
        batch = tokens[i : i + batch_size]
        per_token = model.run_with_hooks(
            batch, fwd_hooks=fwd_hooks,
            return_type="loss", loss_per_token=True,
        )
        losses.append(per_token.cpu())
    return torch.cat(losses, dim=0).mean(dim=0).numpy()


def icl_score(curve: np.ndarray):
    early = float(curve[EARLY_LO:EARLY_HI].mean())
    late = float(curve[LATE_LO : min(LATE_HI, len(curve))].mean())
    return early, late, late - early


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="attn-only-2l")
    ap.add_argument("--n_contexts", type=int, default=N_CONTEXTS)
    ap.add_argument("--seq_len", type=int, default=SEQ_LEN)
    args = ap.parse_args()

    print(f"[exp15] device: {device()} model: {args.model}")
    model = load(args.model)
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    seq_len = min(args.seq_len, model.cfg.n_ctx)
    tokens = load_contexts(model, args.n_contexts, seq_len)

    # baseline
    curve_base = loss_curve(model, tokens)
    e0, l0, s0 = icl_score(curve_base)
    print(f"[exp15] baseline:   early={e0:.3f} late={l0:.3f} ICL={s0:+.3f}")
    rows = [{"condition": "baseline", "head": "-", "early": e0, "late": l0, "icl": s0}]
    curves = {"baseline": curve_base}

    # ablate each induction head
    for L, H in INDUCTION_HEADS:
        hooks = [(f"blocks.{L}.attn.hook_z", make_zero_ablate_hook(H))]
        curve = loss_curve(model, tokens, fwd_hooks=hooks)
        e, l, s = icl_score(curve)
        print(f"[exp15] ablate L{L}H{H}: early={e:.3f} late={l:.3f} ICL={s:+.3f}  Δ={s - s0:+.3f}")
        rows.append({"condition": f"ablate_induction_L{L}H{H}",
                     "head": f"L{L}H{H}", "early": e, "late": l, "icl": s})
        curves[f"ablate L{L}H{H}"] = curve

    # ablate N_CONTROL random non-induction heads (one at a time)
    rng = np.random.default_rng(CONTROL_HEADS_RANDOM_SEED)
    induction_set = set(INDUCTION_HEADS)
    all_heads = [(L, H) for L in range(n_layers) for H in range(n_heads) if (L, H) not in induction_set]
    control = rng.choice(len(all_heads), size=N_CONTROL, replace=False)
    for cidx in control:
        L, H = all_heads[int(cidx)]
        hooks = [(f"blocks.{L}.attn.hook_z", make_zero_ablate_hook(H))]
        curve = loss_curve(model, tokens, fwd_hooks=hooks)
        e, l, s = icl_score(curve)
        print(f"[exp15] ablate L{L}H{H} (control): early={e:.3f} late={l:.3f} ICL={s:+.3f}  Δ={s - s0:+.3f}")
        rows.append({"condition": f"ablate_control_L{L}H{H}",
                     "head": f"L{L}H{H}", "early": e, "late": l, "icl": s})
        curves[f"ctrl L{L}H{H}"] = curve

    df = pd.DataFrame(rows)
    csv = os.path.join(DATA_DIR, "exp15_head_ablation.csv")
    df.to_csv(csv, index=False)
    print(f"[exp15] wrote {csv}")

    # plot
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, c in curves.items():
        if name == "baseline":
            ax.plot(c, color="black", lw=1.6, label=name)
        elif name.startswith("ablate L"):
            ax.plot(c, color="tab:red", lw=1.2, label=name)
        else:
            ax.plot(c, color="tab:gray", lw=0.9, label=name)
    ax.axvspan(EARLY_LO, EARLY_HI, color="tab:red", alpha=0.1)
    ax.axvspan(LATE_LO, min(LATE_HI, len(curve_base)), color="tab:green", alpha=0.1)
    ax.set_xlabel("position in context")
    ax.set_ylabel("mean cross-entropy loss")
    ax.set_title(f"Exp 15 — Loss curve under head ablation, {args.model}")
    ax.legend(fontsize=8)
    path = savefig(fig, f"exp15_head_ablation_{args.model}")
    plt.close(fig)
    print(f"[exp15] wrote {path}")


if __name__ == "__main__":
    main()
