"""Experiment 3 — One-Layer Skip-Trigrams and the "in mind / at bay" Bug.

For a chosen 1L head h, the destination position uses its query against the
source position's key, then OV writes the output. A skip-trigram is a triple
[src, dst, out] which is read off as

    QK_h[dst, src] = W_E[dst] @ W_Q[h] @ W_K[h].T @ W_E[src].T
    OV_h[src, out] = W_E[src] @ W_V[h] @ W_O[h] @ W_U[:, out]

The paper's canonical visualization fixes the *source* token and lists:
    - top destinations (who attends to source) from QK[:, src]
    - top outputs    (what gets written if attended) from OV[src, :]
The reader scans cross-products of these lists for skip-trigrams. The "bug"
is that QK and OV are independent, so unintended cross-products
("keep…in bay", "keep…at mind") still receive mass.

We pick the top copying head from Exp 2 and dump:
  (a) fix-source tables for several seed tokens
  (b) the canonical " keep" example, which exhibits the bug.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR  # noqa: E402

# Source tokens to dump skip-trigram tables for.
SOURCE_TOKENS = [
    " keep",       # canonical bug example
    " Barack",
    " New",
    " best",
    " hot",
    " civil",
    # Paper image examples (table 1)
    " perfect",
    " large",
    " two",
    " lambda",
    " nbsp",
    " Great",
    # Paper image examples (table 2)
    " Indy",
    " Pike",
    " Ralph",
    " Lloyd",
    " Pixmap",
]

TOPK = 5


def top_copying_head(model) -> int:
    """Recompute Exp 2's copying score and return the head with highest score."""
    n_heads = model.cfg.n_heads
    best, best_score = 0, -1.0
    for h in range(n_heads):
        W_E = model.W_E.float()
        W_U = model.W_U.float()
        W_V = model.W_V[0, h].float()
        W_O = model.W_O[0, h].float()
        BA = (W_O @ W_U) @ (W_E @ W_V)
        eigs = torch.linalg.eigvals(BA).cpu().numpy()
        pos = float(eigs.real[eigs.real > 0].sum())
        denom = float(abs(eigs).sum())
        score = pos / denom if denom > 1e-12 else 0.0
        if score > best_score:
            best, best_score = h, score
    print(f"[exp03] top copying head: L0 H{best}  (copy={best_score:.3f})")
    return best


def fix_source_table(model, head: int, src: str, k: int = TOPK):
    """Return (top_destinations, top_outputs) for fixed source token `src`."""
    tok = model.tokenizer
    ids = tok.encode(src, add_special_tokens=False)
    src_id = ids[0]

    W_E = model.W_E.float()                        # [V, d]
    W_U = model.W_U.float()                        # [d, V]
    W_Q = model.W_Q[0, head].float()               # [d, d_head]
    W_K = model.W_K[0, head].float()               # [d, d_head]
    W_V = model.W_V[0, head].float()               # [d, d_head]
    W_O = model.W_O[0, head].float()               # [d_head, d]

    # QK column for fixed source: scores = W_E @ W_Q @ k_src
    k_src = W_E[src_id] @ W_K                      # [d_head]
    qk_col = (W_E @ W_Q) @ k_src                   # [V]
    top_dst = torch.topk(qk_col, k)

    # OV row for fixed source.
    v_src = W_E[src_id] @ W_V                      # [d_head]
    o_src = v_src @ W_O                            # [d]
    ov_row = o_src @ W_U                           # [V]
    top_out = torch.topk(ov_row, k)

    dst_pairs = [(tok.decode([i]), float(v)) for i, v in zip(top_dst.indices.tolist(), top_dst.values.tolist())]
    out_pairs = [(tok.decode([i]), float(v)) for i, v in zip(top_out.indices.tolist(), top_out.values.tolist())]
    return dst_pairs, out_pairs


def main() -> None:
    print(f"[exp03] device: {device()}")
    model = load("attn-only-1l")
    head = top_copying_head(model)

    rows = []
    print(f"\n=== Skip-trigram tables (head L0 H{head}) ===")
    for src in SOURCE_TOKENS:
        dst_pairs, out_pairs = fix_source_table(model, head, src)
        print(f"\nsource = {src!r}")
        print("  top destinations (who attends to source):")
        for dst, score in dst_pairs:
            print(f"    {dst!r:14}  qk={score:+.2f}")
        print("  top outputs (written if attended):")
        for out, score in out_pairs:
            print(f"    {out!r:14}  ov={score:+.2f}")

        for rank, (dst, score) in enumerate(dst_pairs, start=1):
            rows.append({"source": src, "kind": "destination", "rank": rank, "token": dst, "score": score, "head": head})
        for rank, (out, score) in enumerate(out_pairs, start=1):
            rows.append({"source": src, "kind": "output", "rank": rank, "token": out, "score": score, "head": head})

    csv = os.path.join(DATA_DIR, "exp03_skip_trigrams.csv")
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"\n[exp03] wrote {csv}")


if __name__ == "__main__":
    main()
