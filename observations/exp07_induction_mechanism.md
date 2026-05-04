# Exp 7 — Mechanistic Decomposition of the Induction Head

## What it reproduces

**Framework paper, "Two-Layer Transformers" section, *How induction heads
work* and *Reading the induction-head algorithm off the weights*.** The
core mechanistic claim: the 2L induction circuit is

1. A **previous-token head** in L0 whose attention is concentrated on
   position `i − 1`, so its OV writes the *previous token's identity*
   into the residual stream at position `i`.
2. An **induction head** in L1 whose K-composition with the L0 OV
   produces a composed QK matrix that is approximately the **identity in
   token space**: a current token `X` matches against the position right
   after the previous occurrence of `X`.
3. The induction head's *own* OV is a copying circuit, so once it
   attends to that position, it copies the next token forward.

The paper claims all three legs hold and proves the second by showing
the composed QK matrix
`W_E^T · W_Q^L1 · W_K^L1 · W_OV^L0 · W_E` is near-identity.

## How we ran it

`scripts/exp07_induction_mechanism.py` on `attn-only-2l`. We:

1. Find the previous-token head **behaviorally** — the L0 head with the
   highest mean sub-diagonal attention mass on random text. (We tried
   K-composition first; it picked a wrong head because of the transpose
   bug fixed in `VERIFICATION.md` §1.1.)
2. Build the composed QK projection in token space:
   - `Q_proj[x] = W_E[x] · W_Q[L1, h_ind]`
   - `K_proj[y] = W_E[y] · W_OV[L0, h_prev] · W_K[L1, h_ind]`
   For 1000 random source tokens, check whether the *same* token is
   top-1 / top-5 in `Q_proj[x] · K_proj.T`.
3. Recompute the L1 H6 OV copying score (Exp 2 trick) to confirm the
   induction head's OV does copy.

## Headline numbers

Per-head L0 sub-diagonal attention mass on random text:

| head | sub-diag mass |
|---|---|
| **L0 H3** | **0.699** |
| L0 H0 | 0.201 |
| L0 H5 | 0.118 |
| L0 H1 | 0.048 |
| (others) | < 0.06 |

So **L0 H3 is the previous-token head** (70% of its attention sits on
position `i − 1`).

Composed-QK diagonal-argmax test on 1000 random tokens:

| | top-1 | top-5 |
|---|---|---|
| same-token-is-best | **75.6%** | **93.4%** |

Induction head OV copying score: **L1 H6 = 1.000**.

`outputs/figures/exp07_prev_token_head_L0H3.png` shows the L0 H3
attention heatmap with the sub-diagonal lit up.

## Discussion

This is the cleanest single-experiment proof in the suite that the 2L
induction circuit *is what the paper says it is*:

- `(1)` Previous-token head: 70% sub-diagonal mass on L0 H3.
- `(2)` Composed QK ≈ identity: 76% top-1, 93% top-5 — so the algorithm
  "current token X attends to position right after the previous X" is
  literally a property of the composed weight matrix, before any
  forward pass.
- `(3)` Induction head OV is a copy: copying score 1.000 (its OV writes
  the source token's identity to the destination logits).

Combine 1+2+3 and you have the framework paper's induction algorithm
falling out of weights alone — exactly what the paper's
"reading-the-algorithm-off-the-weights" claim says.

A worthwhile observation: the **K-composition score** (Exp 4) didn't
identify L0 H3 as cleanly as direct attention measurement here. After
fixing the transpose bug, K-comp does pick (L0 H3, L1 H6) as #1 (score
0.105). But the structural proxy is noisier than the direct behavioral
test — *behavioural > structural* when they disagree.

## Caveats

- We measure sub-diagonal mass on random text, not natural English. On
  natural text the previous-token head's attention is partly diluted by
  attention to BOS / specific tokens, but the qualitative result holds.
- The 76% / 93% diagonal-argmax test is an empirical proxy for "≈
  identity" — full equality would be 100% / 100%. The 24% non-identity
  mass is presumably distributed across nearby-in-meaning tokens.
