# Exp 4 — Q / K / V Composition Scores (2L)

## What it reproduces

**Framework paper, "Two-Layer Transformers" section, *Composition Scores*.**
For each pair (h0 in L0, h1 in L1) and each input matrix
`X ∈ {W_Q, W_K, W_V}` of h1, the paper defines

```
c(X[h1], W_OV[h0]) = ||X · W_OV||_F / (||X||_F * ||W_OV||_F),     bounded in [0, 1]
```

A high *K-composition* score between (h0, h1) is the structural fingerprint
of an induction-head pair: h1's keys are reading h0's contribution to the
residual stream, which is what enables the L1 induction head to "look up"
the previous-token signal that L0 wrote.

## How we ran it

`scripts/exp04_composition_scores.py` on `attn-only-2l`. Random Gaussian
baseline (50 samples per kind) included as a noise floor.

> A first version of this script had a transpose bug (computing
> `||W_K^T W_OV||_F` instead of the correct `||W_OV W_K||_F` in TL
> convention). Fixing the bug *changed the K-comp ranking*: see
> `VERIFICATION.md` §1.1. The numbers below are post-fix.

## Headline numbers

Random Gaussian baseline (any kind): **0.0442 ± 0.0002**.

Top K-composition pairs (`attn-only-2l`):

| h0 (L0) | h1 (L1) | K-comp |
|---|---|---|
| **3** | **6** | **0.105** |
| 0 | 6 | 0.094 |
| 1 | 6 | 0.079 |
| 4 | 3 | 0.074 |
| 4 | 5 | 0.071 |

Top Q-composition pairs:

| h0 | h1 | Q-comp |
|---|---|---|
| 4 | 5 | 0.075 |
| 4 | 3 | 0.073 |
| 4 | 7 | 0.067 |

Top V-composition pairs:

| h0 | h1 | V-comp |
|---|---|---|
| 5 | 1 | 0.052 |
| 6 | 5 | 0.051 |
| 2 | 6 | 0.047 |

Heatmaps: `outputs/figures/exp04_composition_scores_2l.png`.

## Discussion

The top K-composition pair **(L0 H3, L1 H6) at 0.105** is *exactly* the
prediction the framework paper makes for an induction-bearing 2L model:

- L0 H3 is the previous-token head (70% sub-diagonal mass — verified in
  Exp 7).
- L1 H6 is the induction head (induction score 0.43 — verified in Exp 5,
  next head 25× lower).

So the framework paper's claim — *"induction heads will have high
K-composition with a previous-token head from layer 0"* — reproduces here
on `attn-only-2l`.

Other notable observations:

- L1 H6 dominates the top of the K-composition list: it pairs strongly
  with three different L0 heads (3, 0, 1). This is consistent with the
  induction head reading from multiple sources — most strongly from H3,
  but with secondary signal from other heads.
- Q-composition and V-composition are weaker overall (top values 0.075
  and 0.052), only modestly above the 0.044 random baseline. The 2L
  induction pathway is *predominantly K-composition*, not Q or V — which
  is again exactly what the paper claims.

## Caveats

- The structural composition score is necessary-but-not-sufficient
  evidence for circuit composition. Cf. Exp 7, where I picked the
  previous-token head behaviorally (sub-diagonal mass) rather than via
  K-composition argmax. Behavior > structure when the two disagree.
- The random baseline is set by `d_head / d_model = 64 / 512` ≈ 0.044 by
  construction (matrix-norm scaling), so the "above-3σ" annotation in the
  heatmap effectively highlights anything with non-trivial structure.
