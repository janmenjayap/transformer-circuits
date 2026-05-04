# Exp 11 — Multi-Hop / 3L Induction (extension)

## What it reproduces

**Framework paper, *Two-Layer Transformers, Induction heads*** plus
generalization. Re-runs the Exp 5 induction-score test on `attn-only-3l`
to check (a) whether 3L still has identifiable induction heads, and
(b) whether the 3L induction-head signal is qualitatively different from
2L. The plan called this a candidate site for *multi-hop* induction
(`[A][B][C]…[A][B] → [C]`), enabled by the longer composition path.

## How we ran it

`scripts/exp11_multihop_induction.py` on `attn-only-3l`: 50 sequences of
L = 100 random tokens, concatenated to length 200, scored over destination
positions `[L+1, 2L)` for *every* head in *every* layer.

## Headline numbers

Top induction scores in `attn-only-3l`:

| layer | head | induction score |
|---|---|---|
| 2 | 7 | 0.0175 |
| 2 | 3 | 0.0138 |
| 2 | 2 | 0.0067 |
| 1 | 3 | 0.0066 |
| 2 | 4 | 0.0066 |
| 1 | 6 | 0.0065 |
| 2 | 5 | 0.0047 |
| 0 | 4 | 0.0039 |
| (rest) | | < 0.003 |

Bar chart: `outputs/figures/exp11_3l_induction_scores.png`.

## Discussion

**The induction signal in 3L is much weaker than in 2L** — top score
0.018 in 3L vs 0.428 in 2L (Exp 5). That's a 24× drop in peak per-head
induction strength. The signal is also more spread out: in 2L, one head
(L1 H6) accounted for almost all of it; in 3L, the top three heads are
roughly within 3× of each other, and they all sit in L2.

This is a **surprising null-ish result** vis-à-vis the plan's
expectation that 3L would show "multi-hop" induction at L2. Possible
explanations:

1. The repeated-random test is a *single-hop* induction test; for
   genuine multi-hop induction you'd want sequences with repeated
   bigrams (`[A][B][C]…[A][B] → [C]`) so the head is forced to use a
   length-2 matching context. We didn't construct that variant.
2. `attn-only-3l` may simply have been trained to a slightly different
   regime than `attn-only-2l` and not developed strong sparse induction
   heads.
3. With three layers, the model can route induction through more diverse
   paths and the 1-token-attention metric loses sensitivity.

## Caveats

- This experiment is **not** in either source paper — it's the natural
  extension we proposed in `transformer_circuits_plan.md` §1.11.
- The clean multi-hop variant (with repeated bigrams) is a worthwhile
  follow-up; it's listed as an open item.
- The fact that 3L doesn't reproduce the 2L's sparse-single-head
  induction story shouldn't be over-interpreted — these are tiny
  checkpoints trained on different data.
