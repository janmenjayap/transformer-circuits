# Exp 6 — Induction-Head Visualization: Raw, Value-Weighted, Logit Effect

## What it reproduces

Three visualisation conventions used throughout both papers:

1. **Framework paper, *Induction heads*.** The iconic off-diagonal-stripe
   attention pattern on a repeated random sequence.
2. **Framework paper, footnote / sidebar**, citing **Kobayashi et al.
   2020** ("Attention is not only a weight"). Value-weighted attention
   `A[i, j] · ||v_j||` shows "how big a vector is moved" from each
   position; resting-position mass that's prominent in raw attention
   drops out under value-weighting.
3. **Framework paper, real-text figures.** The per-position *logit
   effect*: `(W_U^T · W_O · result_h_i)[token_{i+1}]`. This converts
   "the head attends here" into "the head pushed positive logit toward
   the *correct* next token at this position."

## How we ran it

`scripts/exp06_induction_viz.py` on the top induction head L1 H6
(identified in Exp 5):

- `(a)` Raw attention on a length-200 repeated-random sequence.
- `(b)` Value-weighted attention on the same sequence.
- `(c)` All three views on a 168-token passage (the opening of *Harry
  Potter and the Philosopher's Stone* — the paper's go-to real-text
  example).

## Headline numbers

Real text (`outputs/data/exp06_logit_effect_L1H6.csv`):

| metric | value |
|---|---|
| mean head logit-effect on true next token | **+0.658** |
| max head logit-effect on true next token  | **+9.512** |
| fraction of positions with positive effect | **71.3%** |

Figures:

- `outputs/figures/exp06_repeated_L1H6.png` — raw + value-weighted
  attention on repeated random; the diagonal stripe at offset
  `i − L + 1` in the lower-right quadrant is the centerpiece.
- `outputs/figures/exp06_harry_potter_L1H6.png` — three-panel real-text
  visualization with the per-token logit-effect strip directly under
  the value-weighted heatmap.

## Discussion

The **raw attention plot** has the clean diagonal stripe the framework
paper made famous. This is the head behaviorally implementing
`attention[i, i − 99]` in the second half of the sequence.

The **value-weighted plot** shows the same stripe but with much of the
"resting position" mass (top of column 0, i.e. where heads park
attention when no good match exists) suppressed. This is the Kobayashi
et al. point reproduced.

The **logit-effect strip** is the most informative for the talk: at 71%
of positions on real text, this single head pushes positive logit toward
the actual next token, with mean +0.66 and max +9.5. So the diagonal
stripe isn't just structural — it's *doing useful work* on natural
language.

This is the empirical bridge between "induction heads exist
mechanically" (Exp 5–7) and "induction heads do in-context learning"
(Exp 14–15).

## Caveats

- We use TransformerLens's `cache["result", layer]` (with
  `use_attn_result=True`) to get the per-head residual contribution
  including W_O. This is the right object to dot with W_U for logit
  attribution.
- Value-weighting uses `||v_j||` per source position; the formula
  `A[i, j] · ||v_j||` averaged over batch produces the heatmap.
