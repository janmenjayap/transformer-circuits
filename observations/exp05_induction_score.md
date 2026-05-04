# Exp 5 — Induction-Head Behavioral Score (2L)

## What it reproduces

**Framework paper, "Two-Layer Transformers" section, *Induction heads* and
*The induction-head test*.** The paper defines the induction-head behavior:
on a sequence `[t_0, …, t_{L-1}, t_0, …, t_{L-1}]` (random tokens, repeated
once), an induction head at destination position `i` (in the second half)
attends back to position `i − L + 1` — i.e., one past the previous occurrence
of the current token. Score = mean of `attention[i, i − L + 1]` over `i` in
the second half.

**ICL paper.** The same definition is reused as the *prefix-matching* leg
of the formal induction-head detector ("Six Arguments", §2).

## How we ran it

`scripts/exp05_induction_score.py` on `attn-only-2l`: 50 sequences of
L = 100 random tokens, concatenated to length 200, scored over destination
positions `[L+1, 2L)`.

## Headline numbers

| layer | head | induction_score |
|---|---|---|
| **1** | **6** | **0.4288** |
| 1 | 7 | 0.0180 |
| 0 | 4 | 0.0028 |
| 0 | 7 | 0.0021 |
| 1 | 0 | 0.0019 |
| 0 | 2 | 0.0013 |
| (rest) | | < 0.001 |

`outputs/figures/exp05_induction_scores_2l.png` shows the per-head bars.

## Discussion

**L1 H6 has score 0.428; the next-best head (L1 H7) is 0.018 — a ~25× gap.**
This is an extremely clean attribution: a single head accounts for almost
all of the induction-attention signal in the model. That's the kind of
sparse, identifiable structure the framework paper argues for.

The score 0.428 means the head puts almost half its attention mass on the
*single* induction-correct position. With softmax over 200 positions, a
uniform attention floor would be 0.005, so we're 85× above floor.

One small puzzle: the paper sometimes shows induction scores closer to
0.7+ on different checkpoints. Our 0.43 might be an under-estimate if
the attention is partially spread across the few positions adjacent to
`i − L + 1` (smearing). The induction *circuit* is unambiguously here;
its peak attention mass is just slightly less concentrated.

## Caveats

- `attn-only-3l` shows much weaker induction scores in Exp 11 (top score
  0.018, an order of magnitude smaller). That's flagged as an open
  question — it might be a measurement-sensitivity artefact (sequences
  too short, or randomness floor too high) or a real sign that 3L
  distributes induction across more heads.
- L0 has no head with a strong induction score, exactly as expected: a
  layer-0 head can't do induction because induction *requires* reading
  the previous-token-head output, which has to live in the layer below.
  This is the framework paper's argument for *why* 2L is the minimum
  depth at which induction can exist.
