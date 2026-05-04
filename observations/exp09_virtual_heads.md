# Exp 9 — Virtual Attention Heads (V-Composition Path Expansion)

## What it reproduces

**Framework paper, *Virtual attention heads / Path expansion*.** The
residual-stream path expansion of an L-layer attention-only transformer
turns the model into a sum of contributions over paths through subsets
of heads. For a 2L model, the expansion contains:

- the direct embedding-→-unembedding path (length 1);
- one term per single head (length 2);
- one term per (L0, L1) head pair via the **V-composition path** (length
  3): `W_E · W_OV[L0, h0] · W_OV[L1, h1] · W_U`.

These length-3 terms behave like an extra n_heads² of "virtual heads,"
each with its own OV operator on token space. The paper's claim: at least
one such virtual head should be interpretable, e.g. a virtual copy head.

## How we ran it

`scripts/exp09_virtual_heads.py` on `attn-only-2l`. For each (h0, h1)
pair, we compute the OV-eigenvalue copying score (Exp 2's trick) of
the virtual head.

## Headline numbers

Top 10 virtual heads by copying score:

| h0 (L0) | h1 (L1) | virtual copying score |
|---|---|---|
| 6 | 7 | **0.939** |
| 2 | 6 | 0.935 |
| 3 | 0 | 0.918 |
| 0 | 0 | 0.915 |
| 1 | 6 | 0.836 |
| 1 | 3 | 0.812 |
| 1 | 0 | 0.803 |
| 3 | 5 | 0.753 |
| 3 | 7 | 0.733 |
| 4 | 7 | 0.714 |

Heatmap: `outputs/figures/exp09_virtual_copying.png`.

## Discussion

**Multiple virtual heads have copying scores well above the
random-Gaussian floor (~0.044, from Exp 4) and well above 0.5,** with
the top values at 0.93–0.94. So the V-composition path *does* yield
interpretable copying-flavored virtual heads — exactly the framework
paper's prediction.

Note that some virtual-head copying scores are *higher* than the raw
single-head copying scores in Exp 2 (which were ≤ 1.0 trivially, but
some non-copying heads scored only ~0.2). The two-layer V-path can
combine non-copying L0 heads with non-copying L1 heads into a
copy-style virtual head, which is the kind of "free capacity from depth"
the path-expansion framework predicts.

## Caveats

- A high virtual copying score is *necessary* but not *sufficient* to
  call something a "useful" virtual head. The paper emphasizes that the
  top virtual heads should also be reachable via realistic attention
  patterns at runtime; we don't check that here. The Exp 11
  observation that 3L's behavioral induction is weak suggests these
  V-paths might not be load-bearing for the model's actual computation.
- Virtual heads don't replace ordinary heads — they add to the
  expansion. The point is that the parameter count understates the
  effective capacity.
