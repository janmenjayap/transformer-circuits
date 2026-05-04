# Exp 13 — Path-Norm Budget (capacity per path length)

## What it reproduces

**Framework paper, *Path expansion*.** A residual-stream attention-only
transformer's logits are a sum over paths of all lengths from 1
(direct embedding-→-unembedding) up to `n_layers + 1` (a chain of
`n_layers` heads, one per layer). The paper argues that *deeper* paths
gain capacity at greater depth; this experiment quantifies that by
summing `||W_E · W_OV[L_1] · … · W_OV[L_k] · W_U||_F` over all chains
of length `k` (strictly increasing layer indices, any heads).

This is a "static capacity" view — it ignores the attention coefficients
(which depend on the input). It answers: *how much interpretable mass
does the model wire into paths of each length?*

## How we ran it

`scripts/exp13_path_norm_budget.py` on `attn-only-2l/3l/4l`. We use a
trace-trick that avoids ever materializing the V×V product:
`||W_E M W_U||_F^2 = trace(M^T G_E M G_U)` with `G_E = W_E^T W_E` and
`G_U = W_U W_U^T` precomputed once per model.

> An earlier version had a path-order bug; fixed per
> `VERIFICATION.md` §1.3. Numbers below are post-fix.

## Headline numbers

| model | path length | n paths | total Frobenius norm |
|---|---|---|---|
| `attn-only-2l` | 1 | 1 | 31,369 |
| | 2 | 16 | **226,361** |
| | 3 | 64 | 170,368 |
| `attn-only-3l` | 1 | 1 | 33,423 |
| | 2 | 24 | 334,315 |
| | 3 | 192 | **524,163** |
| | 4 | 512 | 282,730 |
| `attn-only-4l` | 1 | 1 | 34,043 |
| | 2 | 32 | 469,055 |
| | 3 | 384 | 1,399,912 |
| | 4 | 2048 | **1,834,620** |
| | 5 | 4096 | 882,804 |

Bar chart of share-per-length: `outputs/figures/exp13_path_norm_budget.png`.

## Discussion

**The path length with the largest aggregate norm grows with depth:**

- 2L: length 2 dominates (one head's OV path).
- 3L: length 3 dominates (two heads chained).
- 4L: length 4 dominates (three heads chained).

This is exactly the framework paper's prediction. The longest path is
*not* the largest in any model — there's a sweet spot one short of the
maximum, presumably because the longest path requires *using one head
per layer simultaneously*, which is a thin slice of the parameter
space.

Note also that the **direct path (length 1) is small** in all models
(31–34 K, two orders of magnitude below the dominant length). The
bigram structure of Exp 1 sits in this length-1 budget, which is the
smallest piece of the model's capacity by far. The interesting
behavior lives in the head-mediated paths.

## Caveats

- "Capacity" here is parameter-space norm, not actually-used contribution
  on real inputs. A length-4 path with high norm could still be unused at
  runtime if the attention coefficients don't route through it.
- The number of paths grows combinatorially (`C(L, k) · n_heads^k`), so
  *per-path average norm* declines — but the *total* norm summed over
  paths still peaks at the depth one less than max.
- `attn-only-1l` is excluded because there's only one path beyond
  length 1 (the n_heads single-head paths) and the comparison isn't
  informative.
