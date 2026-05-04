# Code Audit & Reproduction Verification

This is the verification pass requested: I went through every script, checked
each formula against the math in the two source papers, fixed bugs I found,
re-ran affected experiments, and noted any reproductions that are partial or
missing.

**TL;DR:** I found three bugs (one transpose error in the composition-score
formula that propagated to two scripts, plus a path-order error in the
path-norm budget). All are fixed and re-run; the *headline* qualitative results
all hold, and one result is now substantially cleaner. I also document below
which results from each paper are reproduced, partially reproduced, or skipped.

---

## 1. Bugs found and fixed

### 1.1 K/Q/V-composition transpose (Exp 4 & Exp 10)

**Where:** `exp04_composition_scores.py::comp_score`, `exp10_3l_virtual_kcomp.py::kcomp`.

**The math.** In paper (column-vector) convention, the composition matrix is

```
paper_W_K @ paper_W_OV          shape: [d_head, d_model]
```

In TransformerLens (row-vector) convention, `TL_W_K = paper_W_K.T` and
`TL_W_OV = paper_W_OV.T`. Therefore

```
paper(W_K @ W_OV) = TL_W_K.T @ TL_W_OV.T = (TL_W_OV @ TL_W_K).T
```

and Frobenius is transpose-invariant, so the correct TL formula is

```
||TL_W_OV @ TL_W_K||_F           # correct
```

**My bug.** I had

```python
num = torch.linalg.norm(input_mat.T @ ov_mat)    # = ||TL_W_K.T @ TL_W_OV||_F
                                                  # = ||TL_W_OV.T @ TL_W_K||_F
```

`||W_OV.T @ W_K||_F ≠ ||W_OV @ W_K||_F` when `W_OV` isn't symmetric — and it
isn't. So my numbers were wrong.

**Effect.** The bug rearranged the K-composition ranking. Before/after for
`attn-only-2l`:

| rank | buggy (top K-comp pair) | corrected |
|---|---|---|
| 1 | L0 H7 → L1 H7 (0.093) | **L0 H3 → L1 H6 (0.105)** |
| 2 | L0 H7 → L1 H6 (0.077) | L0 H0 → L1 H6 (0.094) |
| 3 | L0 H5 → L1 H6 (0.067) | L0 H1 → L1 H6 (0.079) |

After the fix, the **top K-comp pair is exactly the previous-token head ↔
induction head** (L0 H3 has 70% sub-diagonal mass per Exp 7; L1 H6 is the
induction head with score 0.43 per Exp 5). This is the *signature* result
from §5 of the framework paper, which my buggy formula was hiding.

### 1.2 Virtual head ordering (Exp 10)

`exp10` was building the virtual head as `W_OV[1, h1] @ W_OV[0, h0]`, which
is the paper-convention order (column residual). In TL row convention, the
correct composite is `W_OV[0, h0] @ W_OV[1, h1]` (residual flows L0 first,
then L1). Fixed.

### 1.3 Path order in the path-norm budget (Exp 13)

In TL row convention, a length-k path has operator
`W_OV[L_1] @ W_OV[L_2] @ ... @ W_OV[L_k]` (left-to-right; residual is post-
multiplied). My code accumulated `M = W_OV @ M` which built the *reverse*
chain. Fixed by switching to `M = M @ W_OV`.

The aggregate budgets (sum of norms over all length-k paths) shifted in
absolute value but the *qualitative* finding survives:

| model | path length with largest total Fro norm |
|---|---|
| attn-only-2l | length 2 (one head) |
| attn-only-3l | length 3 (two heads chained) |
| attn-only-4l | length 4 (three heads chained) |

— deeper paths gain capacity as depth grows, exactly as the plan predicted.

### 1.4 Things I checked and that are correct

- Exp 1 (`W_E @ W_U`): direct path is correct in TL convention.
- Exp 2 OV-eigenvalue trick: `BA = (W_O W_U)(W_E W_V)` has the same non-zero
  spectrum as the full `(W_E W_V)(W_O W_U)`. Verified.
- Exp 3 fix-source slices: `qk_col = (W_E @ W_Q) @ (W_E[s] @ W_K)` and
  `ov_row = W_E[s] @ W_V @ W_O @ W_U`. Verified.
- Exp 5 induction stripe offset `i - L + 1` for `i ∈ [L+1, 2L)`. Verified.
- Exp 6 value-weighting `attn[i, j] · ||v_j||` and the per-head logit-effect
  via `cache["result", layer]` (the head's d_model contribution). Verified.
- Exp 7 composed QK formula
  `Q_proj[x] · K_proj[y]` with `K_proj = (W_E @ W_OV[h_prev]) @ W_K[h_ind]`.
  Verified by re-derivation in TL convention.
- Exp 9 virtual OV in token space
  `W_E @ W_OV[0,h0] @ W_OV[1,h1] @ W_U` decomposed via the d_head-trick.
  Verified.
- Exp 13 trace trick:
  `||W_E M W_U||_F^2 = trace(M^T G_E M G_U)` with `G_E = W_E^T W_E`,
  `G_U = W_U W_U^T`. Verified.
- Exp 14 ICL score uses `loss_per_token=True` with mean over batch then
  early/late windowed averages. Verified against Olsson et al. definition.
- Exp 15 zero-ablation hook on `hook_z` zeros the per-head pre-W_O activation
  for the chosen head only. Verified.

---

## 2. Coverage vs Elhage et al. 2021 (framework paper)

| Paper section / result | My coverage | Notes |
|---|---|---|
| Reverse-engineering an attention head: QK + OV factoring | conceptual baseline used everywhere | — |
| 0L = bigram model | **partial** (Exp 1) | I use the direct-path `W_E @ W_U` of `attn-only-1l` rather than training a fresh 0L. Bigram structure is preserved (` Barack→ Obama`, etc.); not the literal `0L from scratch` the paper trains |
| 1L OV eigenvalue copying score | **reproduced** (Exp 2) | 6/8 heads above 0.83; matches the paper's claim that copying-style heads dominate 1L |
| 1L skip-trigram tables (`Barack`, `keep`, …) | **partial** (Exp 3) | Fix-source tables work and produce sensible self-copy rows for heads with eigenvalue ≈ 1; the *bug* example (`keep…in mind/at bay`) needs a head with directional, sub-1 OV. The plan flags a multi-head sweep as the natural follow-up |
| 1L "attention-pattern + logit-effect" visualization on real text | **reproduced** (Exp 6, applied to L1 H6 on 2L since 2L is where induction lives) | Mean logit-effect on the *true* next token = +0.66; positive at 71% of positions |
| Q/K/V composition scores (2L) with random baseline | **reproduced** (Exp 4) | Random baseline 0.044 ± 0.0002; corrected formula puts (L0 H3, L1 H6) on top of K-comp at 0.105 |
| Induction-head behavioral score on repeated random | **reproduced** (Exp 5) | L1 H6 = 0.43, next head 0.018 — 25× separation |
| Induction-head attention pattern (the diagonal stripe) | **reproduced** (Exp 6 — repeated random panel) | Clean stripe at offset `i − L + 1` on the lower-right quadrant |
| Mechanistic decomposition: composed QK ≈ identity | **reproduced** (Exp 7) | Top-1 diagonal-argmax 75.6%, top-5 93.4% |
| Induction-head OV is itself a copying head | **reproduced** (Exp 7) | Copying score = 1.000 |
| Virtual heads via V-composition path expansion | **reproduced** (Exp 9) | Multiple virtual heads with copying score > 0.9 |
| Phase change during training (loss-curve bump) | **skipped** (Exp 8) | Needs from-scratch training; explicitly out of scope |
| Path expansion / sums over paths of all lengths | **partially formalised** (Exp 13) | I compute Frobenius capacities per path length; the paper also walks through specific example paths individually |
| MLP analysis | not in the framework paper either | |

**Headline framework-paper results all reproduce.** The only meaningful gap
is the unreproduced `keep…in mind/at bay` skip-trigram bug, which is
checkpoint-dependent and would need a head sweep to find.

---

## 3. Coverage vs Olsson et al. 2022 (in-context learning)

The paper presents six arguments that induction heads cause in-context
learning. I cover three directly and partially cover a fourth.

| # | Argument | My coverage | Notes |
|---|---|---|---|
| 1 | Macroscopic co-occurrence (induction-head formation aligns with ICL gain across many trained models) | **not done** | Needs the 34-model multi-scale training sweep |
| 2 | Macroscopic co-perturbation (architectural changes shift both jointly) | **not done** | Same |
| 3 | **Direct ablation**: knocking out induction heads kills ICL | **reproduced cleanly** (Exp 15) | Ablating L1 H6: ICL score flips −0.294 → +0.250 (Δ = +0.544). Control heads: Δ ∈ [−0.27, −0.08]. Causal evidence on a tiny model |
| 4 | **Behavioural generality** (translation, fuzzy match, …) | **partial** (Exp 16) | Head-level logit-effect on the expected continuation is positive in 4/5 fuzzy prompts (`dog→chien` +4.33, `apple→fruit` +3.58, casing `hello` +2.11). The 2L model can't produce the expected token as top-1 (it's tiny and English-only) but the head-level signal is there |
| 5 | Mechanistic plausibility (the 2L circuit suggests a generalisation route) | **reproduced** (Exps 5–7) | The full 2L induction circuit is verified end-to-end |
| 6 | Continuity from small to large models | **not done** | Needs tests on larger models (gpt2-small or larger) |

Additional Olsson et al. results:

| Result | Coverage |
|---|---|
| ICL score metric definition | **reproduced** (Exp 14): `loss(t≈500) − loss(t≈50)` averaged over many contexts |
| 1L has no ICL, 2L has ICL | **reproduced**: `attn-only-1l` ICL = +0.177 (gets *worse* in context); `attn-only-2l` ICL = −0.294. This is the paper's hardest evidence that the induction channel matters: the model that *cannot form* induction heads (no composition) cannot do ICL |
| Phase-change visualization (PCA of token losses across depth/training) | **not done** (Exp 17) — needs the multi-depth training sweep |

**Headline 2022-paper results: ablation argument and 1L-vs-2L ICL gap both
reproduce sharply. The training-trajectory and multi-scale arguments are out
of scope.**

---

## 4. The headline numbers, with corrections applied

Three numbers, the whole 2022 paper:

```
attn-only-1l         ICL = +0.177    (no composition channel → no induction → no ICL)
attn-only-2l         ICL = -0.294    (induction head L1 H6 active)
attn-only-2l, ablate
       L1 H6         ICL = +0.250    (kill the head, kill ICL)
```

The 2L circuit, fully verified:

```
L0 H3 = previous-token head      (70.0% sub-diagonal attention mass)
L1 H6 = induction head           (induction score 0.428, 25× separation from H7=0.018)
K-comp (L0 H3, L1 H6) = 0.105    (#1 K-comp pair in the entire 2L model)
composed QK ≈ identity           (75.6% top-1 diagonal, 93.4% top-5)
L1 H6 OV copying score = 1.000   (its OV is a pure copy circuit)
```

These all match what the framework paper claims should happen.

---

## 5. Honest gaps

Things I'd want to do if continuing:

1. Hunt for the `keep…in mind/at bay` skip-trigram bug across all 1L heads
   (Exp 3 follow-up). The paper's example was hand-picked from a head with
   directional but sub-1 OV; my top-copying head has eigenvalue ≈ 1.
2. Train `attn-only-2l` from scratch to reproduce the loss-bump phase change
   (Exp 8) and the PCA-of-token-losses sweep across depth (Exp 17).
3. Reproduce the 4-layer Python docstring circuit (Heimersheim & Janiak,
   Exp 12). Needs careful prompt construction and path-patching.
4. Re-run Exp 11 (3L induction) with longer test sequences. Current induction
   scores on `attn-only-3l` are an order of magnitude smaller than on 2L,
   which may be a measurement-sensitivity artefact rather than a real claim
   about the model.
5. Run the Exp 14/15 evaluation with ablation of *all* heads one at a time
   to produce the per-head ICL-Δ table (a clean way to compare against the
   ablation figures in Olsson et al. directly).
