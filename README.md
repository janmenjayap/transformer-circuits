# Transformer Circuits — Reproductions

Reproductions of the experiments described in `transformer_circuits_plan.md`,
covering Elhage et al. 2021 (framework paper) and Olsson et al. 2022 (in-context
learning and induction heads), plus 3L/4L extensions.

All experiments use Neel Nanda's pretrained attention-only checkpoints
(`attn-only-{1,2,3,4}l`) via TransformerLens — no training required for the
experiments shipped here.

## Setup

```bash
# one-time
conda create -n transformer-circuits python=3.11 numpy scipy matplotlib pandas tqdm seaborn -c conda-forge -y
conda run -n transformer-circuits pip install torch --index-url https://download.pytorch.org/whl/cu121
conda run -n transformer-circuits pip install transformer_lens datasets transformers
```

Use `./run.sh <script>` to launch any experiment. The wrapper sets
`LD_LIBRARY_PATH` so scipy's native libs find the conda env's libstdc++.

## Layout

```
circuits/                 # shared utilities (model loading, plotting style)
scripts/exp01_*.py ...    # one script per experiment
outputs/figures/          # PNGs
outputs/data/             # CSVs of scores, summary tables
.cache/                   # HuggingFace cache (TRANSFORMERS_CACHE)
run.sh                    # wrapper that sets LD_LIBRARY_PATH and conda-runs python
```

## Experiment index and headline results

| # | Script | What it shows | Headline result |
|---|---|---|---|
| 1 | `exp01_bigram.py` | 0L = bigram model: top-k destinations from `W_E @ W_U` | ` Barack→ Obama`, ` New→ Zealand`, ` United→ States`, ` Donald→ Trump/Duck` |
| 2 | `exp02_ov_eigenvalue.py` | OV eigenvalue copying score per L0 head (1L) | 6 of 8 heads have score > 0.83 (copying heads); H1, H5 are non-copying |
| 3 | `exp03_skip_trigrams.py` | Fix-source skip-trigram tables for the top copying head | H3 score 1.0 → pure copy: " hot"→" Hot/hot/Hot", " civil"→"civil/Civil" |
| 4 | `exp04_composition_scores.py` | Q/K/V composition scores (2L), with random-baseline ribbons | Random baseline ~0.044; **top K-comp pair (L0 H3, L1 H6) = 0.105** — i.e., the previous-token head and the induction head, exactly as the framework paper predicts |
| 5 | `exp05_induction_score.py` | Induction-head behavioral test on repeated random sequences | **L1 H6: induction score 0.429** (next is 0.018 — 25× separation) |
| 6 | `exp06_induction_viz.py` | Raw attention, value-weighted attention, per-token logit effect | Diagonal stripe at offset 99 in repeated random; on Harry Potter ch.1: head logit-effect mean +0.66, max +9.5, **71% of positions positive** |
| 7 | `exp07_induction_mechanism.py` | Identify previous-token head; verify composed QK ≈ identity; verify induction OV copies | **L0 H3 = previous-token head (70% sub-diagonal mass); composed QK top-1 diagonal = 75.6%, top-5 = 93.4%; L1 H6 OV copying = 1.000** |
| 9 | `exp09_virtual_heads.py` | Virtual-head OV copying scores in 2L | Several virtual heads with copying score > 0.9 (V-composition path produces interpretable virtual heads) |
| 10 | `exp10_3l_virtual_kcomp.py` | L2 head K-comp with virtual L0+L1 heads vs raw heads (3L) | After bug fix: 4/8 L2 heads favor a virtual partner, 4/8 favor raw — small Δs (≤0.005). 3L doesn't strongly lean on depth-3 K-composition here |
| 11 | `exp11_multihop_induction.py` | Induction scores per layer/head for attn-only-3l | Weak (top L2 H7 = 0.018) — 3L distributes induction differently than 2L on this checkpoint |
| 13 | `exp13_path_norm_budget.py` | Frobenius norm of length-k paths in 2L/3L/4L | 4L: length-4 path-norm dominates (3.98M); 3L: length-3 (1.03M). Capacity grows with depth |
| 14 | `exp14_icl_score.py` | Olsson et al. ICL score: loss(t≈500) − loss(t≈50) on Pile-10k | attn-only-1l: **+0.177** (no induction channel, no ICL); attn-only-2l: **−0.294** (induction → ICL) |
| 15 | `exp15_head_ablation.py` | Zero-ablate L1 H6 vs control heads, re-measure ICL | **Ablating L1 H6: ΔICL = +0.544 (flips sign);  controls: −0.08 to −0.27.** Induction head causes in-context learning |
| 16 | `exp16_fuzzy_induction.py` | Head-level logit-effect on synonym / casing / translation / type-shift prompts | Head pushes positive logit on the expected continuation in 4/5 prompts: `dog→chien` +4.33, `apple→fruit` +3.58, casing `hello` +2.11 |

## The headline story — three numbers

1. **attn-only-1l, ICL = +0.177** — no composition, no induction head, no in-context learning.
2. **attn-only-2l, ICL = −0.294** — gains an induction head (L1 H6, induction score 0.43; OV copying 1.00; composes through the L0 H3 previous-token head with composed-QK ≈ identity 76%/93% top-1/top-5). Gets in-context learning.
3. **attn-only-2l, ablate L1 H6, ICL = +0.250** — kill the induction head; ICL flips sign. Control-head ablations leave ICL roughly unchanged (−0.08 to −0.27). Causal evidence that induction heads cause ICL.

## Skipped (need training)

- Exp 8 (phase-change loss curve)
- Exp 12 (4L docstring circuit — intricate prompt + path patching)
- Exp 17 (PCA of token losses across depth and training)

## Notes / known issues

- The classic ` keep…in mind/at bay` skip-trigram bug (Exp 3) doesn't reproduce
  on the highest-copying head of `attn-only-1l` because that head is a near-pure
  identity copy (eigenvalue ≈ 1). The bug needs a head with directional but
  imperfect OV; could be hunted via a sweep over all heads.
- The K-composition score (Exp 4, structural) doesn't pick out the
  previous-token head as cleanly as direct sub-diagonal-attention measurement
  (Exp 7) does. K-comp is necessary but not sufficient.
- 3L checkpoint shows surprisingly weak induction-head scores (Exp 11). Worth
  re-measuring with a longer test sequence or a different prompt distribution.
