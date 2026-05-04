# A Mathematical Framework for Transformer Circuits — Presentation Plan

Source: https://transformer-circuits.pub/2021/framework/index.html
(Elhage et al., Anthropic, Dec 2021)

---

## Part 1 — Experiment Plan (to reproduce the blog's results)

The blog studies **attention-only** transformers (no MLPs, no biases, no LayerNorm in the simplified math) at three depths: 0L, 1L, 2L. Reproducing the results means (a) training these toy models, (b) computing weight-derived quantities (no forward pass needed for many of them), and (c) running a few targeted behavioral probes.

We additionally extend the analysis to **3L and 4L** attention-only models (Experiments 10–13). These depths are not formally treated in Elhage et al. 2021 — the analysis there draws on follow-up work, primarily Heimersheim & Janiak's 4-layer docstring circuit (LessWrong, 2023) and the multi-layer induction-head behavior catalogued in Olsson et al. 2022. The framework's machinery (QK/OV factoring, path expansion, virtual heads) carries over directly; what's new is that paths of length 3+ start to matter and that some circuits span more than two layers.

### 1.0 Setup / Infrastructure

| Item | Choice | Notes |
|---|---|---|
| Framework | PyTorch + [TransformerLens](https://github.com/neelnanda-io/TransformerLens) | TransformerLens has `HookedTransformer` plus pre-trained `attn-only-1l`, `attn-only-2l`, `attn-only-3l`, `attn-only-4l` checkpoints by Neel Nanda — **use these to skip training entirely if compute is tight** |
| Tokenizer | GPT-2 BPE (50257 tokens) | matches the pretrained Anthropic-style toy models |
| Model dims | d_model=512, n_heads=8, d_head=64 | per blog's toy-model recipe |
| Training data | The Pile (or OpenWebText subset, ~1–4B tokens) | only needed if training from scratch |
| Optimizer | AdamW, lr ~1e-3, cosine schedule | standard |
| Compute | 1× A100 ≈ a few hours per model from scratch; **0 GPU-hours if using TransformerLens checkpoints** | strongly recommend the checkpoints |

**Recommendation:** load Neel Nanda's pretrained `attn-only-{1,2,3}l` from TransformerLens. Train only if you want the loss-curve phase-change plot (Experiment 8).

---

### 1.1 Experiment 1 — Zero-Layer Transformer = Bigram Model

**Goal:** show that a 0-layer model collapses to `W_U @ W_E`, which directly encodes log-bigram statistics.

**Steps:**
1. Train (or define) a 0-layer transformer: embedding → unembedding only.
2. Compute `B = W_U @ W_E` (shape `[vocab, vocab]`).
3. For 10 representative source tokens (e.g., `" Barack"`, `" New"`, `" Mr"`, `" once"`), print the top-5 destination tokens by `B[:, src]`.
4. Compare against empirical bigram counts on a held-out corpus — Spearman correlation.

**Result to reproduce:** rows like `" Barack" → " Obama"` should be near the top.

---

### 1.2 Experiment 2 — One-Layer: OV Circuit Eigenvalue Copying Score

**Goal:** reproduce the "positive-eigenvalue ⇒ copying head" diagnostic.

**Steps:**
1. Load the 1-layer attn-only model.
2. For each head `h`, build the full OV circuit in token-space:  
   `OV_h = W_U @ W_O[h] @ W_V[h] @ W_E` (shape `[vocab, vocab]`).
3. Compute eigenvalues of `OV_h`. Plot the eigenvalue spectrum on the complex plane.
4. Define **copying score** = `(sum of positive-real eigenvalues) / (sum of |eigenvalues|)`.
5. Rank heads by copying score; visualize.

**Result to reproduce:** a subset of heads have most eigenvalues with positive real part → these are the copying / skip-trigram heads.

---

### 1.3 Experiment 3 — One-Layer: Skip-Trigrams and "Skip-Trigram Bugs"

**Goal:** show that 1L heads implement skip-trigrams `[A] … [B] → [C]` and identify the failure mode where the OV circuit is symmetric about source tokens.

**Steps:**
1. For a chosen copying head, compute the **full QK circuit** `QK_h = W_E^T @ W_Q[h]^T @ W_K[h] @ W_E` (which token attends to which) and the **full OV circuit** as above.
2. Reproduce the paper's **skip-trigram table** visualization. Two complementary views:
   - **Fix-source** (the figure used most in the paper): pick a source token (e.g., `" Barack"`, `" keep"`); show its top destination tokens (largest entries in the corresponding column of QK) and its top output tokens (largest entries in the corresponding column of OV). Color cells by intensity. Read each row as a skip-trigram `[source] … [destination] → [output]`.
   - **Fix-destination**: pick a destination token (e.g., `" keep"`); show top source tokens from QK and top output tokens from OV. Same skip-trigram, different slicing.
3. Demonstrate a **bug**: find a head where OV maps `" mind" → " mind"` and `" bay" → " bay"` but QK attends from `" keep"` to *both* `" in"` and `" at"` symmetrically — so the model also assigns mass to nonsense like `"keep … in bay"` and `"keep … at mind"`.

**Result to reproduce:** the famous "keep … in mind / at bay" skip-trigram-bug example, presented in the same fix-source table format the paper uses.

---

### 1.4 Experiment 4 — Two-Layer: Composition Scores (Q / K / V)

**Goal:** measure how much each layer-2 head reads from each layer-1 head, in three ways.

**For each pair (h1 in layer 0, h2 in layer 1)** compute:

- **Q-composition:** `||W_Q[h2]^T @ W_OV[h1]||_F / (||W_Q[h2]||_F · ||W_OV[h1]||_F)`
- **K-composition:** `||W_K[h2]^T @ W_OV[h1]||_F / (||W_K[h2]||_F · ||W_OV[h1]||_F)`
- **V-composition:** `||W_V[h2]^T @ W_OV[h1]||_F / (||W_V[h2]||_F · ||W_OV[h1]||_F)`

**Steps:**
1. Build all three score matrices (shape `[n_heads, n_heads]`).
2. Heatmap each.
3. Compare against a **baseline** of compositions between random Gaussian matrices of matching shape — flag scores >> baseline.

**Result to reproduce:** induction heads will have **high K-composition** with a "previous-token" head from layer 0.

---

### 1.5 Experiment 5 — Two-Layer: Find the Induction Heads

**Goal:** identify induction heads in the 2L model.

**Steps:**
1. Generate 50 random sequences of length 100, then concatenate each with itself → length 200, where positions 100..199 repeat 0..99.
2. Run the model; for each head record: (a) attention pattern, (b) whether the head at position `i ≥ 100` attends to position `i - 99` (the token *after* the previous occurrence of the current token).
3. Define **induction score** = mean of `attention[i, i-99]` over `i ∈ [101, 199]`.
4. Cross-check against Experiment 4: induction heads should be exactly the heads with high K-composition.

**Result to reproduce:** a small number (often 1–3) of layer-1 heads will have induction score ≫ 0.

---

### 1.6 Experiment 6 — Visualize an Induction Head's Attention Pattern (Raw and Value-Weighted)

**Goal:** the iconic diagonal-stripe attention plot, in both standard and **value-weighted** form.

**Why both:** raw attention can be misleading because heads often park mass on a "default / resting" token (e.g., BOS, ` the`, punctuation) when no good match exists. The *value-weighted* attention pattern — attention scaled by `||v_src||` at each source position — shows "how big a vector is actually moved from each position," and so suppresses these resting-position artifacts. Introduced for transformer interpretability by Kobayashi et al. 2020 and used throughout the framework paper.

**Steps:**
1. Take the top induction head from Experiment 5; run it on the repeated-sequence input.
2. **Raw attention:** plot the `200 × 200` softmax-attention matrix as a heatmap. Annotate the off-diagonal stripe at offset `−99` in the second half.
3. **Value-weighted attention:** for each (dest position `i`, source position `j`), compute `A[i, j] · ||W_V[h] · x_j||`. Plot this matrix as a heatmap, normalized per row. Compare to the raw heatmap.
4. **Per-token logit effect (the "induction is actually working" check).** For each position `i` and each head `h`, compute the head's direct contribution to the next-token logit:
   `logit_effect[i, h] = ( W_U · W_O[h] · r_h_i )[ token_{i+1} ]`
   where `r_h_i = sum_j A_h[i,j] · W_V[h] · x_j` is the head's result vector at position `i` (its actual write to the residual stream), and `token_{i+1}` is the true next token. This is equivalent to running the full OV circuit on the head's result vector and reading off the logit it contributes to the *correct* next token (paper convention; reproduce on a paragraph from a real text — the framework paper uses Harry Potter, ch. 1).
   - Plot it as a per-token bar/strip alongside the attention heatmap, so for each destination position you see both *where* the head attended (raw + value-weighted) and *whether that attention helped predict the actual next token*.
   - Sanity check: on positions inside a repeated span, an induction head's logit effect should be strongly positive; on the first occurrence (where there's nothing to copy from yet) it should be near zero or noisy.
5. (Optional, follows the paper's interactive figure.) Build a small head-explorer: a grid of value-weighted attention heatmaps over all heads in both layers, colored by induction-head score (Exp. 5) and K-composition score (Exp. 4) so the eye is drawn to the heads doing the load-bearing work. Support per-token drilldown (click a destination position, show its attention distribution and per-head logit-effect bar).

**Result to reproduce:** the clean diagonal stripe in the lower-right quadrant survives in *both* attention views — but resting-position mass that's prominent in raw attention drops out under value-weighting. And the logit-effect strip shows the induction head specifically contributing positive logit to the true next token within repeated spans, which is the empirical evidence that the diagonal-stripe attention is *doing useful work*, not just looking pretty.

---

### 1.7 Experiment 7 — Mechanistic Decomposition of an Induction Head

**Goal:** show *why* the induction head works, via the K-composition path.

**Steps:**
1. Identify the layer-0 head it K-composes with — this should be a "previous-token head" (attends to position `i − 1`).
2. Confirm the previous-token head: plot its attention; check it's the sub-diagonal.
3. For the induction head's QK circuit through composition:
   `QK_induction = W_E^T @ W_Q[L1,h] @ W_K[L1,h] @ W_OV[L0,h_prev] @ W_E`
   and show this matrix is approximately the identity (i.e., it matches `[A][B] … [A]` to the `[B]` written by the previous-token head).
4. Confirm the OV circuit of the induction head copies (positive eigenvalues, Experiment 2).

**Result to reproduce:** the algorithm `[A][B] … [A] → [B]` falls out of weights alone.

---

### 1.8 Experiment 8 — Phase Change During Training (optional, requires training)

**Goal:** the famous loss-curve "bump" when induction heads form.

**Steps:**
1. Train a 2L attn-only model from scratch, logging:
   - per-token loss on a held-out corpus,
   - in-context learning score (loss at token 500 minus loss at token 50 within a context),
   - induction-head score (Exp. 5) for every head, every N steps.
2. Plot all three vs training step.

**Result to reproduce:** a sharp bump in the in-context-learning curve coinciding with induction-head score going from ~0 to high. (Skip if not training.)

> **Note on scaling.** Olsson et al. 2022 run this same experiment across 34 transformers of varying sizes and show the bump-aligned-with-induction-formation pattern is *universal* — that's the paper's "macroscopic co-occurrence" argument. Reproducing the full sweep is out of scope here, but the single-model version above is the unit experiment the 2022 paper iterates over.

---

### 1.9 Experiment 9 — Virtual Attention Heads (path expansion)

**Goal:** show the "product of layers" expansion produces virtual heads from V-composition.

**Steps:**
1. Pick a (h1 in L0, h2 in L1) pair with high V-composition.
2. Build `VirtualOV = W_U @ W_OV[L1,h2] @ W_OV[L0,h1] @ W_E`.
3. Inspect via the eigenvalue copying-score test (Experiment 2) — does the virtual head do something interpretable?

**Result to reproduce:** at least one virtual head with a coherent function.

---

## Part 1B — Extension Experiments for 3L and 4L

The original framework paper stops at 2L. The following experiments extend the methodology to deeper attention-only models, using `attn-only-3l` and `attn-only-4l` from TransformerLens. They probe phenomena (multi-hop induction, cross-layer circuits, length-3+ paths) that only appear once depth ≥ 3.

### 1.10 Experiment 10 — Three-Layer Composition with *Virtual* Heads

**Goal:** show that in a 3L model, layer-2 heads can K- or Q-compose with **virtual heads** built from L0 + L1, not just with raw single-layer heads.

**Steps:**
1. Load `attn-only-3l`.
2. For each (h0 ∈ L0, h1 ∈ L1) pair with high V-composition (Experiment 4), build the virtual OV: `W_OV[virtual] = W_OV[L1, h1] @ W_OV[L0, h0]` (treating it as if it were a single head's OV).
3. For each (virtual head, h2 ∈ L2), compute K-composition score:  
   `||W_K[L2, h2]^T @ W_OV[virtual]||_F / (||W_K[L2, h2]||_F · ||W_OV[virtual]||_F)`.
4. Compare to the K-composition between L2 heads and *raw* L0 or L1 heads.

**Result to reproduce:** at least one L2 head whose K-composition with a *virtual* L0+L1 head exceeds its K-composition with any single-layer head — evidence of two-stage information routing that wouldn't appear in a 2L model.

---

### 1.11 Experiment 11 — Multi-Hop Induction (3L)

**Goal:** show that 3L attention-only models implement induction over **bigram contexts**, not just single tokens — the natural depth-3 generalization of Experiment 5.

**Steps:**
1. Generate 50 sequences of length 100 random tokens, then concatenate each with itself → length 200, so positions 100..199 repeat 0..99.
2. For each L2 head, record attention from position `i ≥ 102` to position `i − 99` (the position one step *into* the previous occurrence of the previous bigram).
3. Define **multi-hop induction score** = mean of `attention[i, i − 99]` over `i ∈ [102, 199]` for the head, *minus* its standard induction score from Experiment 5 — isolating the bigram-conditioned contribution.
4. Ablate the L0 previous-token head and re-measure: a true multi-hop head's score should drop substantially more than a single-token induction head's.

**Result to reproduce:** at least one L2 head with elevated bigram-conditioned induction behavior whose dependency chain runs L0 → L1 → L2.

---

### 1.12 Experiment 12 — The Docstring Circuit (4L)

**Goal:** reproduce the [Heimersheim & Janiak (2023)](https://www.lesswrong.com/posts/u6KXXmKFbXfWzoAXn/a-circuit-for-python-docstrings-in-a-4-layer-attention-only) circuit in `attn-only-4l`, where ~4 cooperating heads spanning 3 layers predict the next argument name inside a Python docstring.

**Steps:**
1. Load `attn-only-4l`.
2. Build prompts of the form:
   ```
   def f(self, files, image, text):
       """[short docstring]
       :param files: ...
       :param image: ...
       :param
   ```
   The expected next token is ` text`.
3. Identify the four cooperating heads (per H&J): a previous-token head in an early layer, two argument-mover heads, and an induction-style head that resolves which argument comes next. Replicate their head-attribution analysis (logit attribution + attention-pattern inspection).
4. Path-patch (or zero-ablate) each head and confirm the docstring-completion score collapses.
5. (Optional) reconstruct the full algorithm diagram from the H&J post.

**Result to reproduce:** docstring-completion accuracy depends crucially on a small set of heads spanning 3 of the 4 layers — a worked example of cross-layer cooperation that the 2L framework cannot describe.

---

### 1.13 Experiment 13 — Path-Norm Budget for Deeper Models

**Goal:** quantify how much "work" is done by paths of each length in 3L and 4L, justifying why interpretability cannot stop at single-head analysis once depth grows.

**Steps:**
1. Path-expand the model: paths of length 1 (direct embedding → unembedding), length 2 (one head's OV), length 3 (two heads chained via V-composition), …, up to length L+1 (L heads chained).
2. For each path length `k`, compute the Frobenius norm of the corresponding term in the residual-stream → logit decomposition (sum over all length-k paths).
3. Normalize by total norm; plot the share of "interpretable mass" per path length.

**Result to reproduce:** at 3L, length-3 paths carry non-negligible mass; at 4L, length-4 paths still contribute. (For comparison, in 2L the length-2 path dominates, exactly as the framework paper predicts.)

---

## Part 1C — In-Context Learning Experiments (Olsson et al. 2022)

The 2022 paper *In-Context Learning and Induction Heads* (Olsson et al.) is the empirical sequel to the framework paper. It argues — across 34 transformers spanning many scales and over 50,000 head ablations — that induction heads are responsible for the bulk of in-context learning. The arguments rest on three reproducible primitives the framework paper didn't run: an ICL metric, head ablation, and tests of *generalized* (fuzzy) induction. These aren't covered by Experiments 1–13 above, so we add them here.

### 1.14 Experiment 14 — In-Context Learning Score

**Goal:** quantify a model's in-context learning ability with the paper's headline metric.

**Steps:**
1. Sample ~100 contexts of length ≥ 600 tokens from a held-out corpus (OpenWebText / Pile validation / Wikipedia).
2. Run the model; record per-token cross-entropy loss at every position.
3. Average over contexts to get `loss(t)` as a function of token position.
4. Define **ICL score** = `mean_{t∈[450,550]} loss(t) − mean_{t∈[40,60]} loss(t)`. (Paper uses token 500 vs token 50; averaging a small window stabilizes the estimate.) Larger magnitude = more in-context learning.
5. Plot `loss(t)` vs `t`: strong models show a sharp early drop followed by a long tail of improvement attributable to induction.

**Result to reproduce:** a clear negative ICL score (loss at 500 << loss at 50) for `attn-only-2l`/`3l`/`4l` and any larger model run; the per-token loss curve has the characteristic concave shape from Olsson et al.

---

### 1.15 Experiment 15 — Direct Ablation of Induction Heads

**Goal:** establish causal evidence that induction heads drive in-context learning, not just correlate with it.

**Steps:**
1. From Experiment 5, rank heads by induction score; pick the top-`K` (start with `K = 1`, expand to all heads with score above a threshold).
2. Compute baseline ICL score (Experiment 14).
3. Re-run ICL-score eval with each induction head **zero-ablated** (replace its output with zero) and separately **mean-ablated** (replace with its dataset mean).
4. Control: ablate `K` randomly chosen non-induction heads with comparable baseline output norm.
5. Compare ΔICL for induction-head ablation vs control.

**Result to reproduce:** ablating induction heads degrades ICL score substantially more than ablating control heads of similar magnitude. This is the paper's third argument (head ablation) made tangible on a small model.

---

### 1.16 Experiment 16 — Fuzzy / Generalized Induction

**Goal:** show induction heads do *more* than exact-token copying — handling near-matches, type shifts, and translation pairs (the paper's "behavioral generality" argument).

**Steps:**
1. Construct prompt families where the second occurrence is an *approximate* match of the first:
   - **Synonym:** `the cat sat on the mat … the feline sat on the ___` → expect `mat`.
   - **Capitalization / casing:** `John said "hello" … john said "___` → expect `hello`.
   - **Translation pair (multilingual model only):** `dog : chien, cat : chat … dog :` → expect `chien`.
   - **Type shift:** `apple is a fruit … orange is a ___` → expect `fruit`.
2. Compare each fuzzy variant against its matching exact-copy version.
3. For the top induction head from Experiment 5, measure on each prompt:
   - attention pattern (does it still focus on the analogous prior position?),
   - per-token logit effect (Experiment 6 step 4) on the expected target token.
4. (Optional, larger models.) Sweep across model scales to see at what scale fuzzy induction first appears.

**Result to reproduce:** beyond exact copying, the same heads (or their virtual extensions in 3L+) attend correctly under near-match conditions and contribute positive logit to the expected token. Failures should cluster on the most aggressive type shifts, giving a natural "how generalized is this head?" diagnostic.

---

### 1.17 Experiment 17 — PCA of Token Losses Across Depth and Training (Olsson et al. 2022)

**Goal:** visualize the induction-head phase change as a kink in a low-dimensional trajectory of model behavior, and show that the 1L model — which structurally cannot form induction heads — is the only depth without a kink. This is the cleanest single-figure version of the "macroscopic co-occurrence" argument from the 2022 paper.

**Steps:**
1. **Train** (or load, if available) attention-only transformers at depths `L ∈ {1, 2, 3, 4}` (and optionally 5, 6) from scratch on the same data. Save snapshots **densely** during the first ~10–20% of training where the phase change happens (e.g., every 50–200 steps), and more sparsely afterward.
2. **Fix an evaluation set** of 10,000 token positions from a held-out corpus — e.g., 100 contexts × 100 positions per context, or a stratified sample across context length.
3. For each `(depth, snapshot)`, compute the **per-token-loss vector** over the eval set: a 10,000-dimensional vector recording cross-entropy loss at each fixed (context, position).
4. **PCA across all snapshots and depths.** Stack every `(depth, snapshot)` vector into a matrix, mean-center across snapshots, and project onto the top 2 principal components.
5. **Plot** each snapshot as a point in PC1/PC2 space, color-coded by depth, connected by a polyline in training-step order. ◇ Side panels: induction-head score vs step (Exp. 5) and ICL score vs step (Exp. 14), aligned in time.
6. **Phase-change check.** For 2L+, the trajectory should show a visibly discontinuous bend at the same step range where induction-head score crosses ~0 and ICL score drops sharply. The 1L trajectory should be smooth — it has no induction-head channel to acquire.
7. **Ablation overlay.** Take a post-phase-change snapshot for the 2L (or 3L) model; zero-ablate the top induction head from Exp. 5 and re-compute the 10,000-D loss vector; project the ablated point into the same PC1/PC2 space. It should land back near the *pre-bend* portion of the unablated trajectory — the head-ablated model behaves like a pre-phase-change model.

**Result to reproduce:** the iconic 2022-paper figure of trajectories that bend in unison for L ≥ 2 and stay smooth for L = 1, with ablated points snapping back to the pre-phase-change region.

**Cost note:** this is the most training-heavy experiment in the plan, denser even than Exp. 8: it needs many snapshots during early training across multiple depths. The unit experiment (Exp. 8) is one model; this is its multi-depth, PCA-overlaid generalization.

---

### Summary Table

| # | Experiment | Needs forward pass? | Needs training? |
|---|---|---|---|
| 1 | 0L bigram | no | only 0L (cheap) |
| 2 | OV eigenvalue copying | **no** | no (use checkpoint) |
| 3 | Skip-trigram bugs | no | no |
| 4 | Q/K/V composition scores | no | no |
| 5 | Induction-head behavioral score | yes | no |
| 6 | Induction attention heatmap | yes | no |
| 7 | Induction decomposition via K-comp | no | no |
| 8 | Phase change | yes | **yes** |
| 9 | Virtual heads | no | no |
| 10 | 3L composition with virtual heads | no | no |
| 11 | 3L multi-hop induction | yes | no |
| 12 | 4L docstring circuit | yes | no |
| 13 | Path-norm budget (3L, 4L) | no | no |
| 14 | In-context learning score | yes | no |
| 15 | Induction-head ablation | yes | no |
| 16 | Fuzzy / generalized induction | yes | no |
| 17 | PCA of token losses across depth | yes | **yes** (multi-depth, dense snapshots) |

Most experiments are **weight-only** — that is the central methodological point of the paper, and it carries through to the 3L/4L extensions: only Experiments 5, 6, 8, 11, 12, 14–17 require forward passes, and only 8 and 17 require training.

---

## Part 2 — Presentation Flow

A 45–60 min talk. Beats are sized for ~3 min each unless noted.

### Section A — Motivation (≈ 8 min)

1. **Hook:** show GPT-style outputs and ask: *can we reverse-engineer the program inside the weights?*
2. **The mechanistic-interpretability bet:** circuits exist, weights are the source of truth, behavior follows.
3. **Why attention-only transformers?** simplification removes MLPs (we don't yet understand them), LayerNorm, biases — leaves a clean linear-algebraic object.
4. **Roadmap of the talk:** 0L → 1L → 2L; results that fall out at each depth.

### Section B — A Cleaner Way to Look at Transformers (≈ 6 min)

5. **The residual stream as a communication channel.** Every block reads from it linearly and writes to it linearly; it's a bus, not a stack.
6. **Decomposing an attention head into two circuits:**
   - **QK circuit** = `W_Q^T W_K` → *where* to attend
   - **OV circuit** = `W_O W_V` → *what* to write if attended
   The two are independent.
7. **"Tensor product" view:** `head(x) = (A ⊗ W_OV) · x`, attention pattern A and value transform W_OV factor cleanly.
8. **Path expansion:** unrolling the residual stream gives a sum of end-to-end paths through subsets of heads. Each path is an interpretable linear (or attention-conditional-linear) function.

### Section C — Zero-Layer: Bigrams Fall Out (≈ 4 min)

9. **The math:** logits = `W_U W_E · token_one_hot`. So `W_U W_E` *is* the log-bigram table.
10. **Demo (Experiment 1):** rows of `W_U W_E` recover obvious bigrams — `" Barack"` → `" Obama"`.
11. **Takeaway:** at depth 0, the weights are literally a learned statistic.

### Section D — One-Layer: Skip-Trigrams (≈ 10 min)

12. **The 1L model is a sum of bigram + many skip-trigrams.** Mathematically, `logits = W_U W_E · x + Σ_h (Attn_h ⊗ W_U W_OV^h W_E) · x`.
13. **What is a skip-trigram?** `[A] … [B] → [C]`: head attends from current token `[B]` back to some earlier token `[A]`, then OV writes `[C]`.
14. **The OV-eigenvalue copying detector (Experiment 2).** Show eigenvalue plots; positive-real spectrum = copying.
15. **Concrete head walkthrough (Experiment 3):** pick one head, dump top skip-trigrams.
16. **Skip-trigram bugs:** because QK and OV are *independent and bilinear*, you get unintended cross-products. The `"keep … in mind" / "keep … at bay" / "keep … at mind"` example.
17. **Takeaway:** 1L gives crude in-context behavior, but the bug structure proves what kind of program it is.

### Section E — Two-Layer: Composition (≈ 6 min)

18. **What changes with depth 2?** Heads can compose. There are exactly three composition channels, depending on which input of head-2 reads head-1's output:
    - **Q-composition** (head-1 controls *whose* query asks)
    - **K-composition** (head-1 controls *what* keys look like)
    - **V-composition** (head-1 controls *what value* is delivered) — equivalent to a "virtual head"
19. **Composition scores (Experiment 4):** Frobenius-norm ratio. Show the three n_heads × n_heads heatmaps.
20. **Compare to random-baseline composition** to argue effects are not chance.

### Section F — Induction Heads (≈ 10 min) — THE PUNCHLINE

21. **The algorithm:** `[A][B] … [A] → predict [B]`. This is general-purpose in-context learning over arbitrary tokens.
22. **The mechanism, in two heads:**
    - Layer-0 "previous-token head" copies the previous token's identity into the residual stream.
    - Layer-1 "induction head" K-composes with that signal: its keys say "I am preceded by X"; its query at the current position is "I am X"; match → attend → OV copies the next token.
23. **Behavioral demo (Experiments 5 & 6):** repeated-random-tokens test + diagonal-stripe attention heatmap.
24. **Mechanistic demo (Experiment 7):** the composed QK circuit `W_Q W_K W_OV[prev] W_E ≈ I` — the algorithm reads off the weights.
25. **Why this matters:** induction heads are believed to underlie a large fraction of in-context learning in real LLMs; they emerge with a phase change during training (Experiment 8 if available).

### Section G — Virtual Attention Heads & Path View (≈ 4 min)

26. **V-composition = virtual heads.** A 2-layer model expands into the original heads *plus* one virtual head per (L0, L1) pair.
27. **Implication:** a 2L model has effectively `n_heads + n_heads^2` heads' worth of capacity along the V-path.

### Section G.5 — Going Deeper: 3L and 4L Attention-Only Models (≈ 6 min)

28. **Path expansion grows fast.** In an L-layer attention-only model, the residual-stream path expansion has terms of length 0 through L. Counting V-path virtual heads: `n_heads · (1 + n_heads + n_heads^2 + … + n_heads^(L−1))`. For L=3, n_heads=8 that's already 8·73 = **584 virtual heads' worth of capacity** along the V-path.
29. **Multi-hop induction (Experiment 11).** A layer-2 head can K-compose with a *virtual* "previous-bigram" head built from L0+L1, enabling completions of the form `[A][B][C] … [A][B] → [C]`. This is bigram-conditioned induction — a depth-3 generalization of the standard induction-head story.
30. **The 4L docstring circuit (Experiment 12, Heimersheim & Janiak 2023).** A worked example that *cannot* be reduced to a single induction-head story: a previous-token head, two argument-mover heads, and an induction-style head cooperate across 3 of 4 layers to predict the next argument name in a Python docstring. Show the head-attribution diagram and the path-patching ablation curve.
31. **Methodological takeaway.** The QK/OV factoring and path-expansion machinery from Section B still apply — they simply produce more terms. Once depth exceeds 2, you have two practical tools: (a) **virtual-head analysis** (still weight-only, just with higher-order products), or (b) **path patching / activation patching** (needs forward passes, but localizes circuits empirically). The framework scales; the bookkeeping multiplies.

### Section H — Limitations & What Comes Next (≈ 4 min)

32. **What this framework does *not* explain:** MLPs, LayerNorm in detail, large models, phase changes, polysemanticity.
33. **What it *does* enable:** reading circuits off weights without running the model; predicting which heads do what; setting up later work on superposition, SAEs, and circuit analysis at scale.
34. **Pointers to follow-up work:** *In-context Learning and Induction Heads* (Olsson et al., 2022), *Toy Models of Superposition* (2022), *A circuit for Python docstrings in a 4-layer attention-only transformer* (Heimersheim & Janiak, 2023), *Scaling Monosemanticity* (2024).

### Section I — Q&A buffer (≈ 5 min)

---

## Suggested Visuals to Prepare

- One slide-sized diagram of the residual stream with read/write arrows.
- Side-by-side QK and OV circuit boxes.
- **Skip-trigram table** (Exp. 3): for a fixed source token, show top QK destinations + top OV outputs in a single colored table. Recreate the paper's `" keep" → " in"/" at" → " mind"/" bay"` example. This is the central figure for Section D.
- Eigenvalue spectrum scatter (Exp. 2).
- Two attention heatmaps: previous-token head and induction head — **shown twice**, raw attention vs. value-weighted attention `A[i,j] · ||v_j||` (the Kobayashi-style scaling the paper uses), so the audience sees how resting-position mass disappears under value-weighting.
- **Per-token logit-effect strip** for the induction head over a paragraph of real text (paper uses Harry Potter ch. 1): bar height = `(W_U · W_O · r_pres_tok)[token_{next}]`, shown directly under the value-weighted attention heatmap. This converts "the head attends in a stripe" into "the head's contribution at this position pushes toward the correct next token" — the empirical evidence the algorithm is doing real work.
- Composition-score heatmap (Exp. 4).
- The `[A][B]…[A]→[B]` schematic with arrows showing the K-composition path.
- Loss-curve with induction-head phase change (Exp. 8) — even a recreation from the original paper is fine.
- **PCA-of-token-losses trajectory plot (Exp. 17)**: trajectories of 1L, 2L, 3L, 4L attention-only models in PC1/PC2 space over training. The 2L+ models bend sharply at the phase change; the 1L stays smooth. Overlay ablation point snapping to the pre-bend region. This is the single most compelling visual in Section F if budget allows.
- Multi-hop induction schematic: `[A][B][C]…[A][B]→[C]` with a 3-layer composition path drawn (L0 prev-token → L1 induction → L2 bigram-induction).
- Docstring-circuit head-attribution diagram (Exp. 12, recreated from Heimersheim & Janiak).
- Path-norm-budget bar chart (Exp. 13): share of mass at length 1, 2, 3, 4 in 2L vs 3L vs 4L.

## Recommended Reading Order Before the Talk

1. The blog post itself, sections "Transformer Overview" and "One-Layer".
2. *In-context Learning and Induction Heads* (Olsson et al., 2022) — the empirical sequel; covers induction-head behavior across model depths and is the natural reference for the 3L/4L extensions.
3. Neel Nanda's [TransformerLens tutorial notebooks](https://github.com/neelnanda-io/TransformerLens) — they implement most of Experiments 2–7 in <50 lines each, and load `attn-only-3l` / `attn-only-4l` for the extension experiments.
4. *A circuit for Python docstrings in a 4-layer attention-only transformer* (Heimersheim & Janiak, [LessWrong 2023](https://www.lesswrong.com/posts/u6KXXmKFbXfWzoAXn/a-circuit-for-python-docstrings-in-a-4-layer-attention-only)) — required reading for Experiment 12 and Section G.5.
