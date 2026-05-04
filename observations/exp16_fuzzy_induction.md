# Exp 16 — Fuzzy / Generalized Induction

## What it reproduces

**ICL paper, *Argument 4: Behavioral Generality* (and §3 *What induction
heads do*).** Olsson et al. argue induction heads handle far more than
exact-token copying. They implement an approximate `[A*][B*]…[A] → [B]`
where `A* ≈ A` is a soft match — translation pairs, casing shifts,
synonym pairs, type shifts (e.g., `apple → fruit`, `orange → fruit`).
The paper documents this empirically across model scales.

## How we ran it

`scripts/exp16_fuzzy_induction.py`. For the top induction head L1 H6
(from Exp 5 on `attn-only-2l`), we measure on five hand-crafted prompt
families:

- **exact_copy**: `"The capital of France is Paris. The capital of France is "` → expect ` Paris`
- **capitalization**: `'John said "hello". john said "'` → expect `hello`
- **synonym**: `"The cat sat on the mat. The feline sat on the "` → expect ` mat`
- **translation**: `"dog : chien, cat : chat, dog :"` → expect ` chien`
- **type_shift**: `"apple is a fruit. orange is a "` → expect ` fruit`

For each prompt we record:

- the model's **top-1** next-token prediction (does the full 2L model
  produce the expected continuation?);
- the **head-level logit-effect** of L1 H6 on the expected token
  (`(W_U^T · W_O · result_h)[expected]`).

The first is a system-level test, the second is a head-level test —
the latter isolates whether the induction head is *trying* to push the
right answer even when the model overall fails.

## Headline numbers

| prompt | model top-1 | expected | rank of expected | head logit-effect on expected |
|---|---|---|---|---|
| exact_copy | ` the` | ` Paris` | 3278 | +0.105 |
| capitalization | `John` | `hello` | 692 | **+2.112** |
| synonym | ` the` | ` mat` | 109 | +0.364 |
| translation | `dog` | ` chien` | 36 | **+4.332** |
| type_shift | `apple` | ` fruit` | 23 | **+3.578** |

## Discussion

The 2L model's top-1 prediction is wrong on every prompt — these are
tiny attention-only checkpoints, not LLMs, and they can't actually
produce the expected continuation as the most likely next token. So
the "system-level" generality test fails as expected for a model this
small.

But the **head-level logit-effect from L1 H6 is positive on the
expected token in 4 / 5 prompts**, with strong signal on three of
them:

- translation `dog → chien`: **+4.33**
- type-shift `orange → fruit`: **+3.58**
- casing `john → hello`: **+2.11**

That is, the head individually *is* pushing positive logit toward the
right continuation — it's the rest of the model that can't get the
answer to top-1, presumably because of insufficient capacity in the
small `attn-only-2l`.

This is a useful methodological observation:

> The head-level analysis can isolate the right signal even when the
> model's behavior is bottlenecked elsewhere.

It's exactly the kind of dissociation between *what a circuit is doing*
and *what the model overall outputs* that the framework paper argues
mechanistic interpretability should provide.

## Caveats

- Five prompts is a tiny sample; this is more "harness + first
  numbers" than "comprehensive evaluation."
- The exact_copy result is low (logit-effect +0.105). On reflection
  this may be because `Paris` doesn't tokenise as a single token in
  this checkpoint's vocabulary, or because the prompt is long enough
  that L1 H6's attention spreads. Worth an ablation.
- Larger models (e.g., `gpt2-small` via TransformerLens) would let us
  test whether system-level top-1 also reproduces — this is a natural
  follow-up.
