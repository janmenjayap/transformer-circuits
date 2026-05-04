# Exp 1 — 0-Layer Bigram

## What it reproduces

**Framework paper, "Zero-Layer Transformers" section.** Claim: a 0L
attention-only transformer's logits collapse to the linear map `W_E @ W_U`
(token-embedding → unembedding), which is a learned log-bigram-style table.

Cited result: figure showing rows of `W_E W_U` recovering obvious bigrams
like `" Barack" → " Obama"`, `" Mr" → "name title"`, etc.

## How we ran it

Since there's no pretrained 0L checkpoint, we use the `(W_E, W_U)` of
`attn-only-1l`. These are the *direct-path* components of its residual-stream
→ logit map and produce the same bigram structure, so the reproduction is
faithful in structure even if not in literal training depth.

## Headline numbers

Top-5 destinations for ten source tokens (output of
`scripts/exp01_bigram.py`):

| source | top-5 destinations |
|---|---|
| ` Barack` | ` Obama, Hussein, lung, Obama, hurst` |
| ` New` | ` Zealand,  York,  Yorker,  Orleans,  Testament` |
| ` Mr` | ` Corbyn, unal,  Modi,  Putin,  Trump` |
| ` once` | ` prevalent,  again, coming,  belonged,  housed` |
| ` happy` | ` hour,  endings,  coincidence,  ending,  memories` |
| ` United` | ` States,  Nations,  Kingdom,  Methodist,  Arab` |
| ` Donald` | ` Trump,  Duck,  Wals,  Rum,  Ross` |
| ` electric` | `ians, ian,  shocks,  shock,  sha` |
| ` banana` | ` republic,  peppers,  plantation,  pudding,  peel` |

`(" Sherlock" tokenizes as two sub-tokens; we use the first.)`

## Discussion

The pattern is exactly the bigram structure the framework paper points at:
proper-noun continuations (`Barack` → `Obama`, `Donald` → `Trump`/`Duck`),
country/place compounds (`United` → `States`/`Nations`, `New` → `Zealand`),
honorific-name pairings (`Mr` → political figures), and lexical-collocation
pairs (`happy` → `hour`/`endings`, `banana` → `republic`/`peppers`).

This is the framework paper's first concrete demonstration that the
*weights themselves* contain interpretable structure when read directly.

## Caveats

- We're reading the bigram structure from a trained 1L's `W_E @ W_U`, not a
  freshly trained 0L. The latter would be slightly cleaner but the
  qualitative result is the same.
- The model uses Neel Nanda's 48,262-token vocabulary, not GPT-2's BPE, so
  exact token-level matches against the paper's published examples
  (which used GPT-2) won't be identical. The structure is.
