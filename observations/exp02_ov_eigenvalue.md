# Exp 2 — OV Eigenvalue Copying Score (1L)

## What it reproduces

**Framework paper, "One-Layer Transformers" section, *Eigenvalue copying
score*.** Claim: each 1L head's full OV circuit in token space
`W_E @ W_V[h] @ W_O[h] @ W_U` is rank-≤-d_head, and a head whose non-zero
eigenvalues are concentrated on the positive real axis is a *copying head*
(its OV maps source tokens to themselves or near-variants). The paper
defines

```
copying_score(h) = sum(Re(λ_i) where Re(λ_i) > 0) / sum(|λ_i|)
```

and reports that a subset of 1L heads have very high copying scores (close
to 1.0). It also visualises the eigenvalue scatter on the complex plane.

## How we ran it

We exploit `eig(AB) = eig(BA) ∪ {0}` to compute the spectrum of the
50K×50K matrix from a `[d_head, d_head]` reduction:
`BA = (W_O W_U)(W_E W_V)`.

## Headline numbers

`attn-only-1l` (8 heads):

| layer | head | copying_score |
|---|---|---|
| 0 | 3 | 0.9998 |
| 0 | 0 | 0.998 |
| 0 | 4 | 0.982 |
| 0 | 7 | 0.977 |
| 0 | 6 | 0.943 |
| 0 | 2 | 0.838 |
| 0 | 1 | 0.222 |
| 0 | 5 | 0.198 |

Eigenvalue spectra plot: `outputs/figures/exp02_ov_eigenvalues_1l.png`.

## Discussion

**Six of eight heads (75%) have copying score > 0.83**, and four are above
0.97. Two heads (H1, H5) are clearly *not* copying heads — they sit near
0.2, indicating their non-zero eigenvalues are roughly balanced between
positive and negative real parts.

This matches the paper's claim that 1L attention-only models predominantly
host copying-style heads (which is what makes the skip-trigram analysis of
Exp 3 meaningful). The non-copying heads H1 and H5 are doing something
*else* — they could be writing tokens that sit "near" the source in a more
contextual sense.

## Caveats

- The full vocab×vocab eigendecomposition would be infeasible (≈9 GB
  matrix); the d_head trick is mathematically exact for non-zero
  eigenvalues, which is what the score depends on.
- A copying score of 0.9998 (like H3) means the OV circuit is essentially
  the identity on the relevant subspace — useful for Exp 3, where we hunt
  for skip-trigram bug examples that need a *less* identity-like OV.
