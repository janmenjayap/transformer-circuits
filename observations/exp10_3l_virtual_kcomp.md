# Exp 10 — 3L Composition with Virtual Heads (extension)

## What it reproduces

This is an **extension beyond the framework paper**. The paper formalises
2L composition; the natural question for 3L is whether a layer-2 head
K-composes more strongly with a *virtual* L0+L1 head (built from
V-composition) than with any raw single-layer head. A high
"virtual-over-raw" score would be evidence that the 3L model develops
circuits requiring true depth-3 paths.

## How we ran it

`scripts/exp10_3l_virtual_kcomp.py` on `attn-only-3l`. For each L2 head:

- compute raw K-composition with each L0 head and each L1 head;
- compute K-composition with each (L0 h0 → L1 h1) virtual head built as
  `W_OV[0, h0] · W_OV[1, h1]` (TL convention);
- report the best partner of each kind and `Δ = virtual − raw`.

## Headline numbers

| L2 head | best virtual | virtual K-comp | best raw | raw K-comp | Δ |
|---|---|---|---|---|---|
| 7 | L0 H3 → L1 H7 | 0.0804 | L0 H3 | 0.0753 | **+0.0051** |
| 4 | L0 H4 → L1 H3 | 0.0573 | L0 H4 | 0.0522 | **+0.0051** |
| 3 | L0 H1 → L1 H7 | 0.0846 | L1 H7 | 0.0817 | +0.0029 |
| 2 | L0 H6 → L1 H4 | 0.0555 | L0 H6 | 0.0551 | +0.0004 |
| 0 | L0 H4 → L1 H4 | 0.0443 | L0 H4 | 0.0448 | −0.0005 |
| 6 | L0 H4 → L1 H3 | 0.0451 | L0 H4 | 0.0467 | −0.0015 |
| 1 | L0 H4 → L1 H3 | 0.0682 | L0 H4 | 0.0702 | −0.0020 |
| 5 | L0 H0 → L1 H3 | 0.0369 | L0 H1 | 0.0402 | −0.0033 |

(After the transpose-bug fix in `VERIFICATION.md`.)

## Discussion

**Mixed result, not a clear win for depth-3 paths.** Of 8 L2 heads:

- 4/8 prefer a virtual partner (positive Δ);
- 4/8 prefer a raw partner (negative Δ);
- the magnitude of Δ is small in both directions (≤ 0.0051).

The strongest "virtual wins" cases are L2 H7 (Δ = +0.0051, prefers
L0 H3 → L1 H7 over raw L0 H3) and L2 H4 (Δ = +0.0051, prefers
L0 H4 → L1 H3 over raw L0 H4). These suggest the L2 heads are reading
mildly composed signals rather than pure single-layer outputs.

But the deltas are tiny — order 5% on top of K-comp scores in the 0.04–
0.10 range. So in this small 3L checkpoint, **K-composition with depth-3
virtual heads is real but weak**. The 3L model isn't strongly leaning on
depth-3 paths for K-composition (cf. Exp 11, where its induction scores
are also notably weaker than the 2L's).

## Caveats

- The K-composition score is structural; behavioral evidence (per Exp 7)
  would be more conclusive.
- `attn-only-3l` may be small enough that depth-3 circuits don't have
  much room to develop. Larger checkpoints (or models with MLPs) might
  show this differently — but those are out of scope here.
