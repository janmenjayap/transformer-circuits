# Observations

One file per experiment. Each entry has:

- **What it reproduces** — the specific result and which paper / section it
  comes from.
- **Headline numbers** — what we actually measured.
- **Discussion** — what the numbers mean and any surprises.
- **Caveats / open follow-ups**.

Source papers:

- **Framework paper** = Elhage et al., *A Mathematical Framework for Transformer
  Circuits*, Anthropic Transformer Circuits Thread, Dec 2021.
  <https://transformer-circuits.pub/2021/framework/index.html>
- **ICL paper** = Olsson et al., *In-context Learning and Induction Heads*,
  Anthropic Transformer Circuits Thread, Mar 2022.
  <https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html>

Skipped experiments (Exp 8, 12, 17) are not included — they need training or
intricate path-patching that's out of scope for this pass. See `VERIFICATION.md`
for the full code-audit + reproduction status.
