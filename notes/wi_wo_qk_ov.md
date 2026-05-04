# W_I and W_O: Reading and Writing the Residual Stream

![Residual stream virtual weights](images/residual_stream_virtual_weights.png)

## The residual stream view

In "A Mathematical Framework for Transformer Circuits" (Elhage et al., 2021), each component (attention head or MLP layer) is recast as a simple **read → compute → write** operation on the residual stream:

- **W_I** (input / read matrix): projects the residual stream *into* the component's internal space.
- **W_O** (output / write matrix): projects the component's result *back out* into the residual stream.

---

## Single layer l: complete expression

Start from the raw attention computation. For each destination position $i$ and source position $j$, define:

$$q_i^l = W_Q^l\, x_i^l, \quad k_j^l = W_K^l\, x_j^l, \quad v_j^l = W_V^l\, x_j^l$$

The attention logit and pattern are:

$$a_{ij}^l = \frac{{q_i^l}^\top k_j^l}{\sqrt{d_{\text{head}}}} = \frac{{x_i^l}^\top (W_Q^l)^\top W_K^l\, x_j^l}{\sqrt{d_{\text{head}}}}$$

$$A_{ij}^l = \text{softmax}_j\!\left(a_{ij}^l\right)$$

The head output written back to the residual stream at position $i$ is:

$$\Delta x_i^l = W_O^l \sum_j A_{ij}^l\, v_j^l = W_O^l \sum_j A_{ij}^l\, W_V^l\, x_j^l$$

### How softmax is handled

Softmax is **not linearized or removed** — it is the only non-linearity the paper keeps explicitly. $A^l$ is a data-dependent mixing matrix: once it is fixed, everything else is linear. This lets the expression be split into two independent circuits.

### Factoring into W_I and W_O

Pulling the constant matrices outside the sum:

$$\Delta x_i^l = \sum_j A_{ij}^l \cdot \underbrace{W_O^l W_V^l}_{W_{OV}^l} \cdot x_j^l$$

and substituting back into the logit:

$$a_{ij}^l = \frac{1}{\sqrt{d_{\text{head}}}}\, {x_i^l}^\top \underbrace{(W_Q^l)^\top W_K^l}_{W_{QK}^l}\, x_j^l$$

This gives the two virtual weights:

$$\boxed{W_{QK}^l = (W_Q^l)^\top W_K^l \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}}$$

$$\boxed{W_{OV}^l = W_O^l\, W_V^l \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}}$$

| Circuit | Role | Original matrices | Virtual weight |
|---------|------|------------------|---------------|
| **QK** | $W_I$ — reads to decide *where* to attend | $W_Q^l,\ W_K^l$ | $W_{QK}^l = (W_Q^l)^\top W_K^l$ |
| **OV** | $W_I$ reads, $W_O$ writes — decides *what* to move | $W_V^l,\ W_O^l$ | $W_{OV}^l = W_O^l W_V^l$ |

---

## Virtual weights across layers

Because all these operations are linear, you can "multiply through" the residual stream across layers. If layer ℓ writes with W_O^ℓ and layer ℓ' > ℓ reads with W_I^{ℓ'}, their composed effect on the residual stream is:

```
W_I^{ℓ'} W_O^ℓ
```

This is the **virtual weight** shown in the right panel of the diagram (e.g. W_I³ W_O² and W_I³ W_O¹). It describes a direct, layer-skipping linear pathway through the model — a key insight for identifying circuits that span multiple layers.

Because layers use different subspaces of the residual stream, a layer can route information selectively to specific later layers (or not interact with them at all) by the choice of subspace its W_O writes into.

---

## Summary

| Symbol | What it is | In attention terms |
|--------|------------|--------------------|
| W_I | Read projection from residual stream | W_Q, W_K (QK circuit) or W_V (OV circuit) |
| W_O | Write projection back to residual stream | W_O (OV circuit) |
| W_QK = W_Q^T W_K | Virtual QK weight (d_model × d_model) | Attention pattern |
| W_OV = W_O W_V | Virtual OV weight (d_model × d_model) | Information moved |
| W_I^{ℓ'} W_O^ℓ | Cross-layer virtual weight | Layer ℓ → layer ℓ' pathway |

**Reference:** Elhage et al. (2021), *A Mathematical Framework for Transformer Circuits*, Transformer Circuits Thread. §3 "Attention Heads as Low-Rank Matrices".
