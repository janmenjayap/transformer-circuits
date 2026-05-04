# Attention as a Tensor Product

![Attention tensor product](images/attention_tensor_product.png)

## Notation conventions

| Symbol | Meaning | Value |
|--------|---------|-------|
| $C$ | context length (number of tokens) | — |
| $D$ | residual stream dimension | — |
| $H$ | number of attention heads | — |
| $P$ | head dimension | $P = D / H$ |
| $N$ | vocabulary size | — |

---

## Variables and their dimensions

| Variable | Shape | Description |
|----------|-------|-------------|
| $x$ | $\mathbb{R}^{CD}$ | full residual stream, all tokens vectorized (C tokens × D dims) |
| $x_i$ | $\mathbb{R}^{D}$ | residual stream at token $i$ |
| $W_V$ | $\mathbb{R}^{P \times D}$ | value projection: reads from residual stream into head space |
| $v_i = W_V x_i$ | $\mathbb{R}^{P}$ | value vector at token $i$ |
| $A$ | $\mathbb{R}^{C \times C}$ | attention pattern (softmax output); $A_{i,j}$ = weight from $i$ to $j$ |
| $r_i = \sum_j A_{i,j} v_j$ | $\mathbb{R}^{P}$ | aggregated result vector at token $i$ |
| $W_O$ | $\mathbb{R}^{D \times P}$ | output projection: writes from head space back to residual stream |
| $h(x)_i = W_O r_i$ | $\mathbb{R}^{D}$ | head output at token $i$ |
| $h(x)$ | $\mathbb{R}^{CD}$ | full head output, all tokens vectorized |

---

## The three-factor tensor product form

The paper writes the full computation as:

$$h(x) = (\text{Id} \otimes W_O) \cdot (A \otimes \text{Id}) \cdot (\text{Id} \otimes W_V) \cdot x$$

Each factor and its shape:

| Factor | Shape | Role |
|--------|-------|------|
| $x$ | $\mathbb{R}^{CD}$ | input residual stream (all tokens) |
| $(\text{Id} \otimes W_V)$ | $\mathbb{R}^{CP \times CD}$ | apply $W_V$ ($P{\times}D$) independently to each of the $C$ tokens |
| $(A \otimes \text{Id})$ | $\mathbb{R}^{CP \times CP}$ | mix across $C$ tokens using $A$ ($C{\times}C$), identity on head dim $P$ |
| $(\text{Id} \otimes W_O)$ | $\mathbb{R}^{CD \times CP}$ | apply $W_O$ ($D{\times}P$) independently to each of the $C$ tokens |

The $\otimes$ (Kronecker / tensor product) encodes exactly what operates on *position* and what operates on *features*:
- $\text{Id} \otimes M$ — apply matrix $M$ to the feature dimension of every token, independently.
- $A \otimes \text{Id}$ — mix tokens according to $A$, leaving the feature dimension untouched.

---

## Collapsing via the mixed product property

The mixed product property states $(P \otimes Q)(R \otimes S) = (PR) \otimes (QS)$. Applying it:

$$(\text{Id} \otimes W_O)(A \otimes \text{Id})(\text{Id} \otimes W_V) = (A) \otimes (W_O W_V)$$

So the full expression collapses to:

$$\boxed{h(x) = (A \otimes W_O W_V) \cdot x}$$

| Factor | Shape | Role |
|--------|-------|------|
| $A$ | $\mathbb{R}^{C \times C}$ | mixes tokens (which positions talk to which) |
| $W_O W_V$ | $\mathbb{R}^{D \times D}$ | acts on each token's features independently |
| $A \otimes W_O W_V$ | $\mathbb{R}^{CD \times CD}$ | full head operator on the stacked residual stream |

$A$ and $W_O W_V$ are cleanly separated: $A$ is the **where** (data-dependent, contains softmax), $W_O W_V = W_{OV}$ is the **what** (fixed linear map, purely a property of the weights).

---

**Reference:** Elhage et al. (2021), *A Mathematical Framework for Transformer Circuits*, §3 — "Attention Heads as Low-Rank Matrices".
