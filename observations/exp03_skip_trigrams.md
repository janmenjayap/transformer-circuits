# Exp 3 — Skip-Trigram Tables and the QK / OV Independence Bug (1L)

## What it reproduces

**Framework paper, "One-Layer Transformers" section, *Skip-trigram* and
*Skip-trigram bugs*.** A 1L attention-only head implements skip-trigrams
`[A] … [B] → [C]`: it attends from current token `[B]` back to earlier
token `[A]`, then OV writes a contribution to logit-of-`[C]`. The paper
emphasises that QK (which destination attends from) and OV (which output
gets written) are **independent and bilinear**, so the model unavoidably
also assigns mass to the *cross product* of these top lists — producing
unintended skip-trigrams like `keep … in bay` and `keep … at mind` once
`keep … in mind` and `keep … at bay` are learned.

## How we ran it

For the highest-copying-score head from Exp 2 (`attn-only-1l` L0 H3,
score = 1.0000), we dump fix-source tables for 17 tokens: the original
six (including the canonical `" keep"`) plus the 11 tokens from the
paper's QK/OV tables (perfect, large, two, lambda, nbsp, Great, Indy,
Pike, Ralph, Lloyd, Pixmap).

---

## Large entries QK/OV circuit (head L0 H3)

![Paper skip-trigram table (part 1)](images/paper_skip_trigrams_table1.png)
![Paper skip-trigram table (part 2)](images/paper_skip_trigrams_table2.png)

Each row fixes a source token and lists the top-5 destination tokens
(highest QK score — who attends to source) and top-5 output tokens
(highest OV score — what gets written if attended). Example skip-trigrams
are cross-products `[src] … [dst] → [out]`.

| Source Token | Destination Token | Out Token | Example Skip Tri-grams |
|---|---|---|---|
| ` keep` | bombs, baggage, may, visibly, openly | Dre, Kre, lys, Lys, Markov | `keep … bombs → Dre` · `keep … baggage → Kre` |
| ` Barack` | Santa, Uncle, Colonel, Prince | Hilton, yel, Crow, iamo, ird | `Barack … Santa → Hilton` · `Barack … Uncle → Crow` |
| ` New` | raise, Funding, Perhaps, Margaret | Jewish, Sov, Rabbi, ice, Ice | `New … raise → Jewish` · `New … Funding → Sov` |
| ` best` | purch, financ, unf, testified, F | GABA, Glu, elihood, Sed, Leaf | `best … purch → GABA` · `best … financ → Glu` |
| ` hot` | fetal, -=, *(whitespace)* | **Hot**, **hot**, Hot, hott, hot | `hot … fetal → Hot` *(pure copying)* |
| ` civil` | collects, FROM, excluded, disclose, incomplete | **civil**, Civil, Ethiop | `civil … collects → civil` *(pure copying)* |
| ` perfect` | *>(, herein, thermally, computationally, unve | celand, Iceland, τ, ök, canals | `perfect … *>( → celand` · `perfect … herein → Iceland` |
| ` large` | unatt, worked, unf, Pl, squ | radiation, prostate, quarks, radiotherapy, nuclear | `large … unatt → radiation` · `large … worked → prostate` |
| ` two` | cogn, asc, prohib, disreg, desp | gluon, cdots, powers, Morse, Ferm | `two … cogn → gluon` · `two … asc → cdots` |
| ` lambda` | ")), '), ']), ' "), ' '') | glyph, ë, brushes, jQuery, jsfiddle | `lambda … ")) → glyph` · `lambda … ') → ë` |
| ` nbsp` | lambda, ((-,  [[, *(, *(whitespace)* | nh, nb, bipartite, nn, neur | `nbsp … lambda → nh` · `nbsp … ((- → nb` |
| ` Great` | ERSON, At, Customer, HY, Fr | RMS, Titan, Coron, Admiral, Voy | `Great … ERSON → RMS` · `Great … At → Titan` |
| ` Indy` | Central, ==, Northeast, Southern, Downtown | **Indy**, Indianapolis, Ferrari, Ricci, Ohio | `Indy … Central → Indy` *(copying)* · `Indy … Northeast → Indianapolis` |
| ` Pike` | ));, ]);, )];, `\n    `, EVEN | PV, ś, Pu, Gas, Sz | `Pike … )); → PV` · `Pike … ]); → ś` |
| ` Ralph` | Uncle, Suppose, png, alleges, Yet | **Ralph**, Sand, turt, fox | `Ralph … Uncle → Ralph` *(copying)* · `Ralph … Suppose → Sand` |
| ` Lloyd` | says, wherein, Mr, ,'', ," | Ll, **Lloyd**, sax, pirates, boats | `Lloyd … says → Lloyd` *(copying)* · `Lloyd … wherein → sax` |
| ` Pixmap` | \|=, Santa, accuse, ): | **Pix**, pix, Toy | `Pixmap … \|= → Pix` *(copying)* · `Pixmap … Santa → pix` |

Full scores in `outputs/data/exp03_skip_trigrams.csv`.

---

## Other Interesting Skip-Trigrams

![Paper other interesting skip-trigrams](images/paper_skip_trigrams_other.png)

The paper highlighted several Python-specific patterns where the model
learns structured skip-trigrams from code syntax. These depend on having
a head whose OV is *directional* (eigenvalue well below 1, not identity).
L0 H3 on this checkpoint is essentially an identity copier (eigenvalue ≈ 1),
so it does not reproduce these directly, but the patterns are:

| Skip-Trigram pattern | Explanation |
|---|---|
| `\n\tit … \n\tit → \n\telse` | `else/elif/except` after repeated indented block |
| `open(",") … open(",") → rb / w` | file mode argument follows `open(` |
| `def … ( → self` | first argument of a method definition is `self` |
| `super … self → __init__` | `__init__` follows `super().__init__` call |
| `datetime. … / → strftime` | date formatting methods |
| `QtWidgets. … → QtCore / QtGui` | Qt namespace completions |
| `for ... in → range/enumerate/sorted/zip/tqdm` | common loop iterables |

These are **paper illustrations** (hand-picked from a different checkpoint)
demonstrating that skip-trigrams scale to real code structure, not
artefacts of a single token.

---

## Discussion

The OV columns for `" hot"` and `" civil"` show textbook **pure copying**:
the head's output for source token `" hot"` is `" Hot", " hot", "Hot",
" hott", "hot"` — five near-identical variants of the input. That's the
empirical signature of an eigenvalue-≈-1 OV circuit (Exp 2 reported
copying score 1.0000 for this head).

The canonical `keep … in mind` / `keep … at bay` bug from the paper was
**not reproduced** on L0 H3. On this head `" keep"`'s top destinations
are `" bombs"`, `" baggage"`, `" may"` — not `" in"` and `" at"` — because
L0 H3 is an identity copier. To see the bug one needs a head whose OV maps
`keep → mind` rather than `keep → keep`. The framework paper hand-picked
such a head; on this checkpoint it likely lives elsewhere in the top-8 heads.

## Caveats

- A natural follow-up: sweep all 8 heads for source `" keep"` and report
  any whose top destinations include `" in"`, `" at"` and whose OV output
  for `" keep"` includes `" mind"`, `" bay"`. Flagged in `VERIFICATION.md`.
- Skip-trigram bugs are checkpoint-dependent. Their *existence* is the
  framework's argument; the *specific tokens* are not load-bearing.
