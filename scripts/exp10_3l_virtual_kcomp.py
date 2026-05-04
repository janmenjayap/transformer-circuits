"""Experiment 10 — 3L Composition with Virtual Heads.

In a 3L model, layer-2 heads can K-compose with *virtual* heads built from
L0+L1 V-composition, not just with raw single-layer heads. We compare:

    K-comp(L2 h2, virtual L0 h0 -> L1 h1)
        vs
    K-comp(L2 h2, raw L0 h0)
        vs
    K-comp(L2 h2, raw L1 h1)

For each L2 head, we report its top virtual partner and how much higher
that score is than the best raw-head partner in either L0 or L1.

This tests whether 3L develops circuits that *require* depth-3 paths,
not reducible to single-layer composition.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR  # noqa: E402


def kcomp(W_K_input: torch.Tensor, W_OV_partner: torch.Tensor) -> float:
    """K-composition in TL convention: ||W_OV @ W_K||_F / (||W_K|| ||W_OV||).

    See exp04_composition_scores.py for derivation; the paper formula
    ||paper_W_K @ paper_W_OV||_F equals ||TL_W_OV @ TL_W_K||_F (Frobenius
    transpose-invariance).
    """
    num = torch.linalg.norm(W_OV_partner @ W_K_input)
    den = torch.linalg.norm(W_K_input) * torch.linalg.norm(W_OV_partner)
    return float(num / den) if den > 1e-12 else 0.0


def main() -> None:
    print(f"[exp10] device: {device()}")
    model = load("attn-only-3l")
    n = model.cfg.n_heads
    print(f"[exp10] n_layers={model.cfg.n_layers}, n_heads={n}")

    # OV matrices
    W_OV0 = [model.W_V[0, h].float() @ model.W_O[0, h].float() for h in range(n)]
    W_OV1 = [model.W_V[1, h].float() @ model.W_O[1, h].float() for h in range(n)]

    # Virtual OV's: residual row r -> r @ W_OV[0,h0] -> (...) @ W_OV[1,h1].
    # In TL row convention the composite operator (applied as r @ V) is
    #     V = W_OV[0,h0] @ W_OV[1,h1]
    # (NOT W_OV[1,h1] @ W_OV[0,h0]). The product order is *not*
    # interchangeable when we then K-compose with this virtual head.
    virtual = [[W_OV0[h0] @ W_OV1[h1] for h1 in range(n)] for h0 in range(n)]  # [n][n]

    rows = []
    summary_rows = []
    for h2 in range(n):
        W_K2 = model.W_K[2, h2].float()  # [d, d_head]

        raw0 = np.array([kcomp(W_K2, W_OV0[h]) for h in range(n)])
        raw1 = np.array([kcomp(W_K2, W_OV1[h]) for h in range(n)])
        virt = np.array([[kcomp(W_K2, virtual[h0][h1]) for h1 in range(n)] for h0 in range(n)])

        # best raw partner across L0 + L1
        best_raw_layer = "L0" if raw0.max() >= raw1.max() else "L1"
        best_raw_h = int(np.argmax(raw0)) if best_raw_layer == "L0" else int(np.argmax(raw1))
        best_raw_score = float(max(raw0.max(), raw1.max()))

        # best virtual partner
        v_idx = np.unravel_index(np.argmax(virt), virt.shape)
        best_virt_h0, best_virt_h1 = int(v_idx[0]), int(v_idx[1])
        best_virt_score = float(virt[v_idx])

        for h0 in range(n):
            for h1 in range(n):
                rows.append({
                    "L2_head": h2, "kind": "virtual",
                    "p0": h0, "p1": h1, "kcomp": float(virt[h0, h1]),
                })
        for h in range(n):
            rows.append({"L2_head": h2, "kind": "raw_L0", "p0": h, "p1": -1, "kcomp": float(raw0[h])})
            rows.append({"L2_head": h2, "kind": "raw_L1", "p0": -1, "p1": h, "kcomp": float(raw1[h])})

        summary_rows.append({
            "L2_head": h2,
            "best_virtual_partner": f"L0H{best_virt_h0}->L1H{best_virt_h1}",
            "best_virtual_kcomp": best_virt_score,
            "best_raw_partner": f"{best_raw_layer}H{best_raw_h}",
            "best_raw_kcomp": best_raw_score,
            "delta_virtual_minus_raw": best_virt_score - best_raw_score,
        })

    pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, "exp10_3l_virtual_kcomp.csv"), index=False)
    summary = pd.DataFrame(summary_rows).sort_values("delta_virtual_minus_raw", ascending=False)
    csv = os.path.join(DATA_DIR, "exp10_3l_virtual_kcomp_summary.csv")
    summary.to_csv(csv, index=False)
    print("[exp10] per-L2-head best raw vs best virtual K-comp partner:")
    print(summary.to_string(index=False))
    print(f"[exp10] wrote {csv}")


if __name__ == "__main__":
    main()
