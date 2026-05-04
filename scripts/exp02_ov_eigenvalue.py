"""Experiment 2 — One-Layer OV Circuit Eigenvalue Copying Score.

For each head h, the full OV circuit in token-space is
    M_h = W_E @ W_V[h] @ W_O[h] @ W_U     # [d_vocab, d_vocab]
which has rank ≤ d_head. The non-zero eigenvalues of M = AB equal those of BA
(Sylvester's identity), so we compute the eigenvalues of the much smaller
    BA = (W_O[h] @ W_U) @ (W_E @ W_V[h])  # [d_head, d_head]
which has the same non-zero spectrum as the full vocab×vocab matrix.

Copying score := Re(sum λ_i with Re(λ_i) > 0) / sum |λ_i|.
A head dominated by positive-real eigenvalues is a copying / skip-trigram
candidate.
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.models import device, load  # noqa: E402
from circuits.plotting import DATA_DIR, FIG_DIR, savefig  # noqa: E402

# ── Colours matching the paper palette ──────────────────────────────────────
SALMON      = "#F2D2C4"
ORANGE_EDGE = "#D4703A"
ORANGE_BG   = "#FEF4EE"
BLUE_DOT    = "#5B8DB8"
COPY_THRESH = 0.5


# ── Core computation ─────────────────────────────────────────────────────────

def head_eigenvalues(model, layer: int, head: int) -> np.ndarray:
    """Eigenvalues of the OV circuit in token-space (via the d_head reduction)."""
    W_E = model.W_E.float()
    W_U = model.W_U.float()
    W_V = model.W_V[layer, head].float()
    W_O = model.W_O[layer, head].float()
    BA = (W_O @ W_U) @ (W_E @ W_V)
    return torch.linalg.eigvals(BA).cpu().numpy()


def copying_score(eigs: np.ndarray) -> float:
    pos   = np.real(eigs[np.real(eigs) > 0]).sum()
    denom = np.abs(eigs).sum()
    return float(pos / denom) if denom > 1e-12 else 0.0


# ── Polar subplot helper ──────────────────────────────────────────────────────

def _draw_polar_head(ax, eigs: np.ndarray, head_idx: int,
                     score: float, is_copying: bool) -> None:
    """Plot eigenvalues on a single polar log-scale axes."""
    mags   = np.abs(eigs)
    angles = np.angle(eigs)
    valid  = mags > 1e-8
    mags, angles = mags[valid], angles[valid]

    ax.set_rscale("log")
    ax.scatter(angles, mags, s=10, alpha=0.75,
               color=BLUE_DOT, linewidths=0, zorder=5)

    if is_copying and len(mags):
        rlo, rhi = ax.get_ylim()
        theta_fill = np.linspace(-np.pi / 2, np.pi / 2, 300)
        ax.fill_between(theta_fill, rlo, rhi,
                        color=SALMON, alpha=0.55, zorder=1)

    ax.set_rticks([])
    ax.set_xticks(np.linspace(0, 2 * np.pi, 8, endpoint=False))
    ax.set_xticklabels(["0°", "", "90°", "", "180°", "", "270°", ""], size=4)
    ax.tick_params(labelsize=4)
    ax.set_title(f"H{head_idx}  {score:.2f}", size=6.5, pad=2)
    ax.set_facecolor("white")
    ax.spines["polar"].set_linewidth(0.5)


# ── Paper-style polar figure ──────────────────────────────────────────────────

def plot_paper_polar_figure(spectra: dict, df: pd.DataFrame, d_head: int) -> plt.Figure:
    """
    Reproduce the paper's polar-log eigenvalue panel.
    Layout (2 rows):
      col 0            : non-copying heads (no salmon, outside orange box)
      cols 1 .. n_cc   : copying heads sorted ascending (left = worst → right = best)
    Plus right-side panel with log-scale note and random-init reference.
    """
    sdf     = df.sort_values("copying_score", ascending=True).reset_index(drop=True)
    heads   = sdf["head"].tolist()
    scores  = sdf["copying_score"].tolist()

    noncopy_heads  = [h for h, s in zip(heads, scores) if s < COPY_THRESH]
    noncopy_scores = [s for h, s in zip(heads, scores) if s < COPY_THRESH]
    copy_heads     = [h for h, s in zip(heads, scores) if s >= COPY_THRESH]
    copy_scores    = [s for h, s in zip(heads, scores) if s >= COPY_THRESH]

    n_nc       = len(noncopy_heads)
    n_cp       = len(copy_heads)
    n_cp_cols  = (n_cp + 1) // 2          # cols needed for copying heads (=3)
    n_cols     = 1 + n_cp_cols             # total cols in main grid (=4)
    n_rows     = 2

    fig = plt.figure(figsize=(15, 5.2))
    fig.patch.set_facecolor("white")
    plt.rcParams.update({"figure.autolayout": False})

    # ── Title ────────────────────────────────────────────────────────────────
    fig.text(0.02, 0.97, "Eigenvalue analysis of ",
             fontsize=10.5, va="top")
    fig.text(0.195, 0.97, "first layer",
             fontsize=10.5, va="top", fontweight="bold")
    fig.text(0.295, 0.97, " attention head OV circuits",
             fontsize=10.5, va="top")
    rule = fig.add_axes([0.02, 0.925, 0.69, 0.002])
    rule.axhline(0.5, color="#999", lw=0.8)
    rule.set_axis_off()

    # ── Count annotation ─────────────────────────────────────────────────────
    cx = 0.40
    fig.text(cx, 0.91,
             f"{n_cp}/{n_cp + n_nc} of layer 1 heads have mostly positive "
             "OV eigenvalues,",
             fontsize=9.5, va="top", ha="center",
             color="#C05228", fontweight="bold")
    fig.text(cx, 0.85,
             "and appear to significantly perform copying",
             fontsize=9.5, va="top", ha="center", color="#C05228")

    # ── Main grid of polar subplots ───────────────────────────────────────────
    gs = fig.add_gridspec(
        n_rows, n_cols,
        left=0.03, right=0.70,
        top=0.74, bottom=0.09,
        wspace=0.32, hspace=0.50,
    )

    # Non-copying (col 0)
    nc_axes = []
    for row, (h, s) in enumerate(zip(noncopy_heads[:n_rows], noncopy_scores[:n_rows])):
        ax = fig.add_subplot(gs[row, 0], projection="polar")
        _draw_polar_head(ax, spectra[h], h, s, is_copying=False)
        nc_axes.append(ax)

    # Copying (cols 1 .. n_cp_cols), row-major order
    cp_axes = []
    cp_positions = [(r, c) for r in range(n_rows) for c in range(1, 1 + n_cp_cols)]
    for idx, (h, s) in enumerate(zip(copy_heads, copy_scores)):
        row, col = cp_positions[idx]
        ax = fig.add_subplot(gs[row, col], projection="polar")
        _draw_polar_head(ax, spectra[h], h, s, is_copying=True)
        cp_axes.append(ax)

    # ── Orange box around copying section ────────────────────────────────────
    fig.canvas.draw()          # force layout so get_position() is accurate
    pad = 0.013
    x0 = min(ax.get_position().x0 for ax in cp_axes) - pad
    x1 = max(ax.get_position().x1 for ax in cp_axes) + pad
    y0 = min(ax.get_position().y0 for ax in cp_axes) - pad
    y1 = max(ax.get_position().y1 for ax in cp_axes) + pad

    box = mpatches.FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0.005",
        linewidth=2, edgecolor=ORANGE_EDGE, facecolor=ORANGE_BG,
        transform=fig.transFigure, zorder=0,
    )
    fig.add_artist(box)

    # ── Bottom arrows / labels ────────────────────────────────────────────────
    arrow_kw = dict(fontsize=8, va="top", color="#555",
                    transform=fig.transFigure)
    fig.text(0.03, 0.065,
             "←  non-positive eigenvalues\n    not copying heads?", **arrow_kw)
    fig.text(0.70, 0.065,
             "positive eigenvalues  →\ncopy heads?",
             ha="right", **arrow_kw)

    # ── Right panel ───────────────────────────────────────────────────────────
    rx = 0.725
    fig.text(rx, 0.89,
             "We use a ", fontsize=8.5, va="top")
    fig.text(rx + 0.067, 0.89,
             "log scale", fontsize=8.5, va="top", fontweight="bold")
    fig.text(rx + 0.133, 0.89,
             " to represent magnitude,", fontsize=8.5, va="top")
    fig.text(rx, 0.84,
             "since it varies by many orders of magnitude.",
             fontsize=8.5, va="top")

    # Random-init reference polar plot
    np.random.seed(42)
    rand_eigs  = np.linalg.eigvals(np.random.randn(d_head, d_head))
    rand_mags  = np.abs(rand_eigs)
    rand_ang   = np.angle(rand_eigs)
    ax_rand    = fig.add_axes([0.875, 0.25, 0.105, 0.35], projection="polar")
    ax_rand.set_rscale("log")
    ax_rand.scatter(rand_ang, rand_mags, s=8, alpha=0.6,
                    color=BLUE_DOT, linewidths=0)
    ax_rand.set_rticks([])
    ax_rand.set_xticks([])
    ax_rand.yaxis.set_major_formatter(mticker.NullFormatter())
    ax_rand.yaxis.set_minor_formatter(mticker.NullFormatter())
    for lbl in ax_rand.get_xticklabels() + ax_rand.get_yticklabels():
        lbl.set_visible(False)
    ax_rand.tick_params(left=False, bottom=False, labelsize=0)
    ax_rand.set_facecolor("#DCF0F8")
    ax_rand.spines["polar"].set_linewidth(0.5)

    fig.text(rx, 0.68,
             "Eigenvalue distribution\nfor randomly initialized\n"
             "weights. Note that the\nmostly — and in some\ncases, entirely—"
             " positive\neigenvalues we observe\nare very different from\n"
             "what we randomly expect.",
             fontsize=7.5, va="top", color="#333")

    return fig


# ── Original Cartesian scatter (kept for reference) ───────────────────────────

def plot_cartesian_figure(spectra: dict, df: pd.DataFrame, n_heads: int) -> plt.Figure:
    cols      = 4
    rows_plot = (n_heads + cols - 1) // cols
    fig, axes = plt.subplots(rows_plot, cols, figsize=(3 * cols, 3 * rows_plot))
    axes      = np.array(axes).reshape(rows_plot, cols)
    for h in range(n_heads):
        ax   = axes[h // cols, h % cols]
        eigs = spectra[h]
        ax.scatter(eigs.real, eigs.imag, s=18, alpha=0.7)
        ax.axhline(0, lw=0.5, color="k", alpha=0.5)
        ax.axvline(0, lw=0.5, color="k", alpha=0.5)
        cs = float(df.loc[df["head"] == h, "copying_score"].iloc[0])
        ax.set_title(f"L0 H{h}  copy={cs:.2f}")
        ax.set_xlabel("Re λ")
        ax.set_ylabel("Im λ")
    for h in range(n_heads, rows_plot * cols):
        axes[h // cols, h % cols].axis("off")
    fig.suptitle("Exp 2 — OV-circuit eigenvalues, attn-only-1l", y=1.02)
    return fig


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"[exp02] device: {device()}")
    model   = load("attn-only-1l")
    n_heads = model.cfg.n_heads
    d_head  = model.cfg.d_head
    print(f"[exp02] n_heads = {n_heads}, d_head = {d_head}")

    rows    = []
    spectra = {}
    for h in range(n_heads):
        eigs      = head_eigenvalues(model, layer=0, head=h)
        cs        = copying_score(eigs)
        spectra[h] = eigs
        rows.append({"layer": 0, "head": h, "copying_score": cs})

    df  = pd.DataFrame(rows).sort_values("copying_score", ascending=False)
    csv = os.path.join(DATA_DIR, "exp02_copying_scores.csv")
    df.to_csv(csv, index=False)
    print(f"\n[exp02] copying scores (sorted):\n{df.to_string(index=False)}")

    # Paper-style polar figure
    fig_polar = plot_paper_polar_figure(spectra, df, d_head)
    path_polar = savefig(fig_polar, "exp02_ov_eigenvalues_polar_1l")
    plt.close(fig_polar)
    print(f"[exp02] wrote {path_polar}")

    # Cartesian scatter (reference)
    fig_cart = plot_cartesian_figure(spectra, df, n_heads)
    path_cart = savefig(fig_cart, "exp02_ov_eigenvalues_1l")
    plt.close(fig_cart)
    print(f"[exp02] wrote {path_cart}")


if __name__ == "__main__":
    main()
