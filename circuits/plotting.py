"""Shared plotting setup: paper-friendly matplotlib style and output paths."""
from __future__ import annotations

import os
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = "/sensei-fs/users/janmenjayap/paper-pe-charcha/transformer-circuits"
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
DATA_DIR = os.path.join(ROOT, "outputs", "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

mpl.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": True,
    }
)


def savefig(fig: plt.Figure, name: str) -> str:
    """Save a figure as PNG into outputs/figures/. Returns the saved path."""
    if not name.endswith(".png"):
        name = name + ".png"
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    return path
