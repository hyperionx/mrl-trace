"""Compact plotting style shared by the release figures."""
from __future__ import annotations

PALETTE = {
    "device": "#22a884",
    "exponential": "#414487",
    "linear": "#297d8d",
    "control": "#9aa6b2",
    "reference": "#c0392b",
    "gold": "#9bd746",
    "ink": "#2b2b2b",
    "grid": "#c8d0d8",
    "violet": "#423078",
    "slate": "#7f7f7f",
    "rose": "#34618b",
    "pale": "#8d99a6",
    "reward": "#431563",
    "copper": "#6aca5a",
    "teal": "#46b96f",
    "guide": "#8a949f",
}

DEVICE = PALETTE["device"]
COMPARATOR = PALETTE["exponential"]
LINEAR = PALETTE["linear"]
CONTROL = PALETTE["control"]
REFERENCE = PALETTE["reference"]
INK = PALETTE["ink"]
GRID = PALETTE["grid"]
VIOLET = PALETTE["violet"]
REWARD = PALETTE["reward"]
GUIDE = PALETTE["guide"]


def apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 120,
        "figure.facecolor": "white",
        "savefig.dpi": 400,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.8,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.6,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "figure.titlesize": 8.6,
        "axes.titleweight": "normal",
        "axes.labelpad": 2.5,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.5,
        "grid.alpha": 1.0,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.borderaxespad": 0.4,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "legend.labelspacing": 0.35,
    })


def house_grid(ax) -> None:
    ax.grid(True, color=PALETTE["grid"], linewidth=0.5, alpha=1.0)
    ax.set_axisbelow(True)


def panel(ax, letter: str) -> None:
    ax.set_title(str(letter).strip("(). "), loc="left", fontweight="bold", fontsize=8.6)
    house_grid(ax)


def sequential(count: int, low: float = 0.10, high: float = 0.85):
    import matplotlib.colors as colours
    import numpy as np

    ramp = colours.LinearSegmentedColormap.from_list(
        "mrl_fill",
        ["#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"])
    return [ramp(value) for value in np.linspace(low, min(high, 0.85), max(count, 1))]
