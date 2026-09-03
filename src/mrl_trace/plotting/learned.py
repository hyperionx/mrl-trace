"""Timing-dependent learned credit."""
from __future__ import annotations

import warnings

from .data import role_swap_effects
from .figstyle import PALETTE, apply_style

ITO_ARM = "full_226_full_duration"
EXP_ARM = "frozen_exponential"
PAIRS = (("h1", r"$(1.5,\,11)$ s"), ("h2", r"$(3.5,\,19)$ s"))
DEVICE = PALETTE["device"]
CONTROL = PALETTE["exponential"]
INK = PALETTE["ink"]
LABEL, TICK, NOTE = 7.6, 7.4, 7.4


def box(ax, data, position, colour, *, vertical=True, width=0.46):
    result = ax.boxplot(
        [data], positions=[position], widths=width,
        orientation="vertical" if vertical else "horizontal", whis=(0, 100),
        showfliers=False, patch_artist=True, zorder=3)
    for patch in result["boxes"]:
        patch.set(facecolor=colour, alpha=0.30, edgecolor=colour, linewidth=1.3)
    for key in ("whiskers", "caps"):
        for artist in result[key]:
            artist.set(color=colour, linewidth=1.2)
    for artist in result["medians"]:
        artist.set(color=colour, linewidth=1.8)
    return result


def figure():
    import matplotlib.pyplot as plt

    apply_style()
    effects = role_swap_effects()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.0, 2.85),
        gridspec_kw={"width_ratios": (1.0, 1.05), "wspace": 0.28})

    ax = axes[0]
    positions = {
        ("h1", ITO_ARM): 1.0,
        ("h1", EXP_ARM): 1.85,
        ("h2", ITO_ARM): 3.15,
        ("h2", EXP_ARM): 4.0,
    }
    handles = []
    for pair, _ in PAIRS:
        runs = sorted(set(effects[(ITO_ARM, pair)]) & set(effects[(EXP_ARM, pair)]))
        for arm, colour in ((ITO_ARM, DEVICE), (EXP_ARM, CONTROL)):
            result = box(ax, [effects[(arm, pair)][run] for run in runs],
                         positions[(pair, arm)], colour)
            if pair == "h1":
                handles.append(result["boxes"][0])
    ax.set_xticks([1.425, 3.575])
    ax.set_xticklabels([label for _, label in PAIRS], fontsize=TICK)
    ax.set_xlim(0.5, 4.5)
    ax.set_ylabel("role-swap effect, $g$\n" r"(newer $-$ older predictor)",
                  fontsize=LABEL - 0.6)
    ax.set_xlabel("evaluation timing, newer/older", fontsize=LABEL - 0.4)
    ax.legend(handles, [r"measured SiO$_x$ kernel", "exponential control"],
              frameon=False, fontsize=NOTE - 1.4, loc="upper left",
              handlelength=1.2, labelspacing=0.2, borderaxespad=0.12)
    ax.text(0.0, 1.03, "a", transform=ax.transAxes, fontsize=8.2,
            fontweight="bold", va="bottom", color=INK)

    ax = axes[1]
    for index, (pair, _) in enumerate(PAIRS):
        runs = sorted(set(effects[(ITO_ARM, pair)]) & set(effects[(EXP_ARM, pair)]))
        differences = [
            effects[(ITO_ARM, pair)][run] - effects[(EXP_ARM, pair)][run]
            for run in runs
        ]
        mean = sum(differences) / len(differences)
        box(ax, differences, len(PAIRS) - 1 - index,
            DEVICE if mean > 0 else CONTROL, vertical=False, width=0.40)
    ax.axvline(0.0, color=INK, lw=1.0, ls="--", zorder=4)
    ax.set_yticks(range(len(PAIRS)))
    ax.set_yticklabels([label for _, label in PAIRS][::-1], fontsize=TICK)
    ax.set_ylim(-0.55, len(PAIRS) - 0.45)
    ax.set_xlabel(
        r"paired difference, $\Delta g=g(q_{\mathrm{SiO}_x})-g(q_{\mathrm{exp}})$",
        fontsize=LABEL - 0.4)
    ax.set_xticks([-0.10, -0.05, 0.0, 0.05])
    ax.tick_params(axis="x", labelsize=TICK)
    ax.text(0.0, 1.03, "b", transform=ax.transAxes, fontsize=8.2,
            fontweight="bold", va="bottom", color=INK)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="This figure includes Axes that are not compatible with tight_layout")
        fig.tight_layout()
    return fig
