"""Measured relaxation and aggregate kernel."""
from __future__ import annotations

import math

import numpy as np

from .data import fit_rows, reference_traces
from .figstyle import PALETTE, apply_style, house_grid, panel

CANVAS = (7.05, 2.75)
LEGEND_PT = 7.4


def _kww(t, tau, beta):
    return np.exp(-np.power(np.maximum(t, 1e-12) / tau, beta))


def primary_identification():
    rows = [row for row in fit_rows()
            if row["window_s"] == 226.0
            and row["convention"] == "full_duration_floor"]
    return (
        float(np.mean([row["tau_s"] for row in rows])),
        float(np.mean([row["beta"] for row in rows])),
    )


def figure():
    import matplotlib.pyplot as plt

    apply_style()
    traces, fits = reference_traces()
    tau_full, beta_full = primary_identification()
    fig, axes = plt.subplots(1, 2, figsize=CANVAS)

    ax = axes[0]
    for index, (t, current, keep) in enumerate(traces):
        tau, beta = fits["tau"][index], fits["beta"][index]
        amplitude, floor = fits["A"][index], fits["floor"][index]
        ax.plot(t[keep], current[keep] * 1e12, lw=0.7,
                color=PALETTE["control"], alpha=0.85, zorder=2,
                label="measured" if index == 0 else None)
        ax.plot(t[keep], (floor + amplitude * _kww(t[keep], tau, beta)) * 1e12,
                lw=1.1, color=PALETTE["device"], zorder=3,
                label="fitted" if index == 0 else None)
    ax.set_xlabel("time after bias removal, $t$ (s)")
    ax.set_ylabel(r"current, $|I|$ (pA)")
    ax.legend(frameon=False, fontsize=LEGEND_PT, loc="upper right", handlelength=1.2)
    house_grid(ax)
    panel(ax, "a")

    ax = axes[1]
    grid = np.logspace(math.log10(0.3), math.log10(240.0), 400)
    for index, (t, current, keep) in enumerate(traces):
        q = (current[keep] - fits["floor"][index]) / fits["A"][index]
        ax.plot(t[keep], q, lw=0.7, color=PALETTE["control"], alpha=0.85,
                zorder=2, label="normalised repeats" if index == 0 else None)
    ax.plot(grid, _kww(grid, tau_full, beta_full), lw=2.0,
            color=PALETTE["device"], zorder=4, label="KWW fit")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 240.0)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel("time after bias removal, $t$ (s)")
    ax.set_ylabel(r"normalised decay, $q$")
    ax.legend(frameon=False, fontsize=LEGEND_PT, loc="lower left", handlelength=1.2)
    house_grid(ax)
    panel(ax, "b")

    fig.tight_layout()
    return fig
