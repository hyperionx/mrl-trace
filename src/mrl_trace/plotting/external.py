"""Fit-window sensitivity in the optional external dataset."""
from __future__ import annotations

import numpy as np

from mrl_trace.archives import external_cache
from . import figstyle

COMPLETE_WINDOW = "1.0000xrecord"
TRUNCATED_WINDOW = "0.1327xrecord"
CONVENTION = "free_floor"


def _load():
    path = external_cache()
    if not path.is_file():
        raise FileNotFoundError(
            "prepare the external workbook with tools/prepare_data.py external WORKBOOK")
    with np.load(path, allow_pickle=False) as bundle:
        return {name: bundle[name].copy() for name in bundle.files}


def external_window_table() -> list[dict]:
    bundle = _load()
    return [
        {
            "record": str(record),
            "porosity_percent": float(porosity),
            "beta_complete": float(complete),
            "beta_truncated": float(truncated),
            "change": float(truncated - complete),
        }
        for record, porosity, complete, truncated in zip(
            bundle["trace_record"], bundle["trace_porosity_percent"],
            bundle["beta_complete"], bundle["beta_truncated"])
    ]


def _kww(t, floor, amplitude, tau, beta):
    return floor + amplitude * np.exp(-np.power(np.maximum(t, 0.0) / tau, beta))


def window_sensitivity_external():
    import matplotlib.pyplot as plt

    figstyle.apply_style()
    bundle = _load()
    names = list(map(str, bundle["trace_record"]))
    colours = figstyle.sequential(len(names))
    complete = float(np.max(bundle["time_s"]))
    cut = complete * float(bundle["truncated_fraction"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))

    ax = axes[0]
    ax.axvspan(0.0, cut, color=figstyle.PALETTE["pale"], alpha=0.40, lw=0, zorder=0)
    records = np.asarray(bundle["record"], str)
    for index, (name, colour) in enumerate(zip(names, colours)):
        mask = records == name
        order = np.argsort(bundle["time_s"][mask])
        time = bundle["time_s"][mask][order]
        current = bundle["current_normalised"][mask][order]
        ax.plot(time, current, ".", ms=1.6, alpha=0.55, color=colour, zorder=2)
        ax.plot(
            time,
            _kww(time, bundle["floor_complete"][index],
                 bundle["amplitude_complete"][index],
                 bundle["tau_complete_s"][index],
                 bundle["beta_complete"][index]),
            lw=1.0, color=colour, zorder=3,
            label=f"{bundle['trace_porosity_percent'][index]:.1f}%")
    ax.set_xlabel("time after the drive (s)")
    ax.set_ylabel("current, normalised")
    ax.set_yscale("log")
    ax.text(cut / 2, 3e-4, f"truncated fit: 0 to {cut:.2f} s",
            rotation=90, ha="center", va="bottom", fontsize=5.6,
            color=figstyle.PALETTE["ink"], zorder=4)
    ax.legend(frameon=False, fontsize=5.6, title="porosity", title_fontsize=5.6,
              loc="upper left", bbox_to_anchor=(1.01, 1.02), handlelength=1.1,
              borderaxespad=0.0, labelspacing=0.35)
    figstyle.house_grid(ax)
    figstyle.panel(ax, "a")

    ax = axes[1]
    rows = external_window_table()
    positions = np.arange(len(rows))
    colour = figstyle.PALETTE["device"]
    for x, row in zip(positions, rows):
        ax.plot([x, x], [row["beta_complete"], row["beta_truncated"]],
                "-", lw=1.4, color=colour, zorder=2)
    ax.plot(positions, [row["beta_complete"] for row in rows], "o",
            ms=5.0, color=colour, zorder=3, label=f"complete, {complete:.1f}\u2009s")
    ax.plot(positions, [row["beta_truncated"] for row in rows], "s",
            ms=5.0, color=colour, zorder=3, label=f"truncated, {cut:.2f}\u2009s")
    if not all(row["change"] > 0 for row in rows):
        raise AssertionError("the exponent no longer rises in every external trace")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{row['porosity_percent']:.1f}" for row in rows], fontsize=6.4)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_xlabel(r"mesoporous SiO$_2$: porosity (%)")
    ax.set_ylabel(r"fitted dispersion exponent $\beta$")
    ax.legend(frameon=False, fontsize=6.0, loc="upper left",
              handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
    figstyle.house_grid(ax)
    figstyle.panel(ax, "b")
    fig.tight_layout()
    return fig
