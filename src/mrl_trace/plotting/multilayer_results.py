"""Multilayer learning outcomes."""
from __future__ import annotations

import numpy as np

from mrl_trace.archives import load
from . import figstyle as S

CONDITIONS = (
    ("dfa_dist", "per-neuron credit\nonly", S.COMPARATOR),
    ("dfa_homeo_dist", "with local\nhomeostasis", S.DEVICE),
    ("no_trace_homeo_dist", "zero eligibility\n(control)", S.CONTROL),
)


def _mean_sem(values):
    values = np.asarray(values, float)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))


def figure():
    import matplotlib.pyplot as plt

    S.apply_style()
    with load("multilayer") as bundle:
        condition = np.asarray(bundle["condition"], str)
        final = np.asarray(bundle["final_reward"], float)
        run = np.asarray(bundle["run"], int)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    ax = axes[0]
    for index, (key, label, colour) in enumerate(CONDITIONS):
        mean, standard_error = _mean_sem(final[condition == key])
        ax.bar(index, mean, width=0.5, yerr=standard_error, capsize=3.0, color=colour)
    ax.axhline(0.5, color=S.REFERENCE, lw=1.0, ls="--", zorder=1, label="chance")
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([entry[1] for entry in CONDITIONS])
    ax.set_ylabel("final reward rate")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", frameon=False)
    S.house_grid(ax)
    S.panel(ax, "a")

    by_condition = {
        key: {int(r): float(value) for r, value in zip(run[condition == key], final[condition == key])}
        for key, _, _ in CONDITIONS
    }
    common = sorted(set.intersection(*(set(values) for values in by_condition.values())))
    contrasts = (
        ("homeostasis\nhelps",
         [by_condition["dfa_homeo_dist"][r] - by_condition["dfa_dist"][r] for r in common],
         S.DEVICE),
        ("the trace is\nnecessary",
         [by_condition["dfa_homeo_dist"][r] - by_condition["no_trace_homeo_dist"][r]
          for r in common],
         S.LINEAR),
    )
    ax = axes[1]
    for index, (label, differences, colour) in enumerate(contrasts):
        mean, standard_error = _mean_sem(differences)
        ax.bar(index, mean, width=0.5, yerr=standard_error, capsize=3.0, color=colour)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([entry[0] for entry in contrasts])
    ax.set_ylabel("paired difference in final reward")
    ax.set_xlim(-0.6, 1.6)
    S.house_grid(ax)
    S.panel(ax, "b")
    fig.tight_layout()
    return fig
