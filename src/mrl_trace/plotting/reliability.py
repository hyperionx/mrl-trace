from __future__ import annotations
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .data import device_arrays, fit_rows as deposited_fit_rows
from .data import reference_traces, role_swap_effects
from .figstyle import PALETTE, apply_style
from .learned import box
CONV = (('full_duration_floor', 'full-duration final 10%', PALETTE['device']), ('free_floor', 'fitted over selected interval', PALETTE['exponential']), ('window_tail_floor', 'selected-interval final 10%', PALETTE['linear']))
GEO, ACCT = ('h2', 'autocorr_adjusted')
FIGSIZE = (7.0, 5.1)
LABEL, TICK, NOTE = (7.6, 7.4, 7.4)
INK, GRID, GREY, REFC = (PALETTE['ink'], PALETTE['grid'], PALETTE['control'], PALETTE['reference'])

def fit_rows():
    return deposited_fit_rows()

def _se(v):
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum(((x - m) ** 2 for x in v)) / (n - 1))
    return (m, sd / math.sqrt(n))

def kww(t, tau, beta):
    return np.exp(-np.power(np.maximum(np.asarray(t, float), 1e-12) / tau, beta))

def panel_a(ax, rows):
    for conv, lab, col in CONV:
        wins = sorted({float(r['window_s']) for r in rows})
        m = [np.mean([float(r['beta']) for r in rows if r['convention'] == conv and float(r['window_s']) == w]) for w in wins]
        sd = [np.std([float(r['beta']) for r in rows if r['convention'] == conv and float(r['window_s']) == w], ddof=1) for w in wins]
        ax.errorbar(wins, m, yerr=sd, fmt='o-', ms=3.6, lw=1.4, color=col, capsize=2.4, label=lab, zorder=3)
    ax.axhline(1.0, color=REFC, lw=1.0, ls='--', zorder=2)
    ax.text(20, 1.02, '$\\beta=1$', ha='left', va='bottom', fontsize=NOTE - 1.2, color=REFC)
    ax.set_xscale('log')
    ax.set_xticks([20, 30, 60, 120, 160, 226])
    ax.set_xticklabels(['20', '30', '60', '120', '160', '226'], fontsize=TICK - 0.6)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('observation window (s)', fontsize=LABEL - 0.4)
    ax.set_ylabel('fitted exponent, $\\beta$', fontsize=LABEL)
    keys = [plt.Line2D([], [], color=c, lw=1.6) for _, _, c in CONV]
    ax.legend(keys, [lab for _, lab, _ in CONV], frameon=False, fontsize=NOTE - 1.6, loc='upper right', handlelength=1.5, labelspacing=0.62, title='background current, $I_0$', title_fontsize=NOTE - 1.6, bbox_to_anchor=(1.0, 1.03))
    ax.tick_params(labelsize=TICK - 0.6)

def panel_b(ax, rows):
    traces, fits = reference_traces()
    floor = float(np.mean(fits['floor']))
    amp = float(np.mean(fits['A']))
    for k, (t, amps, keep) in enumerate(traces):
        ax.plot(t[keep], (amps[keep] - fits['floor'][k]) / fits['A'][k], lw=0.6, color=GREY, alpha=0.8, zorder=2, label='measured repeats' if k == 0 else None)
    sel = lambda w, c, key: float(np.mean([float(r[key]) for r in rows if float(r['window_s']) == float(w) and r['convention'] == c]))
    dense = np.linspace(0.0, 228.0, 700)
    ax.plot(dense, kww(dense, sel('226.0', 'full_duration_floor', 'tau_s'), sel('226.0', 'full_duration_floor', 'beta')), lw=1.9, color=PALETTE['device'], zorder=4, label='226 s fit')
    tau30, beta30 = (sel('30.0', 'window_tail_floor', 'tau_s'), sel('30.0', 'window_tail_floor', 'beta'))
    assert abs(beta30 - 1.0743) < 0.0005, beta30
    q30 = (sel('30.0', 'window_tail_floor', 'floor_a') + sel('30.0', 'window_tail_floor', 'amplitude_a') * kww(dense, tau30, beta30) - floor) / amp
    inside = dense <= 30.0
    ax.plot(dense[inside], q30[inside], lw=1.8, color=PALETTE['linear'], zorder=5, label='30 s fit')
    ax.plot(dense[~inside], q30[~inside], lw=1.6, ls='--', color=PALETTE['linear'], zorder=5, label='extrapolated')
    ax.axvspan(0, 30, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.set_xlim(0, 228)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel('time after bias removal (s)', fontsize=LABEL - 0.4)
    ax.set_ylabel('normalised decay, $q$', fontsize=LABEL)
    ax.legend(frameon=False, fontsize=NOTE - 1.6, loc='upper right', handlelength=1.6, labelspacing=0.18)
    ax.tick_params(labelsize=TICK - 0.6)

def panel_c(ax):
    data = device_arrays()
    rows = []
    for run in sorted(set(data['uncertainty_run'])):
        common = (data['uncertainty_run'] == run) & (data['uncertainty_accounting'] == ACCT) & (data['uncertainty_geometry'] == GEO)
        full = common & (data['uncertainty_window_s'] == 226.0)
        short = common & (data['uncertainty_window_s'] == 30.0)
        a = (float(data['uncertainty_threshold_low'][full][0]), float(data['uncertainty_threshold_high'][full][0]))
        b = (float(data['uncertainty_threshold_low'][short][0]), float(data['uncertainty_threshold_high'][short][0]))
        rows.append((a, b, a[1] < b[0] or b[1] < a[0]))
    rows.sort(key=lambda r: 0.5 * (r[0][0] + r[0][1]))
    disjoint = sum((1 for r in rows if r[2]))
    assert disjoint == 8 and len(rows) == 9, (disjoint, len(rows))
    for i, (a, b, dj) in enumerate(rows):
        if dj:
            lo, hi = (a[1], b[0]) if a[1] < b[0] else (b[1], a[0])
            ax.add_patch(plt.Rectangle((lo, i - 0.3), hi - lo, 0.6, facecolor=GREY, alpha=0.25, lw=0, zorder=1))
        for iv, col, lab in ((a, PALETTE['device'], '226 s'), (b, PALETTE['linear'], '30 s')):
            ax.plot(iv, [i, i], lw=2.4, color=col, solid_capstyle='butt', zorder=3, label=lab if i == 0 else None)
            for x in iv:
                ax.plot([x, x], [i - 0.17, i + 0.17], lw=1.0, color=col, zorder=4)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks([])
    ax.set_ylabel('measurements, ranked', fontsize=LABEL)
    ax.set_xlabel('credit threshold $r^{*}$ at $(3,20)$ s', fontsize=LABEL - 0.4)
    ax.legend(frameon=False, fontsize=NOTE - 1.6, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.3, columnspacing=1.4, borderaxespad=0.0)
    ax.tick_params(labelsize=TICK - 0.6)

def panel_d(ax):
    g = role_swap_effects()
    labs = (('h1', '$(1.5,\\,11)$ s'), ('h2', '$(3.5,\\,19)$ s'))
    for k, (pair, lab) in enumerate(labs):
        runs = sorted(set(g['short_30_window_tail', pair]) & set(g['full_226_window_tail', pair]))
        d = [g['short_30_window_tail', pair][run] - g['full_226_window_tail', pair][run] for run in runs]
        m, _ = _se(d)
        box(ax, d, len(labs) - 1 - k, PALETTE['linear'] if m > 0 else PALETTE['device'], vertical=False, width=0.4)
    ax.axvline(0.0, color=INK, lw=1.0, ls='--', zorder=4)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels([lab for _, lab in labs][::-1], fontsize=TICK)
    ax.set_ylim(-0.55, len(labs) - 0.45)
    ax.set_xlim(-0.012, 0.198)
    ax.set_xlabel('$\\Delta g_{\\mathrm{trunc}}=g(q_{30})-g(q_{226})$', fontsize=LABEL - 0.4)
    ax.tick_params(labelsize=TICK - 0.6)

def figure():
    apply_style()
    rows = fit_rows()
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    panel_b(axes[0, 0], rows)
    panel_a(axes[0, 1], rows)
    panel_c(axes[1, 0])
    panel_d(axes[1, 1])
    for ax, letter in zip(axes.ravel(), 'abcd'):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=8.2, fontweight='bold', va='bottom', color=INK)
    fig.tight_layout()
    return fig
