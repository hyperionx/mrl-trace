from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mrl_trace.kernels import scalar_insufficiency_witness
from .data import role_swap_cells
from .figstyle import PALETTE, apply_style
DEVICE, SHORT, REF = (PALETTE['device'], PALETTE['linear'], PALETTE['reference'])
INK, GRID, GREY = (PALETTE['ink'], PALETTE['grid'], PALETTE['control'])
FIGSIZE = (7.0, 5.15)
TITLE, LABEL, TICK, NOTE = (8.2, 7.6, 7.4, 7.4)
DASH = (0, (2.6, 1.5))
TRIALS, BINS, CHANCE = (500, 10, 0.5)
SCHEMATIC_CELL = 'full_226_full_duration|h1'
FULL, WIN30 = ((16.01, 0.622), (9.54, 1.074))
ITO_TAU, ITO_BETA = (16.01085496325088, 0.6215469546368932)
TAU_E = 19.861465696861224
SIGN_CMAP = LinearSegmentedColormap.from_list('ito_vs_exp', [(0.0, PALETTE['exponential']), (0.5, '#ffffff'), (0.78, PALETTE['device']), (1.0, PALETTE['gold'])])
CALIB = ((1.0, 10.0), (3.0, 20.0))
EVAL = ((1.5, 11.0), (3.5, 19.0))
REC, OLD, DUR = (1.0, 10.0, 0.3)
kww = lambda t, p: np.exp(-(np.maximum(t, 0.0) / p[0]) ** p[1])

def resp(p, a):
    return float(kww(np.linspace(max(a - DUR, 0.0), a, 80), p).mean())

def stage(ax, letter, title, x0=0.0):
    ax.set_axis_off()
    ax.text(x0, 0.99, '%s.' % letter, transform=ax.transAxes, fontsize=TITLE, fontweight='bold', va='bottom', color=INK)

def frame(inner, *, ticks=False):
    for s in inner.spines.values():
        s.set_linewidth(0.7)
        s.set_color(GRID)
    if not ticks:
        inner.set_xticks([])
        inner.set_yticks([])

def panel_fit(ax):
    stage(ax, 'a', 'one record, two kernels', x0=0.15)
    pl = ax.inset_axes([0.135, 0.2, 0.855, 0.76])
    t = np.linspace(0.02, 30, 400)
    pl.plot(t, np.exp(-(t / ITO_TAU) ** ITO_BETA), '-', lw=2.0, color=DEVICE, zorder=4, label='measured SiO$_x$ kernel')
    pl.plot(t, np.exp(-t / TAU_E), '--', lw=2.0, color=PALETTE['exponential'], zorder=4, label='exponential control')
    q_ito = lambda d: float(np.exp(-(d / ITO_TAU) ** ITO_BETA))
    for d in sorted(CALIB[0] + CALIB[1]):
        pl.plot([d, d], [0.0, 1.0], lw=0.7, ls=':', color=GREY, zorder=1)
        pl.plot([d], [np.exp(-d / TAU_E)], 'o', ms=3.4, mfc='white', mec=PALETTE['exponential'], mew=1.1, zorder=6)
        pl.plot([d], [q_ito(d)], 'o', ms=3.4, mfc='white', mec=DEVICE, mew=1.1, zorder=6)
    a_, b_ = CALIB[0]
    q_exp = lambda d: float(np.exp(-d / TAU_E))
    for q_of, colour, x_arrow, value in ((q_exp, PALETTE['exponential'], 23.0, 1.573), (q_ito, DEVICE, 27.5, 1.765)):
        hi, lo = (q_of(a_), q_of(b_))
        for x_from, y in ((a_, hi), (b_, lo)):
            pl.plot([x_from, x_arrow], [y, y], lw=0.6, ls=(0, (2.0, 1.6)), color=colour, zorder=2)
        pl.annotate('', xy=(x_arrow, hi), xytext=(x_arrow, lo), arrowprops=dict(arrowstyle='<->', color=colour, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=5))
        pl.text(x_arrow - 0.7, 0.5 * (hi + lo), '%.3f' % value, ha='right', va='center', fontsize=NOTE - 1.8, color=colour)
    pl.set_xlim(0, 30)
    pl.set_ylim(0, 1.05)
    pl.set_xticks([0, 1, 3, 10, 20, 30])
    pl.set_xlabel('delay (s)', fontsize=LABEL - 0.6, labelpad=1)
    pl.set_ylabel('$q(\\ell)$', fontsize=LABEL, labelpad=2)
    pl.set_yticks([0, 0.5, 1.0])
    pl.set_yticklabels(['0', '0.5', '1.0'], fontsize=TICK - 1.0)
    frame(pl, ticks=True)
    pl.tick_params(length=2)
    cal = plt.Line2D([], [], ls='none', marker='o', ms=3.4, mfc='white', mec=PALETTE['exponential'], mew=1.1)
    h, l = pl.get_legend_handles_labels()
    pl.legend(h + [cal], l + ['calibration delays'], frameon=False, fontsize=NOTE - 1.4, loc='lower left', handlelength=1.1, labelspacing=0.16, borderaxespad=0.15)
WITNESS_RETENTION_S = 23.043258124936226
WORKED_RATIO = 1.6

def panel_witness(ax):
    stage(ax, 'c', '', x0=0.185)
    pl = ax.inset_axes([0.165, 0.2, 0.82, 0.76])
    witness = scalar_insufficiency_witness(WITNESS_RETENTION_S)
    rows = witness['kernels']
    betas = [r['beta'] for r in rows]
    thresholds = [r['credit_threshold'] for r in rows]
    low, high = witness['disagreement_interval']
    assert low < WORKED_RATIO < high, 'the worked ratio must lie inside the interval it illustrates'
    interval_colour = PALETTE['rose']
    pl.plot(betas, thresholds, marker='o', ms=3.4, lw=1.8, color=DEVICE, zorder=4)
    span = high - low
    x0, x1 = (min(betas), max(betas))
    pad = 0.06 * (x1 - x0)
    pl.set_xlim(x0 - pad, 1.6)
    for level in (low, high):
        pl.plot([x0 - pad, x1 + 3.4 * pad], [level, level], lw=0.7, ls=(0, (3, 2)), color=interval_colour, zorder=2)
    xa = x1 + 3.0 * pad
    pl.annotate('', xy=(xa, high), xytext=(xa, low), arrowprops=dict(arrowstyle='<|-|>', color=interval_colour, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=6.0), zorder=5)
    pl.annotate('%.3f' % span, (xa, 0.5 * (low + high)), textcoords='offset points', xytext=(3, 0), va='center', fontsize=NOTE - 1.8, color=interval_colour, zorder=6)
    pl.plot([x0 - pad, x1 + 1.25 * pad], [WORKED_RATIO, WORKED_RATIO], lw=0.9, ls=(0, (5, 2)), color=INK, zorder=3)
    for label, dy in (('newer', 3.5), ('older', -8.0)):
        pl.annotate(label, (x1 + 0.6 * pad, WORKED_RATIO), textcoords='offset points', xytext=(0, dy), ha='center', fontsize=NOTE - 1.6, color=INK)
    pl.set_xlabel('$\\beta$', fontsize=LABEL, labelpad=1)
    pl.set_ylabel('$r^{\\ast}$', fontsize=LABEL, labelpad=2)
    pl.tick_params(labelsize=TICK - 1.0, length=2.2, pad=1.5)
    frame(pl, ticks=True)
    pl.grid(True, lw=0.4, color=GRID, alpha=0.7)
    pl.set_axisbelow(True)

def panel_predict(ax):
    stage(ax, 'b', '', x0=0.18)
    pl = ax.inset_axes([0.155, 0.17, 0.66, 0.73])
    tn = np.linspace(1.0, 3.5, 220)
    to = np.linspace(10.0, 20.0, 220)
    TN, TO = np.meshgrid(tn, to)
    q_ito = lambda t: np.exp(-(t / ITO_TAU) ** ITO_BETA)
    q_exp = lambda t: np.exp(-t / TAU_E)
    z = np.log(q_ito(TN) / q_ito(TO) / (q_exp(TN) / q_exp(TO)))
    lim = float(np.abs(z).max())
    mesh = pl.pcolormesh(TN, TO, z, cmap=SIGN_CMAP, vmin=-lim, vmax=lim, shading='auto', zorder=1)
    pl.contour(TN, TO, z, levels=[0.0], colors=[INK], linewidths=1.3, zorder=3)
    marks = []
    for (a_, b_), mk, lab in ((CALIB, 'P', 'choose $\\tau_{r^{*}}$'), (EVAL, 'D', 'evaluate learning')):
        h, = pl.plot([a_[0], b_[0]], [a_[1], b_[1]], mk, ms=5.6, mfc=INK, mec='white', mew=1.0, zorder=4, ls='none')
        marks.append((h, lab))
    pl.legend([h for h, _ in marks], [l for _, l in marks], frameon=False, fontsize=NOTE - 1.6, loc='lower center', bbox_to_anchor=(0.5, 1.005), ncol=2, handlelength=1.0, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.0)
    pl.set_xlabel('newer-event delay (s)', fontsize=LABEL - 0.6, labelpad=1)
    pl.set_ylabel('older-event delay (s)', fontsize=LABEL - 0.6, labelpad=2)
    pl.set_xlim(0.88, 3.62)
    pl.set_ylim(9.5, 20.5)
    pl.tick_params(labelsize=TICK - 1.0, length=2)
    frame(pl, ticks=True)
    cax = ax.inset_axes([0.845, 0.17, 0.038, 0.73])
    cb = ax.get_figure().colorbar(mesh, cax=cax, ticks=[-lim, 0.0, lim])
    cb.ax.set_yticklabels(['control', 'equal', 'SiO$_x$'], fontsize=NOTE - 1.4)
    cb.ax.invert_yaxis()
    cb.ax.tick_params(length=2, pad=2)
    cb.outline.set(linewidth=0.7, edgecolor=GRID)

def panel_action(ax):
    stage(ax, 'b', '', x0=0.145)
    pl = ax.inset_axes([0.145, 0.1, 0.84, 0.82])
    Y_PI, Y_DI = (0.905, 0.78)
    Y, Y_TGT = ({1: 0.655, 0: 0.53}, 0.385)
    INFO, CONF = ((0.005, 0.215), (0.245, 0.375))
    X_GUIDE = 0.095
    X_END = 0.383
    X_FWD = 0.47
    X_A1, Y_A1 = (0.54, 0.5925)
    X_JOIN, X_APEX, Y_APEX = (0.735, 0.79, 0.489)
    pl.add_patch(plt.Rectangle((INFO[0], 0.492), INFO[1] - INFO[0], 0.478, facecolor=DEVICE, alpha=0.13, lw=0, zorder=1))
    pl.add_patch(plt.Rectangle((CONF[0], 0.492), CONF[1] - CONF[0], 0.478, facecolor=GREY, alpha=0.13, lw=0, zorder=1))
    pl.text(np.mean(INFO), 1.0, 'predictor', ha='center', va='top', fontsize=NOTE - 2.6, color=DEVICE)
    pl.text(np.mean(CONF), 1.0, 'competitor', ha='center', va='top', fontsize=NOTE - 2.6, color=GREY)
    IN_I = (0.027, 0.061, 0.095, 0.147, 0.179, 0.207)
    IN_C = (0.263, 0.295, 0.327, 0.357)
    OUT = {(1, 'i'): (0.03, 0.064, 0.098, 0.15, 0.182, 0.21), (0, 'i'): (0.03, 0.15, 0.21), (1, 'c'): (0.266, 0.298, 0.33, 0.358), (0, 'c'): (0.268, 0.33)}
    for row_y, xs, col in ((Y_PI, IN_I, DEVICE), (Y_DI, IN_C, GREY)):
        for x in xs:
            pl.plot([x, x], [row_y - 0.04, row_y + 0.04], lw=0.9, color=col, zorder=4)
    for (n, w), xs in OUT.items():
        col = DEVICE if w == 'i' else GREY
        for x in xs:
            pl.plot([x, x], [Y[n] - 0.034, Y[n] + 0.034], lw=0.9, color=col, alpha=1.0 if w == 'i' else 0.55, zorder=4)
    for row_y in (Y_PI, Y_DI):
        pl.plot([0.002, X_END], [row_y, row_y], lw=0.7, color=GRID, zorder=1)
    pl.plot([0.002, X_END], [Y[1], Y[1]], lw=2.4, color=GRID, zorder=1)
    pl.plot([0.002, X_END], [Y[0], Y[0]], lw=0.8, color=GRID, zorder=1)
    pl.plot([X_GUIDE, X_GUIDE], [Y[0] - 0.042, Y_PI + 0.046], lw=0.7, ls=(0, (2.2, 1.6)), color=INK, zorder=5)
    pl.text(X_GUIDE, Y[1] + 0.048, '$+1$', ha='center', va='center', fontsize=NOTE - 2.4, color=INK, zorder=7, bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
    pl.text(X_GUIDE, Y[0] + 0.048, '$-0.6$', ha='center', va='center', fontsize=NOTE - 2.4, color=INK, zorder=7, bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'))
    HALF, Y_DIM = (0.017, 0.462)
    pl.plot([X_GUIDE - HALF, X_GUIDE + HALF], [Y_DIM, Y_DIM], lw=0.8, color=INK, zorder=5)
    for xe in (X_GUIDE - HALF, X_GUIDE + HALF):
        pl.plot([xe, xe], [Y_DIM, Y_DIM + 0.016], lw=0.8, color=INK, zorder=5)
    pl.text(X_GUIDE, Y_DIM - 0.008, '5 ms', ha='center', va='top', fontsize=NOTE - 2.4, color=INK)
    for n in (1, 0):
        pl.plot([X_END, X_FWD], [Y[n], Y[n]], lw=0.8, color=INK, zorder=3)
        pl.plot([X_FWD, X_A1], [Y[n], Y_A1], lw=0.8, color=INK, zorder=3)
    pl.plot([X_A1, X_JOIN], [Y_A1, Y_A1], lw=0.8, color=INK, zorder=3)
    pl.text(0.5 * (X_A1 + X_JOIN), Y_A1 + 0.028, 'action = 1', ha='center', va='bottom', fontsize=NOTE - 1.8, color=INK)
    pl.plot([0.002, X_JOIN], [Y_TGT, Y_TGT], lw=0.8, color=INK, zorder=3)
    pl.plot([X_JOIN, X_APEX], [Y_TGT, Y_APEX], lw=0.8, color=INK, zorder=3)
    pl.plot([X_JOIN, X_APEX], [Y_A1, Y_APEX], lw=0.8, color=INK, zorder=3)
    pl.annotate('', xy=(0.831, Y_APEX), xytext=(X_APEX, Y_APEX), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=5))
    pl.text(0.841, Y_APEX, 'match', ha='left', va='center', fontsize=NOTE - 2.6, color=INK)
    pl.annotate('', xy=(0.96, Y_APEX), xytext=(0.93, Y_APEX), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=5))
    pl.text(0.97, Y_APEX, '$R_n\\!=\\!1$', ha='left', va='center', fontsize=NOTE - 2.6, color=REF)
    wk = [plt.Line2D([], [], color=GRID, lw=2.4), plt.Line2D([], [], color=GRID, lw=0.8)]
    leg = pl.legend(wk, ['higher weight, more spikes', 'lower weight, fewer spikes'], title='$w_{ij}$', frameon=False, fontsize=NOTE - 2.6, loc='upper left', bbox_to_anchor=(0.52, 1.01), bbox_transform=pl.transData, handlelength=1.6, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.0, alignment='left')
    leg.get_title().set_fontsize(NOTE - 2.6)
    pl.set_xlim(0, 1.0)
    pl.set_ylim(0.22, 1.02)
    pl.set_yticks([Y_TGT, Y[0], Y[1], Y_DI, Y_PI])
    pl.set_yticklabels(['trial target = 1', 'output 0', 'output 1', 'competitor\ninput', 'predictor\ninput'], fontsize=TICK - 1.8)
    pl.set_xticks([])
    frame(pl, ticks=True)
    pl.tick_params(length=2, pad=1.5)
    for side in ('top', 'right', 'bottom'):
        pl.spines[side].set_visible(False)
    pl.grid(False)

def panel_update(ax):
    stage(ax, 'c', '', x0=0.02)
    pl = ax.inset_axes([0.02, 0.06, 0.96, 0.9])
    pl.set_axis_off()
    Y = {'info': 0.545, 'conf': 0.265}
    Y_MID = 0.405
    X_MUL = 0.322
    NODE_H = 0.085
    ASPECT = 2.15

    def node(x0, x1, y, colour, *, h=NODE_H, lw=0.8, alpha=0.13):
        pl.add_patch(FancyBboxPatch((x0, y - h), x1 - x0, 2 * h, boxstyle='round,pad=0,rounding_size=0.030', mutation_aspect=ASPECT, facecolor=colour, alpha=alpha, edgecolor=colour, lw=lw, zorder=3))
    pl.text(0.076, 0.855, '$R_n\\in\\{0,1\\}$', ha='left', va='center', fontsize=NOTE - 2.2, color=REF)
    pl.annotate('', xy=(0.262, 0.855), xytext=(0.226, 0.855), arrowprops=dict(arrowstyle='-|>', color=REF, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=5))
    node(0.268, 0.503, 0.855, REF, h=0.085, lw=0.9, alpha=0.11)
    pl.text(0.385, 0.855, '$\\delta_n=R_n\\!-\\!b_n$', ha='center', va='center', fontsize=NOTE - 2.2, color=REF)
    for key, rad in (('info', -0.26), ('conf', -0.46)):
        pl.add_patch(FancyArrowPatch((0.345, 0.768), (X_MUL, Y[key]), arrowstyle='-', connectionstyle='arc3,rad=%.2f' % rad, color=REF, lw=1.0, zorder=2))
    pl.text(0.3, 0.66, 'shared', ha='right', va='center', fontsize=NOTE - 2.4, color=REF)
    lag = np.linspace(0.0, 1.0, 60)
    glyph = np.exp(-(lag * 2.3) ** 0.62)
    for key, col, role in (('info', DEVICE, 'predictor'), ('conf', GREY, 'competitor')):
        node(0.016, 0.286, Y[key], col)
        gx = 0.032 + 0.06 * lag
        gy = Y[key] - 0.048 + 0.096 * glyph
        pl.fill_between(gx, Y[key] - 0.048, gy, color=col, alpha=0.45, lw=0, zorder=4)
        pl.plot(gx, gy, color=col, lw=1.0, zorder=5)
        pl.plot([gx[-1]], [gy[-1]], marker='o', ms=2.4, mfc=col, mec='white', mew=0.6, zorder=6)
        pl.text(0.198, Y[key], '$e_{\\mathrm{%s}}(t_R)$' % role, ha='center', va='center', fontsize=NOTE - 2.0, color=INK, zorder=5)
        pl.annotate('', xy=(0.446, Y[key]), xytext=(0.294, Y[key]), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=5))
        pl.text(X_MUL + 0.04, Y[key], '$\\times\\,\\eta\\delta_n$', ha='center', va='center', fontsize=NOTE - 2.0, color=REF, zorder=6, bbox=dict(boxstyle='square,pad=0.10', fc='white', ec='none'))
        node(0.454, 0.646, Y[key], col)
        pl.text(0.55, Y[key], '$\\Delta w_{\\mathrm{%s}}$' % role, ha='center', va='center', fontsize=NOTE - 2.0, color=INK, zorder=5)
        pl.add_patch(FancyArrowPatch((0.654, Y[key]), (0.706, Y_MID), arrowstyle='-|>', connectionstyle='arc3,rad=%.2f' % (0.24 if key == 'conf' else -0.24), color=INK, lw=0.8, mutation_scale=5, zorder=3))
    node(0.712, 0.988, Y_MID, INK, alpha=0.07)
    pl.text(0.85, Y_MID, '$w_{ij}\\!\\leftarrow\\!w_{ij}\\!+\\!\\Delta w_{ij}$', ha='center', va='center', fontsize=NOTE - 2.0, color=INK, zorder=5)
    pl.annotate('', xy=(0.85, Y_MID - NODE_H - 0.105), xytext=(0.85, Y_MID - NODE_H - 0.012), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=5))
    pl.text(0.85, Y_MID - NODE_H - 0.13, 'next trial', ha='center', va='top', fontsize=NOTE - 2.0, color=INK)
    pl.set_xlim(0, 1.0)
    pl.set_ylim(0.0, 1.0)

def panel_test(ax):
    stage(ax, 'a', '', x0=0.1)
    pl = ax.inset_axes([0.1, 0.13, 0.885, 0.74])
    T_OLD, T_NEW, T_R, T_MAX = (0.35, 3.1, 4.4, 6.45)
    EV = 0.4
    DEPTH = 0.24
    OFF = (0.04, 0.14, 0.24, 0.35)
    INC, SCALE, BQ = (0.165, 1.9, 0.62)
    q = lambda age: np.exp(-(np.maximum(age, 0.0) / SCALE) ** BQ)
    for base, older_is_predictor in ((1.4, True), (0.42, False)):
        for t_e, is_older in ((T_OLD, True), (T_NEW, False)):
            col = DEVICE if is_older == older_is_predictor else GREY
            spikes = [t_e + d for d in OFF]
            for st in spikes:
                pl.plot([st, st], [base - DEPTH, base], lw=0.8, color=col, zorder=4)
            xs = np.linspace(t_e, T_R, 260)
            tot = np.zeros_like(xs)
            for st in spikes:
                tail = np.where(xs >= st, INC * q(xs - st), 0.0)
                tot = tot + tail
                pl.plot(xs, base + tail, lw=0.6, color=col, alpha=0.32, zorder=2)
            pl.plot(xs, base + tot, lw=1.5, color=col, zorder=5)
            pl.plot([T_R], [base + tot[-1]], marker='o', ms=3.4, mfc=col, mec='white', mew=0.8, zorder=6)
        pl.plot([0.0, T_R + 1.3], [base, base], color=GRID, lw=0.7, zorder=1)
    pl.axvline(T_R, color=REF, lw=1.1, ls='--', zorder=5)
    pl.text(T_R - 0.12, 2.17, 'reward', ha='right', va='center', fontsize=NOTE - 1.8, color=REF)
    pl.text(T_R + 0.12, 2.17, '$R_n\\in\\{0,1\\}$', ha='left', va='center', fontsize=NOTE - 2.0, color=REF)
    pl.set_xlim(0, T_MAX)
    pl.set_ylim(0.05, 2.3)
    pl.set_xticks([T_OLD + EV / 2, T_NEW + EV / 2])
    pl.set_xticklabels(['older', 'newer'], fontsize=TICK - 1.4)
    Y_TICKS = [0.42 - DEPTH / 2, 0.42 + 0.31, 1.4 - DEPTH / 2, 1.4 + 0.31]
    for yt in Y_TICKS:
        pl.plot([0.0, T_R + 1.3], [yt, yt], color=GRID, lw=0.7, zorder=1)
    pl.set_yticks(Y_TICKS)
    pl.set_yticklabels(['input\nspikes', 'sum', 'input\nspikes', 'sum'], fontsize=TICK - 1.8)
    frame(pl, ticks=True)
    pl.tick_params(length=2, pad=1.5)
    pl.grid(False)
    handles = [plt.Line2D([], [], color=DEVICE, lw=1.5), plt.Line2D([], [], color=GREY, lw=1.5)]
    pl.legend(handles, ['$e_{\\mathrm{predictor}}$', '$e_{\\mathrm{competitor}}$'], frameon=False, fontsize=NOTE - 2.0, loc='lower center', bbox_to_anchor=(0.5, 1.005), ncol=2, handlelength=1.2, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.0)

def learning_curves():
    cells = role_swap_cells('full_226_full_duration', 'h1')
    n = np.arange(1, TRIALS + 1)
    tail = n > TRIALS - TRIALS // BINS
    out = {}
    for role in ('recent_informative', 'old_informative'):
        cell = cells[role]
        aulc, final = (cell['aulc_mean'], cell['final_reward_mean'])

        def state(n_c):
            e = np.exp(-n / n_c)
            r_inf = (aulc - CHANCE * e.mean()) / (1.0 - e.mean())
            return (r_inf, r_inf + (CHANCE - r_inf) * e[tail].mean())
        lo, hi = (2.0, 2000.0)
        assert (state(lo)[1] - final) * (state(hi)[1] - final) < 0, role
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if (state(lo)[1] - final) * (state(mid)[1] - final) <= 0:
                hi = mid
            else:
                lo = mid
        n_c = 0.5 * (lo + hi)
        r_inf = state(n_c)[0]
        curve = r_inf - (r_inf - CHANCE) * np.exp(-n / n_c)
        assert abs(curve.mean() - aulc) < 1e-09, (role, curve.mean(), aulc)
        assert abs(curve[tail].mean() - final) < 1e-09, (role, curve[tail].mean(), final)
        out[role] = dict(n=n, curve=curve, aulc=aulc, final=final)
    assert out['recent_informative']['aulc'] > out['old_informative']['aulc']
    return out

def panel_learning(ax):
    stage(ax, 'd', '', x0=0.135)
    D = learning_curves()
    n = D['recent_informative']['n']
    hi, lo = (D['recent_informative']['curve'], D['old_informative']['curve'])
    assert (hi > lo).all(), 'the newer-predictor curve must lie above the older one everywhere'
    pl = ax.inset_axes([0.135, 0.19, 0.85, 0.68])
    pl.fill_between(n, lo, hi, color=DEVICE, alpha=0.32, lw=0, zorder=2)
    pl.plot(n, hi, lw=1.5, color=DEVICE, zorder=4)
    pl.plot(n, lo, lw=1.5, color=DEVICE, ls=DASH, zorder=4)
    pl.axhline(CHANCE, color=INK, lw=0.8, ls='--', zorder=3)
    handles = [plt.Line2D([], [], color=DEVICE, lw=1.5), plt.Line2D([], [], color=DEVICE, lw=1.5, ls=DASH), plt.Rectangle((0, 0), 1, 1, facecolor=DEVICE, alpha=0.32, lw=0)]
    labels = ['newer predictor', 'older predictor', '$g=\\overline{R}_{\\mathrm{newer}}-\\overline{R}_{\\mathrm{older}}$']
    pl.legend(handles, labels, frameon=False, fontsize=NOTE - 2.0, loc='upper left', handlelength=2.2, handletextpad=0.5, labelspacing=0.28, borderaxespad=0.12)
    pl.text(TRIALS * 0.99, CHANCE + 0.018, 'chance', ha='right', va='bottom', fontsize=NOTE - 2.2, color=INK)
    pl.set_xlim(1, TRIALS)
    pl.set_ylim(0.455, 1.1)
    pl.set_xticks([1, 250, TRIALS])
    pl.set_xticklabels(['1', '250', '500'], fontsize=TICK - 1.4)
    pl.set_yticks([CHANCE, 0.75, 1.0])
    pl.set_yticklabels(['0.5', '0.75', '1'], fontsize=TICK - 1.4)
    pl.set_xlabel('training trial', fontsize=LABEL - 1.2, labelpad=0)
    pl.set_ylabel('mean reward rate', fontsize=LABEL - 1.2, labelpad=2)
    pl.text(0.5, 1.035, 'both assignments, 500 trials', transform=pl.transAxes, ha='center', va='bottom', fontsize=NOTE - 2.0, color=INK)
    frame(pl, ticks=True)
    pl.tick_params(length=2, pad=1.5)

def protocol_figure():
    apply_style()
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.62), gridspec_kw={'wspace': 0.055})
    panel_fit(axes[0])
    panel_predict(axes[1])
    panel_witness(axes[2])
    figure.subplots_adjust(left=0.012, right=0.988, top=0.94, bottom=0.06)
    return figure

def task_figure():
    apply_style()
    figure = plt.figure(figsize=(7.0, 5.15))
    grid = figure.add_gridspec(2, 2, wspace=0.06, hspace=0.06)
    panel_test(figure.add_subplot(grid[0, 0]))
    panel_action(figure.add_subplot(grid[0, 1]))
    panel_update(figure.add_subplot(grid[1, 0]))
    panel_learning(figure.add_subplot(grid[1, 1]))
    figure.subplots_adjust(left=0.012, right=0.988, top=0.955, bottom=0.045)
    return figure
