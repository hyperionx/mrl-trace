from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from . import figstyle as S
TITLE, LABEL, NOTE = (7.4, 6.9, 6.9)
OXIDE, METAL = ('#f2f4f6', '#d9dee3')

def _blank(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    ax.text(0.0, 1.06, title, ha='left', va='bottom', fontsize=TITLE, color=S.INK)
    return ax

def _arrow(ax, a, b, colour, *, lw=0.9, style='-|>', ls='-', rad=0.0, scale=6.5, z=5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=scale, lw=lw, color=colour, linestyle=ls, shrinkA=0.5, shrinkB=0.5, connectionstyle=f'arc3,rad={rad}', zorder=z))

def _cell(ax, x0, y0, w, h, *, held, total=4, escaping=0, seed=0):
    bar = 0.16 * h
    ax.add_patch(Rectangle((x0, y0 + h - bar), w, bar, facecolor=METAL, edgecolor=S.INK, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x0, y0), w, bar, facecolor=METAL, edgecolor=S.INK, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x0, y0 + bar), w, h - 2 * bar, facecolor=OXIDE, edgecolor=S.INK, lw=0.8, zorder=2))
    rng = np.random.default_rng(seed)
    xs = x0 + w * np.linspace(0.16, 0.84, total)
    ys = y0 + bar + (h - 2 * bar) * (0.3 + 0.4 * rng.random(total))
    for index, (x, y) in enumerate(zip(xs, ys)):
        ax.add_patch(Circle((x, y), 0.014 * w / 0.3, facecolor='white', edgecolor=S.CONTROL, lw=0.7, zorder=4))
        if index < held:
            ax.add_patch(Circle((x, y), 0.008 * w / 0.3, facecolor=S.DEVICE, edgecolor='none', zorder=6))
        if held <= index < held + escaping:
            _arrow(ax, (x, y + 0.02), (x, y0 + h + 0.03), S.DEVICE, lw=0.8, scale=5.5)
    return (xs, ys)

def _spikes(ax, x, y, colour, n=2, dx=0.022, height=0.05):
    for k in range(n):
        ax.vlines(x + k * dx, y - height / 2, y + height / 2, color=colour, lw=1.1, zorder=6)

def figure():
    import matplotlib.pyplot as plt
    S.apply_style()
    fig = plt.figure(figsize=(6.05, 2.05))
    axa = _blank(fig.add_axes([0.015, 0.06, 0.285, 0.74]), '(a)  a coincidence traps charge')
    axb = _blank(fig.add_axes([0.36, 0.06, 0.285, 0.74]), '(b)  the charge leaks out alone')
    axc = _blank(fig.add_axes([0.705, 0.06, 0.285, 0.74]), '(c)  reward commits what is left')
    _cell(axa, 0.32, 0.46, 0.34, 0.38, held=4, seed=1)
    axa.add_patch(Circle((0.07, 0.65), 0.045, facecolor='white', edgecolor=S.INK, lw=1.0, zorder=4))
    axa.plot([0.115, 0.32], [0.65, 0.65], '-', lw=1.0, color=S.INK, zorder=2)
    _spikes(axa, 0.17, 0.65, S.DEVICE)
    axa.text(0.07, 0.56, 'pre', ha='center', va='top', fontsize=LABEL, color=S.INK)
    axa.plot([0.66, 0.85], [0.65, 0.65], '-', lw=1.0, color=S.INK, zorder=2)
    axa.add_patch(Circle((0.9, 0.65), 0.045, facecolor='white', edgecolor=S.INK, lw=1.0, zorder=4))
    _spikes(axa, 0.7, 0.65, S.DEVICE)
    axa.text(0.9, 0.56, 'post', ha='center', va='top', fontsize=LABEL, color=S.INK)
    for x in (0.4, 0.5, 0.6):
        _arrow(axa, (x, 0.815), (x, 0.735), S.DEVICE, lw=0.8, scale=5.5)
    axa.text(0.49, 0.34, 'pre and post fire together,\nso charge is captured', ha='center', va='top', fontsize=NOTE, color=S.DEVICE)
    _cell(axb, 0.02, 0.5, 0.32, 0.3, held=2, escaping=2, seed=1)
    t = np.linspace(0.0, 1.0, 200)
    q = np.exp(-np.power(np.maximum(t, 1e-09) * 2.4, 0.62))
    bx, by, bw, bh = (0.6, 0.5, 0.3, 0.3)
    _arrow(axb, (bx, by), (bx + bw + 0.04, by), S.INK, lw=0.8, style='-|>', scale=6)
    _arrow(axb, (bx, by), (bx, by + bh + 0.05), S.INK, lw=0.8, style='-|>', scale=6)
    axb.plot(bx + t * bw, by + q * bh * 0.92, '-', lw=1.5, color=S.DEVICE, zorder=4)
    for frac in (0.16, 0.7):
        height = float(np.exp(-np.power(frac * 2.4, 0.62))) * bh * 0.92
        _arrow(axb, (bx + frac * bw, by + height), (bx + frac * bw, by + 0.012), S.REFERENCE, lw=0.9, scale=6)
    axb.text(bx - 0.075, by + bh * 0.55, 'charge held', ha='center', va='center', fontsize=LABEL, color=S.INK, rotation=90)
    axb.text(bx + bw + 0.05, by - 0.03, 'time', ha='right', va='top', fontsize=LABEL, color=S.INK)
    axb.text(bx, by - 0.03, 'coincidence', ha='center', va='top', fontsize=LABEL, color=S.INK)
    axb.text(0.46, 0.32, 'no input arrives, yet\nthe charge keeps leaving', ha='center', va='top', fontsize=NOTE, color=S.DEVICE)
    for x0, held, when in ((0.05, 3, 'soon after'), (0.55, 1, 'much later')):
        _cell(axc, x0, 0.5, 0.3, 0.3, held=held, seed=1)
        axc.plot([x0 - 0.02, x0 + 0.32], [0.92, 0.92], '-', lw=1.0, color=S.REFERENCE, zorder=2)
        _arrow(axc, (x0 + 0.15, 0.92), (x0 + 0.15, 0.815), S.REFERENCE, lw=0.8, ls=(0, (2.0, 1.4)), scale=5.5)
        axc.text(x0 + 0.15, 0.44, when, ha='center', va='top', fontsize=LABEL, color=S.INK)
    axc.text(0.45, 0.925, 'reward', ha='center', va='bottom', fontsize=LABEL, color=S.REFERENCE)
    axc.text(0.47, 0.32, 'how far the weight moves follows\nwhat the traps still hold', ha='center', va='top', fontsize=NOTE, color=S.DEVICE)
    return fig
