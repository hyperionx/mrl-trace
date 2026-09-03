from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
from matplotlib.patches import FancyArrowPatch, Rectangle
from . import figstyle as S
LABEL, NOTE = (7.2, 7.2)
ARRAY_FILL = '#f2f4f6'
ROWS = (0.5, 0.61, 0.72)
ARRAY_TOP, ARRAY_BOTTOM = (0.8, 0.42)
RETURN_Y = 0.22

def _arrow(ax, a, b, colour, *, lw=0.9, ls='-', scale=6.0, style='-|>', rad=0.0, z=5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=scale, lw=lw, color=colour, linestyle=ls, shrinkA=1.0, shrinkB=1.0, connectionstyle=f'arc3,rad={rad}', zorder=z))

def _units(ax, x, *, colour, size=7.0):
    ax.plot([x] * len(ROWS), list(ROWS), 'o', ms=size, markerfacecolor='white', markeredgecolor=colour, markeredgewidth=0.9, zorder=6)

def _array(ax, x0, w, label):
    h = ARRAY_TOP - ARRAY_BOTTOM
    ax.add_patch(Rectangle((x0, ARRAY_BOTTOM), w, h, facecolor=ARRAY_FILL, edgecolor=S.INK, lw=1.0, zorder=3))
    for k in (1, 2):
        ax.plot([x0 + k * w / 3] * 2, [ARRAY_BOTTOM, ARRAY_TOP], '-', lw=0.5, color=S.CONTROL, zorder=4)
        ax.plot([x0, x0 + w], [ARRAY_BOTTOM + k * h / 3] * 2, '-', lw=0.5, color=S.CONTROL, zorder=4)
    for i in range(3):
        for j in range(3):
            ax.plot([x0 + (i + 0.5) * w / 3], [ARRAY_BOTTOM + (j + 0.5) * h / 3], 'o', ms=2.6, color=S.DEVICE, zorder=6)
    ax.text(x0 + w / 2, 0.37, label, ha='center', va='top', fontsize=LABEL, color=S.INK)

def figure():
    import matplotlib.pyplot as plt
    S.apply_style()
    fig = plt.figure(figsize=(6.05, 2.1))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0, 0.875)
    ax.set_ylim(0.1, 1.0)
    ax.set_axis_off()
    _units(ax, 0.035, colour=S.CONTROL, size=6.0)
    ax.text(0.035, 0.37, 'state', ha='center', va='top', fontsize=LABEL, color=S.INK)
    _array(ax, 0.1, 0.18, '$W_1$')
    _units(ax, 0.375, colour=S.INK)
    ax.text(0.352, 0.37, 'hidden', ha='right', va='top', fontsize=LABEL, color=S.INK)
    _array(ax, 0.47, 0.18, '$W_2$')
    _units(ax, 0.745, colour=S.INK)
    ax.text(0.79, 0.61, 'action', ha='left', va='center', fontsize=LABEL, color=S.INK)
    for y in ROWS:
        _arrow(ax, (0.055, y), (0.095, y), S.CONTROL, lw=0.7, scale=4.5)
        _arrow(ax, (0.285, y), (0.357, y), S.INK, lw=0.7, scale=4.5)
        _arrow(ax, (0.395, y), (0.465, y), S.INK, lw=0.7, scale=4.5)
        _arrow(ax, (0.655, y), (0.727, y), S.INK, lw=0.7, scale=4.5)
    ax.plot([0.1, 0.65], [0.93, 0.93], '-', lw=1.2, color=S.REFERENCE, zorder=2)
    for x in (0.19, 0.56):
        _arrow(ax, (x, 0.93), (x, ARRAY_TOP + 0.015), S.REFERENCE, lw=0.8, ls=(0, (2.0, 1.4)), scale=5.5)
    ax.text(0.665, 0.93, 'reward $(R-b)$, one wire', ha='left', va='center', fontsize=LABEL, color=S.REFERENCE)
    for y in ROWS:
        _arrow(ax, (0.362, y + 0.022), (0.392, y + 0.022), S.REFERENCE, lw=0.8, rad=-0.9, scale=5.0, z=7)
    ax.text(0.375, 0.862, 'own rate target', ha='center', va='center', fontsize=LABEL, color=S.REFERENCE)
    ax.plot([0.79, 0.79], [0.5, RETURN_Y], '-', lw=1.0, color=S.VIOLET, zorder=2)
    ax.plot([0.79, 0.375], [RETURN_Y, RETURN_Y], '-', lw=1.0, color=S.VIOLET, zorder=2)
    _arrow(ax, (0.375, RETURN_Y), (0.375, 0.472), S.VIOLET, lw=1.0, scale=6.0)
    ax.plot([0.762, 0.79], [0.5, 0.5], '-', lw=1.0, color=S.VIOLET, zorder=2)
    ax.text(0.582, RETURN_Y + 0.028, 'fixed random return, never the forward weights', ha='center', va='bottom', fontsize=LABEL, color=S.VIOLET)
    ax.text(0.437, 0.165, 'the device supplies the fading trace at every crosspoint; the rest is wiring', ha='center', va='top', fontsize=NOTE, color=S.DEVICE)
    return fig
