from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from .figstyle import PALETTE
INK = PALETTE['ink']
CB = PALETTE['grid']
TRAP = PALETTE['device']
ELEC = PALETTE['device']
CAP = PALETTE['reference']
SPIKE = PALETTE['violet']
NOTATION = {
    'compact': {'tau': '\\tau', 'beta': '\\beta', 'lag': '\\ell'},
    'subscripted': {'tau': '\\tau_{leak}', 'beta': '\\beta_{leak}', 'lag': 'l'},
}
SYM = NOTATION['compact']
FIGSIZE = (7.3, 2.52)
WIDTH_RATIOS = (1.0, 1.0, 1.0)
HEIGHT_RATIOS = (1.0, 0.2)
LINE_SCALE = 0.62
LABEL_SIZE = 6.4
TICK_SIZE = 5.9
NOTE_SIZE = 6.1
LETTER_SIZE = 8.2

def thin(ax, factor: float=LINE_SCALE) -> None:
    for line in ax.lines:
        line.set_linewidth(line.get_linewidth() * factor)
        if line.get_markeredgewidth():
            line.set_markeredgewidth(line.get_markeredgewidth() * factor)
    for patch in ax.patches:
        if patch.get_linewidth():
            patch.set_linewidth(patch.get_linewidth() * factor)
    for artist in ax.texts:
        arrow = getattr(artist, 'arrow_patch', None)
        if arrow is not None:
            arrow.set_linewidth(arrow.get_linewidth() * factor)
            arrow.set_mutation_scale(arrow.get_mutation_scale() * 0.85)
    for spine in ax.spines.values():
        spine.set_linewidth(spine.get_linewidth() * factor)
    ax.tick_params(width=0.8 * factor)

def panel_a(ax):
    ax.set_xlim(0, 10)
    ax.axis('off')
    band_low, band_high = (8.4, 9.3)
    ax.fill_between([0.5, 9.5], band_low, band_high, color=CB, zorder=1)
    ax.plot([0.5, 9.5], [band_low, band_low], color=INK, lw=1.4, zorder=2)
    ax.text(0.7, (band_low + band_high) / 2, 'conduction band', ha='left', va='center', fontsize=NOTE_SIZE, color=INK)
    traps = [(2.0, 7.4), (4.3, 6.0), (6.6, 4.6)]
    for j, (x, y) in enumerate(traps):
        ax.plot([x - 0.55, x + 0.55], [y, y], color=TRAP, lw=2.4, zorder=3)
        ax.plot([x], [y + 0.2], marker='o', ms=5.0, mfc=ELEC, mec=INK, mew=0.8, zorder=5)
        ax.text(x, y - 0.58, f'$v_{{n{j + 1}}}$', ha='center', fontsize=NOTE_SIZE - 0.8, color=TRAP)
        if j < len(traps) - 1:
            xn, yn = traps[j + 1]
            ax.add_patch(FancyArrowPatch((x + 0.55, y), (xn - 0.55, yn), arrowstyle='-|>', mutation_scale=11, color=SPIKE, lw=1.5, connectionstyle='arc3,rad=-0.15', zorder=4))
    ax.add_patch(FancyArrowPatch((1.6, 8.3), (1.6, 7.42), arrowstyle='-|>', mutation_scale=11, color=SPIKE, lw=1.5, zorder=4))
    for x, y in traps:
        ax.add_patch(FancyArrowPatch((x + 0.45, y + 0.3), (x + 0.45, 8.3), arrowstyle='-|>', mutation_scale=9, color=CAP, lw=1.1, ls=(0, (2, 1.3)), zorder=4))
    ax.annotate('', xy=(8.5, 8.4), xytext=(8.5, 4.6), arrowprops=dict(arrowstyle='<->', color=INK, lw=1.0))
    ax.text(8.85, 6.4, '$E_T$ spread', fontsize=NOTE_SIZE - 0.8, color=INK, rotation=90, va='center')
    legend_y = band_high + 0.62
    first = ax.text(0.5, legend_y, 'capture', color=SPIKE, fontsize=NOTE_SIZE, ha='left')
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    right = ax.transData.inverted().transform((first.get_window_extent(renderer=renderer).x1, 0.0))[0]
    ax.text(right + 0.7, legend_y, 'emission', color=CAP, fontsize=NOTE_SIZE, ha='left')
    tops = [t.get_position()[1] for t in ax.texts]
    for line in ax.lines:
        tops.extend(line.get_ydata())
    ax.set_ylim(min(tops) - 2.0, max(tops) + 0.5)

def panel_b(ax):
    lag = np.linspace(0.0, 30.0, 600)
    TAU_FULL = 16.01
    for beta, colour, label in ((0.62, PALETTE['device'], f"${SYM['beta']}=0.62$"), (1.0, PALETTE['exponential'], f"${SYM['beta']}=1$"), (1.27, PALETTE['gold'], f"${SYM['beta']}=1.27$")):
        ax.plot(lag, np.exp(-(lag / TAU_FULL) ** beta), lw=2.4, color=colour, label=label)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"delay ${SYM['lag']}$ (s)", fontsize=LABEL_SIZE)
    ax.set_ylabel(f"surviving fraction $q({SYM['lag']})$", fontsize=LABEL_SIZE)
    leg = ax.legend(frameon=False, fontsize=NOTE_SIZE, loc='upper right', handlelength=1.2, labelspacing=0.28, borderaxespad=0.2, title=f"${SYM['tau']}=16$ s")
    leg.get_title().set_fontsize(NOTE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)

def panel_c(ax):
    lag = np.linspace(0.0, 30.0, 600)
    BETA_FULL = 0.6215
    TAUS = (7.0, 12.0, 18.0)

    def shade(hex_colour, toward_white):
        r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
        mix = lambda c: int(round(c + (255 - c) * toward_white))
        return '#%02x%02x%02x' % (mix(r), mix(g), mix(b))
    base = PALETTE['device']
    curves = list(zip(TAUS, (shade(base, 0.55), shade(base, 0.28), base)))
    for tau, colour in curves:
        ax.plot(lag, np.exp(-(lag / tau) ** BETA_FULL), lw=2.4, color=colour, label=f"${SYM['tau']}={tau:g}$ s")
    for delay in (3.0, 20.0):
        ax.axvline(delay, color=CAP, lw=1.0, ls='--', zorder=1)
        for tau, colour in curves:
            ax.plot([delay], [np.exp(-(delay / tau) ** BETA_FULL)], 'o', ms=3.6, color=colour, zorder=5, clip_on=False)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"action-to-reward delay ${SYM['lag']}$ (s)", fontsize=LABEL_SIZE)
    ax.set_ylabel(f"eligibility $q({SYM['lag']})$", fontsize=LABEL_SIZE)
    leg = ax.legend(frameon=False, fontsize=NOTE_SIZE, loc='upper right', handlelength=1.2, labelspacing=0.28, borderaxespad=0.2, title=f"${SYM['beta']}=0.62$")
    leg.get_title().set_fontsize(NOTE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)

def figure_compact():
    import matplotlib as mpl
    global SYM
    SYM = NOTATION['compact']
    with mpl.rc_context():
        mpl.rcdefaults()
        fig = plt.figure(figsize=(FIGSIZE[0] * 0.79, FIGSIZE[1]))
        grid = fig.add_gridspec(1, 2, wspace=0.34)
        axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
        panel_b(axes[0])
        panel_c(axes[1])
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, color=PALETTE['grid'], linewidth=0.5, alpha=1.0, linestyle='-')
    for ax in axes:
        thin(ax)
    for ax, letter in zip(axes, 'ab'):
        for artist in list(ax.texts):
            if artist.get_text() in ('a', 'b', 'c'):
                artist.remove()
        ax.text(-0.08, 1.04, letter, transform=ax.transAxes, fontsize=LETTER_SIZE, fontweight='bold', va='bottom')
    fig._release_pad_inches = 0.1
    return fig

def figure_subscripted():
    import matplotlib as mpl
    global SYM
    SYM = NOTATION['subscripted']
    with mpl.rc_context():
        mpl.rcdefaults()
        fig = plt.figure(figsize=FIGSIZE)
        grid = fig.add_gridspec(2, 3, width_ratios=WIDTH_RATIOS, height_ratios=HEIGHT_RATIOS, wspace=0.34, hspace=0.0)
        axes = [fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2])]
        panel_a(axes[0])
        panel_b(axes[1])
        panel_c(axes[2])
        axes[1].set_ylabel(f"trapped population $q({SYM['lag']})$", fontsize=LABEL_SIZE)
        for ax in axes[1:]:
            ax.set_xticks([0, 10, 20, 30])
    for ax in axes[1:]:
        ax.set_axisbelow(True)
        ax.grid(True, color=PALETTE['grid'], linewidth=0.5)
    for ax in axes:
        thin(ax)
    for ax, letter in zip(axes, 'abc'):
        ax.text(-0.08, 1.04, letter, transform=ax.transAxes, fontsize=LETTER_SIZE, fontweight='bold', va='bottom')
    fig._release_pad_inches = 0.1
    return fig
