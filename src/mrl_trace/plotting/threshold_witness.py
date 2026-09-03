from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
from mrl_trace.kernels import scalar_insufficiency_witness
from . import figstyle as S
ANCHOR_RETENTION_S = 23.043258124936226

def figure():
    import matplotlib.pyplot as plt
    witness = scalar_insufficiency_witness(ANCHOR_RETENTION_S)
    rows = witness['kernels']
    betas = [row['beta'] for row in rows]
    thresholds = [row['credit_threshold'] for row in rows]
    low, high = witness['disagreement_interval']
    INTERVAL = S.PALETTE['rose']
    S.apply_style()
    fig, ax = plt.subplots(figsize=(3.9, 2.9))
    example_r = 1.6
    ax.plot(betas, thresholds, marker='o', ms=4.0, color=S.DEVICE, zorder=3)
    for beta, threshold in zip(betas, thresholds):
        near_line = abs(threshold - example_r) < 0.05
        offset, align = ((10, -5), 'left') if near_line else ((5, 3), 'left')
        ax.annotate(f'{threshold:.3f}', (beta, threshold), textcoords='offset points', xytext=offset, ha=align, fontsize=5.8, color=S.PALETTE['ink'])
    span = high - low
    x0, x1 = (min(betas), max(betas))
    pad = 0.06 * (x1 - x0)
    ax.set_xlim(x0 - pad, x1 + 7.2 * pad)
    for level in (low, high):
        ax.plot([x0 - pad, x1 + 4.4 * pad], [level, level], lw=0.8, ls=(0, (3, 2)), color=INTERVAL, zorder=2)
    xa = x1 + 3.6 * pad
    ax.annotate('', xy=(xa, high), xytext=(xa, low), arrowprops=dict(arrowstyle='<|-|>', color=INTERVAL, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7.0), zorder=4)
    ax.annotate(f'{span:.3f}', (xa, 0.5 * (low + high)), textcoords='offset points', xytext=(4, 0), va='center', fontsize=6.0, color=INTERVAL)
    above = [b for b, t in zip(betas, thresholds) if t > example_r]
    below = [b for b, t in zip(betas, thresholds) if t < example_r]
    ax.plot([x0 - pad, x1 + 2.0 * pad], [example_r, example_r], lw=1.0, ls=(0, (5, 2)), color=S.PALETTE['ink'], zorder=2)
    ax.annotate(f'$r = {example_r:.2f}$', (x0 - 0.4 * pad, example_r), textcoords='offset points', xytext=(2, 3), fontsize=6.0, color=S.PALETTE['ink'])
    ax.annotate('newer', (x1 + 1.1 * pad, example_r), textcoords='offset points', xytext=(0, 5), ha='center', fontsize=5.8, color=S.PALETTE['ink'])
    ax.annotate('older', (x1 + 1.1 * pad, example_r), textcoords='offset points', xytext=(0, -10), ha='center', fontsize=5.8, color=S.PALETTE['ink'])
    ax.set_xlabel('dispersion exponent $\\beta_{leak}$')
    ax.set_ylabel('credit threshold $r^{\\ast}$')
    ax.set_title(f'all five share $\\langle t\\rangle$ = {ANCHOR_RETENTION_S:.2f} s', fontsize=7.0)
    S.house_grid(ax)
    fig.tight_layout()
    return fig
