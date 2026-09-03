from __future__ import annotations
import numpy as np
__all__ = ['TAU_M', 'V_TH', 'W_INIT', 'W_MAX', 'LTD_BIAS', 'lif_step_batched', 'relax_gate', 'relax_gate_ticks']
TAU_M = 0.02
V_TH = 1.0
W_INIT, W_MAX = (0.5, 1.5)
LTD_BIAS = 0.6

def lif_step_batched(v, charge, dt, rng, *, tau_m=TAU_M, v_th=V_TH, noise=0.15, v_reset=0.0, return_pre=False):
    v_pre = v + charge - dt * v / tau_m + noise * rng.standard_normal(v.shape)
    spike = v_pre >= v_th
    v = np.where(spike, v_reset, v_pre)
    if return_pre:
        return (v, spike, v_pre)
    return (v, spike)

def relax_gate(bank, n_steps, dt, stride=10):
    if n_steps <= 0:
        shape = bank.e.shape if hasattr(bank, 'e') else bank.vn.shape[:-1]
        return bank.step(np.zeros(shape))
    base = bank.dt
    coarse = max(1, n_steps // stride)
    bank.dt = base * (n_steps / coarse)
    shape = bank.e.shape if hasattr(bank, 'e') else bank.vn.shape[:-1]
    zero = np.zeros(shape)
    out = None
    try:
        for _ in range(coarse):
            out = bank.step(zero)
    finally:
        bank.dt = base
    return out

def relax_gate_ticks(bank, n_coarse, stride, remainder):
    shape = bank.e.shape if hasattr(bank, 'e') else bank.vn.shape[:-1]
    zero = np.zeros(shape)
    if n_coarse > 0:
        base = bank.dt
        bank.dt = base * stride
        try:
            for _ in range(n_coarse):
                bank.step(zero)
        finally:
            bank.dt = base
    for _ in range(remainder):
        bank.step(zero)
