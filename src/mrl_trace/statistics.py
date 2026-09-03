from __future__ import annotations
import itertools
import math
import numpy as np
__all__ = ['mean_and_standard_error', 'exact_sign_flip_p', 'holm', 'bootstrap_ci', 'percentile_interval', 'interval_verdict']

def mean_and_standard_error(values):
    n = len(values)
    if n < 2:
        raise ValueError('a standard error needs at least two values')
    mean = math.fsum(values) / n
    variance = math.fsum(((value - mean) ** 2 for value in values)) / (n - 1)
    return (mean, math.sqrt(variance / n))

def exact_sign_flip_p(differences):
    n = len(differences)
    if n > 22:
        raise ValueError(f'enumeration over 2**{n} is not the right tool at this size')
    observed = abs(math.fsum(differences))
    hits = 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        total = math.fsum((sign * value for sign, value in zip(signs, differences)))
        if abs(total) >= observed - 1e-15:
            hits += 1
    return hits / 2 ** n

def holm(p_values):
    p_values = list(p_values)
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    n, adjusted, running = (len(p_values), [0.0] * len(p_values), 0.0)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted

def percentile_interval(values, *, n_boot=10000, seed=0, ci=95):
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0:
        return (float('nan'), (float('nan'), float('nan')))
    if v.size == 1:
        return (float(v[0]), (float(v[0]), float(v[0])))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    half = (100 - ci) / 2
    return (float(v.mean()), (float(np.percentile(means, half)), float(np.percentile(means, 100 - half))))

def bootstrap_ci(values, n_boot=10000, ci=95, seed=0):
    return percentile_interval(values, n_boot=n_boot, seed=seed, ci=ci)[1]

def interval_verdict(ci95, *, favourable='device_advantage', adverse='comparator_advantage', inconclusive='unresolved'):
    low, high = (float(ci95[0]), float(ci95[1]))
    if low > 0.0:
        return favourable
    if high < 0.0:
        return adverse
    return inconclusive
