from __future__ import annotations
import math
from typing import Callable, Sequence
from scipy.integrate import quad
CALIBRATION_FRACTIONS = (0.1, 0.5)
EVALUATION_FRACTIONS = (0.25, 0.9)
EVENT_WIDTH_FRACTION = 0.02

def window_average(q: Callable[[float], float], t: float, duration: float) -> float:
    if duration <= 0:
        raise ValueError('event duration must be positive')
    value, _ = quad(q, t - duration, t, limit=200)
    return value / duration

def finite_event_response(q: Callable[[float], float], a: float, d: float) -> float:
    return window_average(q, a, d)

def geometry_for(interval: Sequence[float], fractions: Sequence[float]) -> tuple[float, float, float]:
    low, high = (float(interval[0]), float(interval[1]))
    span = high - low
    if span <= 0.0:
        raise ValueError(f'interval must have positive span, got {interval!r}')
    return (low + fractions[0] * span, low + fractions[1] * span, EVENT_WIDTH_FRACTION * span)

def credit_threshold(q: Callable[[float], float], a: float, b: float, d: float) -> float:
    return finite_event_response(q, a, d) / finite_event_response(q, b, d)

def task_equivalent_lifetime(q: Callable[[float], float], a: float, b: float, d: float) -> float:
    if not b > a:
        raise ValueError('require b > a')
    return (b - a) / math.log(credit_threshold(q, a, b, d))

def surrogate_gain(q: Callable[[float], float], a0: float, d: float, tau_0: float) -> float:
    return finite_event_response(q, a0, d) / finite_event_response(lambda t: math.exp(-float(t) / tau_0), a0, d)

def surrogate(tau_0: float, gain: float) -> Callable[[float], float]:
    if tau_0 <= 0.0:
        raise ValueError(f'tau_0 must be positive, got {tau_0}')
    return lambda t: gain * math.exp(-float(t) / tau_0)

def matched_surrogate(q: Callable[[float], float], interval: Sequence[float]) -> dict:
    a0, b0, d = geometry_for(interval, CALIBRATION_FRACTIONS)
    a1, b1, _ = geometry_for(interval, EVALUATION_FRACTIONS)
    tau_0 = task_equivalent_lifetime(q, a0, b0, d)
    gain = surrogate_gain(q, a0, d, tau_0)
    q_s = surrogate(tau_0, gain)
    physical = {'Q_a0': finite_event_response(q, a0, d), 'Q_b0': finite_event_response(q, b0, d), 'Q_a1': finite_event_response(q, a1, d), 'Q_b1': finite_event_response(q, b1, d)}
    matched = {'Q_a0': finite_event_response(q_s, a0, d), 'Q_b0': finite_event_response(q_s, b0, d), 'Q_a1': finite_event_response(q_s, a1, d), 'Q_b1': finite_event_response(q_s, b1, d)}
    residual_a0 = abs(physical['Q_a0'] - matched['Q_a0']) / physical['Q_a0']
    residual_b0 = abs(physical['Q_b0'] - matched['Q_b0']) / physical['Q_b0']
    r_physical = physical['Q_a1'] / physical['Q_b1']
    r_surrogate = matched['Q_a1'] / matched['Q_b1']
    return {'calibration_geometry': {'a': a0, 'b': b0, 'd': d, 'fractions': list(CALIBRATION_FRACTIONS)}, 'evaluation_geometry': {'a': a1, 'b': b1, 'd': d, 'fractions': list(EVALUATION_FRACTIONS)}, 'task_equivalent_lifetime_s': tau_0, 'gain': gain, 'has_offset_parameter': False, 'why_no_offset': '(A, t_min) is degenerate: t_min = a0-d and t_min = 0 give different gains that both match, so the gauge is fixed by dropping the offset', 'physical_responses': physical, 'surrogate_responses': matched, 'calibration_residual_relative': {'a0': residual_a0, 'b0': residual_b0}, 'matched_at_calibration': bool(max(residual_a0, residual_b0) < 1e-12), 'credit_threshold_at_evaluation': {'physical': r_physical, 'surrogate': r_surrogate, 'separation': r_physical / r_surrogate}, 'separated_at_evaluation': bool(abs(r_physical / r_surrogate - 1.0) > 1e-09), 'attribution': 'both responses agree at the calibration geometry, so any divergence at the evaluation geometry is attributable to kernel shape and not to update amplitude'}

def task_signature(q: Callable[[float], float], interval: Sequence[float], geometries: Sequence[Sequence[float]] | None=None) -> dict:
    pairs = list(geometries) if geometries is not None else [CALIBRATION_FRACTIONS, EVALUATION_FRACTIONS]
    out = {}
    for fractions in pairs:
        a, b, d = geometry_for(interval, fractions)
        out[f'{fractions[0]:.2f}-{fractions[1]:.2f}'] = {'ages': [a, b], 'event_width': d, 'Q_recent': finite_event_response(q, a, d), 'Q_older': finite_event_response(q, b, d), 'credit_threshold': credit_threshold(q, a, b, d)}
    return out

def kww_with_mean_retention(beta: float, mean_retention_s: float) -> tuple[float, Callable[[float], float]]:
    if beta <= 0.0:
        raise ValueError('beta must be positive')
    tau = mean_retention_s * beta / math.gamma(1.0 / beta)
    return (tau, lambda t, tau=tau, beta=beta: math.exp(-(max(float(t), 1e-12) / tau) ** beta))

def mean_retention(tau: float, beta: float) -> float:
    return tau / beta * math.gamma(1.0 / beta)

def scalar_insufficiency_witness(mean_retention_s: float, *, ages: tuple[float, float]=(1.0, 10.0), event_width_s: float=0.3, betas: Sequence[float]=(0.54, 0.621547, 0.85, 1.0, 1.3)) -> dict:
    a, b = ages
    rows = []
    for beta in betas:
        tau, q = kww_with_mean_retention(beta, mean_retention_s)
        rows.append({'beta': float(beta), 'tau_s': tau, 'mean_retention_s': mean_retention(tau, beta), 'credit_threshold': credit_threshold(q, a, b, event_width_s)})
    thresholds = [row['credit_threshold'] for row in rows]
    low, high = (min(thresholds), max(thresholds))
    scalars = [row['mean_retention_s'] for row in rows]
    return {'scalar': 'mean retention <t> = (tau/beta) Gamma(1/beta)', 'shared_scalar_s': mean_retention_s, 'scalar_identical_to': max((abs(s - mean_retention_s) for s in scalars)), 'ages_s': [a, b], 'event_width_s': event_width_s, 'kernels': rows, 'disagreement_interval': [low, high], 'interval_is_non_empty': bool(high > low), 'interval_width': high - low, 'spread': high / low, 'reading': 'for any event-strength ratio strictly inside the interval, these kernels credit opposite events while sharing one scalar exactly, so the scalar does not determine the temporal-credit operator', 'constructive': 'the kernels are constructed to share the scalar rather than found to share it, so this exhibits a counterexample and does not estimate a frequency'}
