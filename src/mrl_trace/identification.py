from __future__ import annotations
import math
import numpy as np
from scipy.optimize import least_squares
from .archives import load
WINDOWS_S = (20.0, 30.0, 60.0, 120.0, 160.0, 226.0)
CONVENTIONS = ('full_duration_floor', 'free_floor', 'window_tail_floor')

def mean_retention(tau_s: float, beta: float) -> float:
    return tau_s / beta * math.gamma(1.0 / beta)

def _fixed_floor_fit(time, current, floor_current, *, robust=False):
    scale = float(np.max(current))
    y = current / scale
    floor = float(floor_current) / scale

    def model(parameters):
        amplitude, tau, beta = np.exp(parameters)
        return amplitude * np.exp(-np.power(time / tau, beta)) + floor
    initial = np.log([max(float(y[0] - floor), 0.05), max(float(np.median(time[time > 0])), 0.1), 0.6])
    result = least_squares(lambda parameters: model(parameters) - y, initial, bounds=(np.log([1e-05, 0.01, 0.1]), np.log([2.0, 10000.0, 2.0])), loss='soft_l1' if robust else 'linear', f_scale=0.03, max_nfev=5000)
    amplitude, tau, beta = np.exp(result.x)
    fitted = model(result.x)
    spread = float(np.sum(np.square(y - y.mean())))
    r_squared = 1.0 - float(np.sum(np.square(y - fitted))) / spread
    return (amplitude * scale, tau, beta, floor * scale, r_squared)

def _free_floor_fit(time, current, *, robust=False):
    scale = float(np.max(current))
    y = current / scale
    tail = float(np.median(y[-max(5, y.size // 10):]))

    def model(parameters):
        amplitude, tau, beta, floor = np.exp(parameters)
        return amplitude * np.exp(-np.power(time / tau, beta)) + floor
    initial = np.log([max(float(y[0] - tail), 0.05), max(float(np.median(time[time > 0])), 0.1), 0.6, max(tail, 1e-08)])
    result = least_squares(lambda parameters: model(parameters) - y, initial, bounds=(np.log([1e-05, 0.01, 0.1, 1e-08]), np.log([2.0, 10000.0, 2.0, 2.0])), loss='soft_l1' if robust else 'linear', f_scale=0.03, max_nfev=5000)
    amplitude, tau, beta, floor = np.exp(result.x)
    fitted = model(result.x)
    spread = float(np.sum(np.square(y - y.mean())))
    r_squared = 1.0 - float(np.sum(np.square(y - fitted))) / spread
    return (amplitude * scale, tau, beta, floor * scale, r_squared)

def fit_relaxations(*, runs=None, windows=WINDOWS_S, robust=False, progress=None) -> dict:
    with load('device') as archive:
        accepted = [str(run) for run, keep in zip(archive['run'], archive['accepted']) if keep]
        selected = accepted if runs is None else [str(run) for run in runs]
        missing = sorted(set(selected) - set(accepted))
        if missing:
            raise ValueError(f'runs are not accepted measurements: {missing}')
        trace_run = np.asarray(archive['trace_run'], dtype=str)
        trace_time = np.asarray(archive['trace_time_s'], dtype=float)
        trace_current = np.asarray(archive['trace_current_a'], dtype=float)
    rows = []
    for run in selected:
        mask = trace_run == run
        time, current = (trace_time[mask], trace_current[mask])
        order = np.argsort(time)
        time, current = (time[order], current[order])
        full_floor = float(np.median(current[-max(5, current.size // 10):]))
        if progress is not None:
            progress(run)
        for window in windows:
            keep = time <= float(window) + 1e-09
            sample_time, sample_current = (time[keep], current[keep])
            if robust and sample_time.size > 300:
                index = np.linspace(0, sample_time.size - 1, 300).round().astype(int)
                sample_time, sample_current = (sample_time[index], sample_current[index])
            window_floor = float(np.median(sample_current[-max(5, sample_current.size // 10):]))
            for convention in CONVENTIONS:
                if convention == 'free_floor':
                    fitted = _free_floor_fit(sample_time, sample_current, robust=robust)
                else:
                    floor = full_floor if convention == 'full_duration_floor' else window_floor
                    fitted = _fixed_floor_fit(sample_time, sample_current, floor, robust=robust)
                amplitude, tau, beta, floor, r_squared = fitted
                rows.append({'run': run, 'window_s': float(window), 'convention': convention, 'tau_s': tau, 'beta': beta, 'mean_retention_s': mean_retention(tau, beta), 'amplitude_a': amplitude, 'floor_a': floor, 'r_squared': r_squared, 'n_samples': len(sample_time), 'robust': robust})
    return {'rows': rows, 'protocol': {'runs': selected, 'windows_s': list(map(float, windows)), 'conventions': list(CONVENTIONS), 'robust': robust}}
