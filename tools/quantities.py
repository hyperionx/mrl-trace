"""Calculate the principal reported quantities from the deposited rows."""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mrl_trace.archives import load
from mrl_trace.kernels import scalar_insufficiency_witness
from mrl_trace.statistics import exact_sign_flip_p, holm, mean_and_standard_error


def _role_effects():
    with load("credit") as z:
        cells = defaultdict(dict)
        for run, arm, timing, role, value in zip(
                z["run"], z["description"], z["geometry"], z["role"], z["aulc"]):
            cells[(str(arm), str(timing), int(run))][str(role)] = float(value)
    effects = {}
    for (arm, timing, run), roles in cells.items():
        if len(roles) == 2:
            effects[(arm, timing, run)] = (
                roles["recent_informative"] - roles["old_informative"])
    return effects


def _contrast(effects, upper, lower, timing):
    runs = sorted({r for arm, t, r in effects if t == timing and arm in (upper, lower)})
    return [effects[(upper, timing, r)] - effects[(lower, timing, r)] for r in runs]


def values() -> dict:
    with load("device") as z:
        accepted_measurements = int(np.count_nonzero(z["accepted"]))
        screened_measurements = int(z["accepted"].size - accepted_measurements)
        fit_cells = int(z["fit_beta"].size)
        mask = (z["fit_window_s"] == 226.0) & (z["fit_convention"] == "full_duration_floor")
        tau = float(z["fit_tau_s"][mask].mean())
        beta = float(z["fit_beta"][mask].mean())
        retention = (tau / beta) * math.gamma(1.0 / beta)
        beta_span = (float(z["fit_beta"].min()), float(z["fit_beta"].max()))
        means = []
        for convention in sorted(set(map(str, z["fit_convention"]))):
            for window in sorted(set(z["fit_window_s"].tolist())):
                cell = (z["fit_convention"] == convention) & (z["fit_window_s"] == window)
                means.append(float(z["fit_beta"][cell].mean()))
        condition_span = (min(means), max(means))

    witness = scalar_insufficiency_witness(retention)
    effects = _role_effects()
    kernel = {t: _contrast(effects, "full_226_full_duration", "frozen_exponential", t)
              for t in ("h1", "h2")}
    trunc = {t: _contrast(effects, "short_30_window_tail", "full_226_window_tail", t)
             for t in ("h1", "h2")}
    timing = [a - b for a, b in zip(kernel["h1"], kernel["h2"])]
    trunc_cross = [a - b for a, b in zip(trunc["h1"], trunc["h2"])]
    trunc_raw = [exact_sign_flip_p(trunc["h1"]), exact_sign_flip_p(trunc["h2"]),
                 exact_sign_flip_p(trunc_cross)]
    trunc_holm = holm(trunc_raw)

    with load("multilayer") as z:
        per = defaultdict(dict)
        for run, condition, reward in zip(z["run"], z["condition"], z["final_reward"]):
            per[int(run)][str(condition)] = float(reward)
        runs = sorted(per)
        homeostasis = [per[r]["dfa_homeo_dist"] - per[r]["dfa_dist"] for r in runs]
        necessity = [per[r]["dfa_homeo_dist"] - per[r]["no_trace_homeo_dist"] for r in runs]

    out = {
        "accepted_measurements": accepted_measurements,
        "screened_measurements": screened_measurements,
        "fit_cells": fit_cells,
        "tau_s": tau,
        "beta": beta,
        "mean_retention_s": retention,
        "beta_span": beta_span,
        "condition_mean_span": condition_span,
        "equal_retention_threshold_interval": tuple(witness["disagreement_interval"]),
        "kernel_h1": (*mean_and_standard_error(kernel["h1"]),),
        "kernel_h2": (*mean_and_standard_error(kernel["h2"]),),
        "kernel_cross_timing": (*mean_and_standard_error(timing), exact_sign_flip_p(timing)),
        "trunc_h1": (*mean_and_standard_error(trunc["h1"]), trunc_holm[0]),
        "trunc_h2": (*mean_and_standard_error(trunc["h2"]), trunc_holm[1]),
        "trunc_cross_timing": (*mean_and_standard_error(trunc_cross), trunc_holm[2]),
        "homeostasis": (*mean_and_standard_error(homeostasis), exact_sign_flip_p(homeostasis)),
        "eligibility_required": (*mean_and_standard_error(necessity), exact_sign_flip_p(necessity)),
    }
    return out


def print_summary() -> None:
    q = values()
    print(f"  measurements: {q['accepted_measurements']} accepted, "
          f"{q['screened_measurements']} screened")
    print(f"  full-duration kernel: tau={q['tau_s']:.4f} s, beta={q['beta']:.4f}, "
          f"mean retention={q['mean_retention_s']:.4f} s")
    print(f"  beta over fits: {q['beta_span'][0]:.4f} to {q['beta_span'][1]:.4f}")
    print(f"  equal-retention thresholds: {q['equal_retention_threshold_interval'][0]:.4f} "
          f"to {q['equal_retention_threshold_interval'][1]:.4f}")
    for label in ("kernel_h1", "kernel_h2", "kernel_cross_timing",
                  "trunc_h1", "trunc_h2", "trunc_cross_timing",
                  "homeostasis", "eligibility_required"):
        value = q[label]
        suffix = f", p={value[2]:.5g}" if len(value) == 3 else ""
        print(f"  {label.replace('_', ' ')}: {value[0]:+.4f} +/- {value[1]:.4f}{suffix}")


if __name__ == "__main__":
    print_summary()
