"""Small data adapters shared by the plotting functions."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from mrl_trace.archives import load


def device_arrays() -> dict[str, np.ndarray]:
    with load("device") as bundle:
        return {name: bundle[name].copy() for name in bundle.files}


def fit_rows(*, robust: bool = False) -> list[dict]:
    data = device_arrays()
    prefix = "robust_" if robust else "fit_"
    fields = {
        "run": f"{prefix}run",
        "window_s": f"{prefix}window_s",
        "convention": f"{prefix}convention",
        "tau_s": f"{prefix}tau_s",
        "beta": f"{prefix}beta",
        "r2": f"{prefix}r_squared",
    }
    if not robust:
        fields.update({
            "amplitude_a": "fit_amplitude_a",
            "floor_a": "fit_floor_a",
            "n_samples": "fit_n_samples",
        })
    return [
        {name: data[source][index].item() for name, source in fields.items()}
        for index in range(data[fields["run"]].size)
    ]


def reference_traces():
    data = device_arrays()
    accepted = data["run"][data["accepted"]]
    traces = []
    fitted = defaultdict(list)
    for run in accepted:
        trace = data["trace_run"] == run
        t = data["trace_time_s"][trace]
        current = data["trace_current_a"][trace]
        keep = t <= 226.0
        traces.append((t, current, keep))

        row = ((data["fit_run"] == run)
               & (data["fit_window_s"] == 226.0)
               & (data["fit_convention"] == "full_duration_floor"))
        for key, source in (
            ("tau", "fit_tau_s"),
            ("beta", "fit_beta"),
            ("A", "fit_amplitude_a"),
            ("floor", "fit_floor_a"),
        ):
            fitted[key].append(float(data[source][row][0]))
    return traces, {key: np.asarray(value) for key, value in fitted.items()}


def role_swap_effects() -> dict[tuple[str, str], dict[int, float]]:
    with load("credit") as bundle:
        cells: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
        for run, description, geometry, role, value in zip(
                bundle["run"], bundle["description"], bundle["geometry"],
                bundle["role"], bundle["aulc"]):
            cells[(str(description), str(geometry), int(run))][str(role)] = float(value)
    effects: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for (description, geometry, run), roles in cells.items():
        if len(roles) == 2:
            effects[(description, geometry)][run] = (
                roles["recent_informative"] - roles["old_informative"])
    return effects


def role_swap_cells(description: str, geometry: str) -> dict[str, dict[str, float]]:
    with load("credit") as bundle:
        mask = ((bundle["description"] == description)
                & (bundle["geometry"] == geometry))
        roles = np.asarray(bundle["role"][mask], str)
        aulc = bundle["aulc"][mask]
        final = bundle["final_reward"][mask]
    return {
        role: {
            "aulc_mean": float(aulc[roles == role].mean()),
            "final_reward_mean": float(final[roles == role].mean()),
        }
        for role in sorted(set(roles))
    }
