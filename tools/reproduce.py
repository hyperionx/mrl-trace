#!/usr/bin/env python3
"""Reproduce figures or rerun the learning pipelines."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tools")]

from mrl_trace import identification, multilayer, role_swap
from mrl_trace.figures import FIGURES, save
import quantities

PROFILES = ("archived", "reduced", "published")
BUDGETS = {
    "reduced": {
        "identification": {"runs": ("545", "546", "547"), "windows": (30.0, 226.0)},
        "role_swap": {"lanes": 4, "trials": 100, "stream": "reduced"},
        "multilayer": {"lanes": 4, "trials": 200},
    },
    "published": {
        "identification": {"runs": None, "windows": identification.WINDOWS_S},
        "role_swap": {"lanes": 16, "trials": 500, "stream": "published"},
        "multilayer": {"lanes": 20, "trials": 2000},
    },
}


def render_figures() -> tuple[int, int]:
    import matplotlib.pyplot as plt
    from mrl_trace.plotting import figures as producers

    rendered = skipped = 0
    for stem, function_name in FIGURES.items():
        try:
            figure = getattr(producers, function_name)()
        except FileNotFoundError as exc:
            print(f"  skip {stem}: {exc}")
            skipped += 1
            continue
        save(figure, stem)
        plt.close(figure)
        print(f"  figure: {stem}")
        rendered += 1
    return rendered, skipped


def _rows_to_arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    if not rows:
        return {}
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def _write_result(profile: str, stage: str, result: dict, elapsed: float) -> None:
    target = ROOT / "outputs" / profile
    target.mkdir(parents=True, exist_ok=True)
    arrays = _rows_to_arrays(result["rows"])
    if stage == "multilayer":
        for name, curve in result["curves"].items():
            arrays[f"curve_{name}"] = np.asarray(curve)
    np.savez_compressed(target / f"{stage}.npz", **arrays)
    summary = {
        "profile": profile,
        "stage": stage,
        "seconds": elapsed,
        "rows": len(result["rows"]),
        "protocol": result["protocol"],
    }
    if "endpoints" in result:
        summary["endpoints"] = result["endpoints"]
    (target / f"{stage}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _print_role_swap(result: dict) -> None:
    for family, block in result["endpoints"].items():
        for timing, cell in block["per_geometry"].items():
            print(f"    {family:9s} {timing}: {cell['mean']:+.4f}, "
                  f"p={cell['sign_flip_p_two_sided']:.5g}")


def _print_multilayer(result: dict) -> None:
    finals = result["finals"]
    homeostasis = np.mean(finals["dfa_homeo_dist"] - finals["dfa_dist"])
    eligibility = np.mean(finals["dfa_homeo_dist"] - finals["no_trace_homeo_dist"])
    print(f"    homeostasis: {homeostasis:+.4f}")
    print(f"    eligibility required: {eligibility:+.4f}")


def _run_identification(profile: str) -> None:
    budget = BUDGETS[profile]["identification"]
    print(f"\nidentification: {len(budget['runs']) if budget['runs'] else 9} measurements")
    started = time.perf_counter()
    ordinary = identification.fit_relaxations(
        progress=lambda label: print(f"  run {label}"),
        robust=False,
        **budget,
    )
    robust = identification.fit_relaxations(robust=True, **budget)
    ordinary["rows"].extend(robust["rows"])
    elapsed = time.perf_counter() - started
    _write_result(profile, "identification", ordinary, elapsed)
    full = [row for row in ordinary["rows"]
            if not row["robust"] and row["window_s"] == 226.0
            and row["convention"] == "full_duration_floor"]
    if full:
        print(f"    tau={np.mean([row['tau_s'] for row in full]):.4f} s, "
              f"beta={np.mean([row['beta'] for row in full]):.4f}")
    print(f"  completed in {elapsed:.1f} s")


def run_training(profile: str) -> int:
    _run_identification(profile)
    jobs = (
        ("role_swap", role_swap.run_role_swap, BUDGETS[profile]["role_swap"],
         _print_role_swap),
        ("multilayer", multilayer.run_multilayer, BUDGETS[profile]["multilayer"],
         _print_multilayer),
    )
    for name, function, budget, report in jobs:
        print(f"\n{name}: {budget['lanes']} runs x {budget['trials']} trials")
        started = time.perf_counter()
        result = function(progress=lambda label: print(f"  {label}"), **budget)
        elapsed = time.perf_counter() - started
        report(result)
        _write_result(profile, name, result, elapsed)
        print(f"  completed in {elapsed:.1f} s")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", default="archived", choices=PROFILES)
    args = parser.parse_args(argv)
    print(f"profile: {args.profile}")
    if args.profile == "archived":
        quantities.print_summary()
        rendered, skipped = render_figures()
        print(f"\n{rendered} figures regenerated; {skipped} external figure names skipped.")
        return 0
    return run_training(args.profile)


if __name__ == "__main__":
    raise SystemExit(main())
