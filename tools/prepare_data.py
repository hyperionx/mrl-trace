#!/usr/bin/env python3
"""Prepare separately downloaded external measurements."""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mrl_trace.archives import external_cache

PAIRS = (("A", "B", 7.1), ("D", "E", 27.1), ("H", "I", 34.5),
         ("K", "L", 41.8), ("N", "O", 45.3))
TRUNCATED_FRACTION = 30.0 / 226.0


def _sheet(path: Path, name: str) -> dict[int, dict[str, str]]:
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    office = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    package = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    with zipfile.ZipFile(path) as workbook:
        rels = {
            node.get("Id"): node.get("Target")
            for node in ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
            .iter(package + "Relationship")
        }
        target = None
        for node in ET.fromstring(workbook.read("xl/workbook.xml")).iter(main + "sheet"):
            if node.get("name") == name:
                target = "xl/" + rels[node.get(office + "id")].lstrip("/").replace("xl/", "")
                break
        if target is None:
            raise ValueError(f"worksheet {name!r} was not found")
        try:
            strings = [
                "".join(text.text or "" for text in item.iter(main + "t"))
                for item in ET.fromstring(workbook.read("xl/sharedStrings.xml")).iter(main + "si")
            ]
        except KeyError:
            strings = []
        rows: dict[int, dict[str, str]] = {}
        for cell in ET.fromstring(workbook.read(target)).iter(main + "c"):
            value = cell.find(main + "v")
            if value is None or value.text is None:
                continue
            parsed = strings[int(value.text)] if cell.get("t") == "s" and strings else value.text
            match = re.match(r"([A-Z]+)(\d+)", cell.get("r", ""))
            if match:
                rows.setdefault(int(match.group(2)), {})[match.group(1)] = parsed
    return rows


def _column(rows, letter: str) -> np.ndarray:
    values = []
    for row in sorted(rows):
        if row == 1 or letter not in rows[row]:
            continue
        try:
            values.append(float(rows[row][letter]))
        except ValueError:
            continue
    return np.asarray(values, dtype=float)


def _model(t, floor, amplitude, tau, beta):
    return floor + amplitude * np.exp(-np.power(np.maximum(t, 0.0) / tau, beta))


def _fit(t, current) -> tuple[float, float, float, float]:
    span = max(float(t[-1] - t[0]), 1e-6)
    start, end = float(current[0]), float(current[-1])
    params, _ = curve_fit(
        _model, t, current,
        p0=(end, start - end, span / 3.0, 0.6),
        bounds=((-np.inf, -np.inf, 1e-9, 0.05),
                (np.inf, np.inf, 1e6, 3.0)),
        maxfev=200_000,
    )
    return tuple(map(float, params))


def prepare_external(workbook: Path) -> Path:
    metadata = json.loads((ROOT / "data" / "external.json").read_text(encoding="utf-8"))
    rows = _sheet(workbook, metadata["worksheet"])
    flat_record, flat_time, flat_current, flat_porosity = [], [], [], []
    trace_record, trace_porosity, beta_complete, beta_truncated = [], [], [], []
    floor_complete, amp_complete, tau_complete = [], [], []
    floor_truncated, amp_truncated, tau_truncated = [], [], []

    for time_column, current_column, porosity in PAIRS:
        time = _column(rows, time_column)
        current = _column(rows, current_column)
        count = min(len(time), len(current))
        time, current = time[:count], current[:count]
        time = time - time[0]
        current = current / current[0]
        name = f"porosity_{porosity:.1f}"
        cut = TRUNCATED_FRACTION * time[-1]
        short = time <= cut
        complete = _fit(time, current)
        truncated = _fit(time[short], current[short])

        flat_record.extend([name] * count)
        flat_time.extend(time)
        flat_current.extend(current)
        flat_porosity.extend([porosity] * count)
        trace_record.append(name)
        trace_porosity.append(porosity)
        floor_complete.append(complete[0])
        amp_complete.append(complete[1])
        tau_complete.append(complete[2])
        beta_complete.append(complete[3])
        floor_truncated.append(truncated[0])
        amp_truncated.append(truncated[1])
        tau_truncated.append(truncated[2])
        beta_truncated.append(truncated[3])

    target = external_cache()
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        record=np.asarray(flat_record),
        time_s=np.asarray(flat_time),
        current_normalised=np.asarray(flat_current),
        porosity_percent=np.asarray(flat_porosity),
        trace_record=np.asarray(trace_record),
        trace_porosity_percent=np.asarray(trace_porosity),
        floor_complete=np.asarray(floor_complete),
        amplitude_complete=np.asarray(amp_complete),
        tau_complete_s=np.asarray(tau_complete),
        beta_complete=np.asarray(beta_complete),
        floor_truncated=np.asarray(floor_truncated),
        amplitude_truncated=np.asarray(amp_truncated),
        tau_truncated_s=np.asarray(tau_truncated),
        beta_truncated=np.asarray(beta_truncated),
        truncated_fraction=np.asarray(TRUNCATED_FRACTION),
    )
    print(f"prepared five external decays: {target}")
    for porosity, complete, truncated in zip(
            trace_porosity, beta_complete, beta_truncated):
        print(f"  {porosity:4.1f}%: beta {complete:.4f} -> {truncated:.4f}")
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("external",))
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args(argv)
    if not args.workbook.is_file():
        raise SystemExit(f"workbook not found: {args.workbook}")
    prepare_external(args.workbook.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
