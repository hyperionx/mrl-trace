"""Small, pickle-free readers for the deposited numerical evidence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
NAMES = ("device", "credit", "multilayer")


def load(name: str):
    if name not in NAMES:
        raise KeyError(f"unknown archive {name!r}; expected one of {NAMES}")
    return np.load(DATA / f"{name}.npz", allow_pickle=False)


def metadata(name: str) -> dict:
    path = DATA / f"{name}.json"
    if not path.is_file():
        raise KeyError(f"no metadata for {name!r}")
    return json.loads(path.read_text(encoding="utf-8"))


def external_cache() -> Path:
    return Path("~/.cache/mrl-trace/external_mesoporous.npz").expanduser()
