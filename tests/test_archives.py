from pathlib import Path

import numpy as np

from mrl_trace.archives import load


def test_device_archive():
    with load("device") as data:
        assert data["run"].shape == (10,)
        assert data["accepted"].sum() == 9
        assert data["run"][~data["accepted"]].tolist() == ["554"]
        assert data["fit_beta"].shape == (162,)
        assert data["robust_beta"].shape == (162,)
        assert data["uncertainty_beta_low"].shape == (72,)


def test_learning_archives_use_run():
    for name, rows in (("credit", 320), ("multilayer", 60)):
        with load(name) as data:
            assert "run" in data.files
            assert "seed" not in data.files
            assert data["run"].shape == (rows,)


def test_archives_are_pickle_free():
    root = Path(__file__).resolve().parents[1] / "data"
    for path in root.glob("*.npz"):
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                assert data[key].dtype != object
