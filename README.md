# Memristive Relaxation and Learning

This package contains measured silicon-oxide relaxations, fitted decay
parameters, temporal-credit simulations, multilayer learning results, and the
code used to analyse and plot them.

## Reproduce

Install the environment and regenerate the deposited results and figures:

```bash
uv sync
uv run python tools/reproduce.py
```

The default `archived` profile reads the deposited numerical evidence, prints
the principal quantities, and regenerates the figures. It performs no training.

Two training profiles use the same scientific drivers with different budgets:

```bash
uv run python tools/reproduce.py reduced
uv run python tools/reproduce.py published
```

`reduced` is a quick end-to-end smoke test. `published` runs the complete
current protocols. Fresh runs are written under `outputs/`, which is not part
of the release archive.

The `published` profile does not reconstruct an earlier production pipeline.
For the multilayer experiment, a fresh run may therefore differ in magnitude
from the deposited result while retaining its tested comparison. The
`archived` profile reproduces the deposited quantities exactly.

## Contents

- `data/`: first-party measurements, fits, uncertainty regions, and simulation
  results in pickle-free NumPy archives.
- `figures/`: rendered figures.
- `notebooks/`: three executed walkthroughs.
- `src/mrl_trace/`: fitting, kernel, statistics, and learning code.
- `src/mrl_trace/plotting/`: shared figure producers.
- `tools/`: the reproduction command, external-data preparation, and quantity
  calculations.
- `tests/`: package and numerical checks.

The independent mesoporous-silica measurements are not redistributed. See
`THIRD_PARTY_DATA.md`.
