# External Mesoporous-Silica Measurements

The five external decay traces are available from the University of
Southampton repository under DOI `10.5258/SOTON/D2975`. This package does not
redistribute the workbook.

After downloading the workbook, prepare the local cache with:

```bash
uv run python tools/prepare_data.py external /path/to/workbook.xlsx
uv run python tools/reproduce.py
```

The preparation command reads worksheet `Figure8` and the column pairs listed
in `data/external.json`. It writes a fitted local cache to
`~/.cache/mrl-trace/external_mesoporous.npz`. The cache is outside this package
and is never included in the ZIP.
