# Replication material for the cvxcla paper

`make_figures.py` reproduces every figure and every numerical check in the
paper. It reads the frozen S&P 500 snapshot in `data/sp500_pct_returns.parquet`,
so it runs offline and gives the same numbers on every run.

## Install

Nothing to install but [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.
Each script declares its dependencies, with exact versions, in an inline
[PEP 723](https://peps.python.org/pep-0723/) header at its top, and `uv run`
installs them into a cached environment on first use. `cvxcla` is pinned to the
release the script was run with; each release moves the pin in every experiment.

## Run

From the directory that holds `make_figures.py`:

```bash
uv run make_figures.py --help          # list the steps
uv run make_figures.py all --quick     # every figure and check, without the slow scaling sweeps
uv run make_figures.py frontier        # one step, here Figure 1
```

Figures are written to `figures/` next to the script.

## Contents

| File | What it is |
| --- | --- |
| `make_figures.py` | The replication script, with its dependencies in its header. |
| `data/sp500_pct_returns.parquet` | The S&P 500 returns the data-driven steps use. |
