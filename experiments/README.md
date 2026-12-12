# Replication material for the cvxcla paper

`make_figures.py` reproduces every figure and every numerical check in the
paper. It reads the frozen S&P 500 snapshot in `data/sp500_pct_returns.parquet`,
so it runs offline and gives the same numbers on every run.

## Install

Python 3.11 or newer. Every dependency is pinned in `requirements.txt`. From the
directory that holds `make_figures.py` (pip reads the paths in the file relative
to where it runs):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`cvxcla` itself is not taken from a release: in the repository `requirements.txt`
installs the checked-out package (`-e ../`), and in the replication archive it
installs the wheel built from that same code, shipped beside the script.

In the repository, [uv](https://docs.astral.sh/uv/) needs no install step:
`uv run make_figures.py ...` reads the same pins, and the local `cvxcla`, from the
script itself.

## Run

From the directory that holds `make_figures.py`:

```bash
python make_figures.py --help          # list the steps
python make_figures.py all --quick     # every figure and check, without the slow scaling sweeps
python make_figures.py frontier        # one step, here Figure 1
```

Figures are written to `figures/` next to the script.

## Contents

| File | What it is |
| --- | --- |
| `make_figures.py` | The replication script. |
| `requirements.txt` | Every package the script needs, with its exact version. |
| `cvxcla-*.whl` | The `cvxcla` package the paper describes (archive only). |
| `data/sp500_pct_returns.parquet` | The S&P 500 returns the data-driven steps use. |
