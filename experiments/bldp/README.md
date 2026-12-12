# cvxcla and the CLA of Bailey and López de Prado

The experiments behind [`docs/paper/comparison.tex`](../../docs/paper/comparison.tex)
(and its Markdown counterpart [`comparison.md`](../../comparison.md)). They compare
cvxcla with the open-source Critical Line Algorithm of Bailey and López de Prado
(BLdP, 2013), in the form PyPortfolioOpt 1.6.0 ships it, on three questions:
where the runtime gap comes from, whether both compute the same frontier, and how
much of the gap survives a fair comparison.

## Scripts

| Script | Question | Paper |
| --- | --- | --- |
| `bldp_gap.py` | Where does the runtime gap come from? Reads BLdP's source for the per-candidate `np.linalg.inv` calls, then times each part. | Runtime decomposition |
| `bldp_agree.py` | Do both compute the same frontier? A differential test of turning points, weights and lambdas, each segment checked against CVXPY/Clarabel. | Correctness |
| `bldp_fair.py` | How much of the gap may a fair comparison credit to cvxcla, on BLdP's own problem class and with BLdP's bugs fixed? | Runtime on BLdP's problem class |
| `markowitz_todd.py` | BLdP's own validation example: the 10-asset problem of Markowitz and Todd, against their printed tables. | BLdP's own example |
| `inverse_cla.py` | A minimal vectorised CLA that updates an explicit inverse, to separate the algorithm's formulation from cvxcla's design. | Formulation vs design |

The scripts import each other, so keep them in one folder: `bldp_gap.py` uses
`inverse_cla.py`; `bldp_agree.py` uses `bldp_gap.py`; `markowitz_todd.py` uses
`bldp_agree.py`; and `bldp_fair.py` uses `bldp_agree.py`, `bldp_gap.py` and
`inverse_cla.py`.

## Run

From the repository root, with [uv](https://docs.astral.sh/uv/). Each script pins
its dependencies, cvxcla and PyPortfolioOpt among them, in a PEP 723 header, and
`uv run` installs them on first use:

```bash
uv run experiments/bldp/bldp_gap.py            # n = 20..320, 3 seeds
uv run experiments/bldp/bldp_agree.py
uv run experiments/bldp/bldp_fair.py
uv run experiments/bldp/markowitz_todd.py
uv run experiments/bldp/inverse_cla.py         # verify both modes against cvxcla
```

Each script's docstring lists its options (`--help`), for instance more sizes or
seeds, single-threaded BLAS, or JSON output. The paper's timings were taken on an
Apple M4 Pro with Python 3.12 and NumPy 2.4.6 (Accelerate); expect other numbers
on other machines, and the same conclusions.
