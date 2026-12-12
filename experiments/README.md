# Experiments

One folder per paper. Each script declares its dependencies in its header and
runs with `uv run`.

| Folder | Paper | Scripts |
| --- | --- | --- |
| [`cla/`](cla/) | The cvxcla paper | `make_figures.py` reproduces every figure and numerical check; `build_replication.py` packs the replication archive; `fetch_sp500.py` documents where the frozen S&P 500 snapshot in `cla/data/` came from. See [`cla/README.md`](cla/README.md). |
| [`bldp/`](bldp/) | [`docs/paper/comparison.tex`](../docs/paper/comparison.tex): cvxcla against the open-source CLA of Bailey and López de Prado | `bldp_gap.py`, `bldp_agree.py`, `bldp_fair.py`, `markowitz_todd.py`, `inverse_cla.py`. See [`bldp/README.md`](bldp/README.md). |
