# Experiments

One folder per paper. Each script declares its dependencies in its header and
runs with `uv run`.

| Folder | Paper | Scripts |
| --- | --- | --- |
| [`cla/`](cla/) | The cvxcla paper | `make_figures.py` reproduces every figure and numerical check; `build_replication.py` packs the replication archive; `fetch_sp500.py` documents where the frozen S&P 500 snapshot in `cla/data/` came from. See [`cla/README.md`](cla/README.md). |
| [`bldp/`](bldp/) | [`docs/paper/comparison.tex`](../docs/paper/comparison.tex): cvxcla against the open-source CLA of Bailey and López de Prado | `bldp_gap.py` (runtime decomposition), `bldp_agree.py` (correctness), `bldp_fair.py` (runtime on BLdP's own problem), `markowitz_todd.py` (BLdP's own example), `inverse_cla.py` (a minimal vectorised CLA they share). |
