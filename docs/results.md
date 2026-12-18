# Reading the results

A solved `CLA` holds the whole efficient frontier, not a single portfolio. This
page shows how to explore it: what changes along the frontier, which portfolio
meets a target, and how to take the numbers elsewhere.

## A worked example

Five assets, long-only and fully invested, with a cap of 50% on the first two
(say, one sector):

```python
import numpy as np
from cvxcla import CLA

mean = np.array([0.08, 0.12, 0.10, 0.06, 0.14])
vol = np.array([0.15, 0.22, 0.18, 0.08, 0.30])
corr = np.full((5, 5), 0.3) + 0.7 * np.eye(5)
covariance = corr * np.outer(vol, vol)

cla = (
    CLA.problem(mean, covariance)
    .long_only()
    .budget()
    .inequality(np.array([[1.0, 1.0, 0.0, 0.0, 0.0]]), 0.5)
    .names(["Tech", "Pharma", "Energy", "Bonds", "Crypto"])
    .trace()
)
frontier = cla.frontier
print(cla)
print(frontier)
```

```text
CLA(assets=5, equalities=1, inequalities=1, turning_points=10)
Frontier(points=10, assets=5, return=[0.0640638, 0.14], volatility=[0.0773622, 0.3])
```

## What changes along the frontier

`summary()` has one row per turning point, from the maximum-return portfolio
(`lambda = inf`) down to the minimum-variance one (`lambda = 0`). The `change`
column says what makes each point a turning point: `+x` when asset `x` leaves
its bound and enters the portfolio's free set, `-x` when it reaches a bound,
`+g[i]` or `-g[i]` when inequality row `i` starts or stops binding.

```python
print(frontier.summary())
```

```text
Efficient frontier: 10 points, 5 assets
#      lambda     return  volatility    sharpe  held  change
0         inf       0.14         0.3  0.466667     1
1        3.51       0.14         0.3  0.466667     1  +Pharma
2        1.04       0.13     0.21095  0.616259     2  +g[0]
3      1.0215       0.13     0.21095  0.616259     2  +Energy
4    0.981629   0.129291    0.207558  0.622917     3  -g[0]
5    0.463452   0.119197    0.168799  0.706148     3  +Tech
6    0.338589   0.112034    0.150826  0.742806     4  +Bonds
7   0.0446739  0.0688702   0.0787734  0.874282     4  -Crypto
8  0.00260827  0.0642186   0.0773648  0.830075     3  -Pharma
9           0  0.0640638   0.0773622  0.828103     3
```

Reading it from the top: the frontier starts all in Crypto. Pharma joins at
`lambda = 3.51`; at row 2 Pharma reaches the 50% sector cap, which binds
until Energy has entered and Pharma falls back below it (row 4). Tech and
Bonds join next, and close to the minimum-variance end Crypto and then Pharma
are sold out of the portfolio entirely.

## A portfolio for a target

The frontier is exact between turning points, so a portfolio for a target
return, volatility or `lambda` is found in closed form, not by a new solve:

```python
print(frontier.at_return(0.11))
print(frontier.at_volatility(0.15))

best = frontier.max_sharpe
print(best, round(best.sharpe_ratio, 4))
print(frontier.min_variance)
```

```text
FrontierPoint(return=0.11, volatility=0.146284, lamb=0.324735, weights=[0.1441, 0.3211, 0.3037, 0.0348, 0.1963])
FrontierPoint(return=0.111666, volatility=0.15, lamb=0.336081, weights=[0.1448, 0.3322, 0.3125, 0.0063, 0.2043])
FrontierPoint(return=0.076244, volatility=0.0850549, lamb=0.0948838, weights=[0.1306, 0.0965, 0.1256, 0.612 , 0.0352]) 0.8964
FrontierPoint(return=0.0640638, volatility=0.0773622, lamb=0, weights=[0.1158, 0.    , 0.0437, 0.8405, 0.    ])
```

`at_return`, `at_volatility`, `at_lambda`, `max_sharpe` and `min_variance` each
return a `FrontierPoint` with its `weights`, `expected_return`, `variance`,
`volatility`, `sharpe_ratio` and `lamb`, the
`lambda` at which the portfolio is optimal (exact between turning points, where
the weights are affine in `lambda`). Iterating the frontier yields the same
kind of point for each turning point.

For the least-volatile portfolio with a return of *at least* `r`, clamp the
target to the frontier's range: below the return of the minimum-variance
portfolio the floor does not bind.

```python
point = frontier.at_return(max(r, frontier.returns.min()))
```

`at_lambda(lam)` gives the portfolio at a given risk aversion, and
`turning_points` the turning points themselves, each with its `lamb`, its
`weights` and the mask of `free` assets.

## Tables and plots

`to_polars()` returns one row per point, with the risk and return columns
followed by one column of weights per asset, named as above. It needs `polars`
(`pip install "cvxcla[polars]"`):

```python
df = frontier.to_polars()
print(df.columns)
```

```text
['lambda', 'return', 'volatility', 'variance', 'sharpe', 'Tech', 'Pharma', 'Energy', 'Bonds', 'Crypto']
```

`plot(volatility=True)` draws the frontier with `plotly`
(`pip install "cvxcla[plot]"`).

## The LASSO path

A `Lasso` reads the same way: `summary()` lists the breakpoints of the path
with the features that enter or leave the support, `solution(lam)` evaluates
the coefficients at a penalty, and `to_polars()` tabulates the path.

```python
from cvxcla import Lasso

rng = np.random.default_rng(0)
x = rng.standard_normal((50, 4))
y = x @ np.array([1.5, 0.0, -2.0, 0.5]) + 0.1 * rng.standard_normal(50)
lasso = Lasso.problem(x, y).names(["age", "height", "dose", "weight"]).trace()
print(lasso.summary())
```

```text
LASSO path: 5 breakpoints, 4 features
#     lambda  nonzero        l1  change
0    90.1483        0         0  +dose
1    53.6103        1  0.708623  +age
2    17.6081        2   2.41639  +weight
3  0.0289777        3     4.023  +height
4          0        4   4.02701
```
