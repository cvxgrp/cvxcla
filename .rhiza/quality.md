# Quality charter

This file holds the cvxcla maintainers' own quality decisions, which
`/rhiza:quality` reads before scoring. It changes no gate and no threshold:
`pyproject.toml` and the template's configuration still decide what the tools
enforce.

## Accepted deviations

### `src/cvxcla/types.py` maintainability index below 40

- **Accepted:** `uvx radon mi src -s` rates `src/cvxcla/types.py` at about 36
  (36.5 with radon 6.0.1). That is still grade A, but below the target of 40
  that #1040 set for the large modules.
- **Reason:** radon's formula includes the term `50 * sin(sqrt(2.4 * C))`, where
  `C` is the percentage of comment and docstring lines. About two-thirds of
  `types.py` is docstrings with runnable examples, which are the API reference
  and are checked by the doctest gate. That puts `C` near 175%, close to a low
  point of the sine, so cutting code barely raises the score.
  - #1042 moved the segment maths into `_frontier_math.py` and the presentation
    into `_frontier_view.py`, and #1086 moved `FrontierPoint` and `TurningPoint`
    into `_points.py`. What remains is `Frontier`, its properties, and thin
    methods that call those modules.
  - Even with `C` at the sine's peak, the file would score 38.5.
  - Moving `Frontier` into a module of its own only relabels the problem: the
    new module scores the same 34.
  - Reaching 40 would mean cutting the documentation or splitting cohesive
    logic, and the maintainers chose neither.
- **Scope:** this covers the maintainability index of `types.py` only. The file
  is still held to every other bar: at most 700 lines, no block rated C or worse
  by `uvx radon cc src -n C`, and 100% coverage. If a change raises its
  complexity or adds logic back to it, the deviation no longer applies.
- **Decided in:** #1040, closed by the maintainers after #1042.
