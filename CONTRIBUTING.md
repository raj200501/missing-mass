# Contributing

Bug reports and pull requests are welcome.

## Development setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

## Checks that must pass

```bash
ruff check .
ruff format --check .
mypy --strict src
pytest
```

The continuous-integration workflow runs the same commands on Python 3.11,
3.12 and 3.13, plus `missing-mass bench all --smoke` and
`python examples/demo.py`, and runs the tests once more against the lowest
numpy and scipy versions that `pyproject.toml` allows. The test suite treats
numerical warnings as errors.

## Release verification

Before a release, verify the published state rather than the working tree:

```bash
tools/release_check.sh python3.11
```

The script clones the public repository into a temporary directory, creates a
clean virtual environment and runs the install, the README quickstart
commands, the comparison of the README with its sources, lint, the strict
type check, the full test suite and the benchmark smoke run. A second
argument names the directory to work in, a third a different repository (a
local path works). Run it with the oldest and the newest supported Python.

## Ground rules

- Runtime dependencies are numpy and scipy only.
- A new estimator needs: the formula and its assumptions in the docstring, a
  hand-worked test case with the arithmetic written out, a variance and an
  interval, and an entry in the simulation study so that its bias, RMSE and
  coverage are measured rather than asserted.
- The property tests draw the same cases on every ordinary run, so that a
  run on another machine checks what the checks of the repository checked.
  New cases are explored on purpose with `tools/property_sweep.sh` (300 seeds
  by default). When a seed fails, reproduce it with the command the script
  names, pin the counterexample on the test with `@example`, and fix the
  cause in the same pull request.
- Numbers in the README must be reproducible by a command in the repository.
  If you change an estimator, regenerate the committed benchmark results with
  `missing-mass bench all --jobs 4` and `missing-mass bench public --download`
  (run them one after the other on an idle machine: the reports record the
  wall time), run `python tools/sync_readme.py` to copy the changed tables and
  command output into the README and `python tools/results_figure.py` to
  redraw the figure, reread the sentences that interpret them (in the README
  and in `docs/PAPER.md`, whose tables repeat rows of the README), and
  include all of it in the same pull request. Tests fail when the README or the
  figure and the results disagree.
- Example data uses neutral domains (companies, restaurants, open-source
  projects, books) and reserved names such as `.example` domains.
- Keep modules few and well tested; prefer extending an existing module to
  adding a new one.
