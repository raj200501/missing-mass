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

The continuous-integration workflow runs the same commands on Python 3.11 and
3.12, plus `missing-mass bench all --smoke` and `python examples/demo.py`.
The test suite treats numerical warnings as errors.

## Ground rules

- Runtime dependencies are numpy and scipy only.
- A new estimator needs: the formula and its assumptions in the docstring, a
  hand-worked test case with the arithmetic written out, a variance and an
  interval, and an entry in the simulation study so that its bias, RMSE and
  coverage are measured rather than asserted.
- Numbers in the README must be reproducible by a command in the repository.
  If you change an estimator, regenerate the committed benchmark results with
  `missing-mass bench all`, run `python tools/sync_readme.py` to copy the
  changed tables and command output into the README, reread the sentences
  that interpret them, and include all of it in the same pull request. A test
  fails when the README and the results disagree.
- Example data uses neutral domains (companies, restaurants, open-source
  projects, books) and reserved names such as `.example` domains.
- Keep modules few and well tested; prefer extending an existing module to
  adding a new one.
