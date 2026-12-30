# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.1.0] - 2026-12-30

### Added

- `CaptureHistory`: entity-by-run matrix with frequency-of-frequencies counts,
  sequential mark and recapture statistics and capture-pattern counts.
- Estimators of the number of entities with standard errors and intervals:
  Chapman, Schnabel, Schumacher-Eschmeyer, Chao1, Chao2 (classic and
  bias-corrected), first- and second-order jackknife, Good-Turing coverage,
  ACE and ICE.
- Log-linear capture-recapture models with a main effect per run, a
  heterogeneity term and pairwise dependence terms, fitted by a Poisson
  regression implemented on numpy (iteratively reweighted least squares);
  forward search by AIC or BIC, Akaike-weighted model averaging with an
  unconditional standard error, profile-likelihood intervals.
- Recall with an interval; bootstrap intervals over entities.
- Diagnostics: tests for heterogeneity and for dependence between pairs of
  runs, a report of which estimators have an assumption violated, run-design
  findings and guidance.
- Yield forecast for further runs with a lower and an upper bound, a
  prediction interval and the cost per expected new entity.
- Two stopping rules (recall target with confidence, marginal cost per new
  entity) with an error-spending correction for repeated looks.
- Entity resolution with pluggable normalisers, blocking, fuzzy matching, a
  merge log and a sensitivity report over merge thresholds.
- JSON Lines input in two layouts, an adapter for recorded entity-discovery
  API results and an optional live adapter that reads its key from the
  environment.
- Closed-world simulator with unequal discoverability, dependence between
  runs and noisy names.
- Command line: `estimate`, `diagnose`, `forecast`, `report`, `stop`,
  `resolve`, `simulate`, `bench`. Python API: `estimate`, `estimate_all`,
  `forecast`, `should_stop`, `diagnose`.
- Benchmarks with committed results: a simulation study and a retrieval replay
  (`missing-mass bench`).
- A second replay on a public test collection with human relevance judgements
  (`missing-mass bench public`): CISI, downloaded on demand with a pinned
  checksum and not redistributed.
- Defined behaviour on degenerate input, tested for every command: empty
  runs, a single run, no overlap, complete overlap, repeats inside a run,
  malformed records, very large counts and costs. A result is printed without
  NaN, or the command exits with status 2 and a one-line message.
- Continuous integration on Python 3.11, 3.12 and 3.13: lint, formatting,
  strict type check, tests, benchmark smoke run and the demo; one more job
  runs the tests against numpy 1.26 and scipy 1.11, the lowest versions the
  package declares.
- `tools/release_check.sh`, the release verification from a fresh clone in a
  clean virtual environment.
- `tools/sync_readme.py`, which copies command output and benchmark tables
  into the README; a test fails when the README is stale.
- `python -m missing_mass` runs the command, for environments whose scripts
  directory is not on the path.
- `tools/property_sweep.sh`, which runs the property tests with random cases
  once per seed; an ordinary test run now draws the same cases every time.
- `docs/PAPER.md`, a short technical report: problem, method, evaluation
  with the committed numbers, limitations and related work.
- `tools/results_figure.py`, which draws `docs/figures/public_replay.svg`
  (estimate, interval and both references for each query of the public
  replay) from the committed results; a test fails when the figure is stale.
- `missing-mass report`: a static HTML report in one file (no script, no
  external resource) with the species-accumulation curve, the estimate and
  its interval, the yield forecast and the tables behind them.
- Simulation study: the stopping block has four worlds with correlated
  passes (in pairs and across all passes). The corrected recall rule with the
  default estimator made no false stop in them and rarely stopped; Chao2
  stops falsely in 12% to 22% of the sequences even with the correction.
- `missing-mass bench sim --jobs N`: the simulation study in `N` worker
  processes with identical results for any `N` (one random stream per task);
  1024 s with one process, 349 s with four on the machine of the committed
  run, measured before the stopping block grew.
- `docs/THEORY.md`: the formulas behind every estimator, interval, forecast
  and stopping rule as they are implemented, with their derivations and the
  function that computes each; a test checks that the functions it names
  exist.
- An exact upper limit for the case that one run returned every entity found
  (`containment_upper_limit`). Chapman and the log-linear models put the
  estimate at the observed count with a variance of zero there; the interval
  now ends at the largest universe that is still compatible with that run
  containing everything the other runs found, for every estimator, the
  bootstrap and the stopping rules. Found on the public replay, fixed starting
  from failing tests (`tests/test_containment.py`).

### Fixed

Defects found in earlier commits of this repository by probing the commands
and the Python API with the inputs a caller could plausibly pass. Each fix
started from a failing test.

- `report -o` and `resolve --output` refuse to write over one of their input
  files; `--threshold` above 1, `--bootstrap` between 1 and 19 and a negative
  `--seed` are refused with a message that names the option.
- `CaptureHistory.select_runs`, `prefix` and `pool` check run positions: a
  negative position counts from the end and is recognised as the run it names
  (pooling positions `0` and `-k` used to count that run twice), a position
  outside the history, a fractional position, a boolean and an empty pool are
  errors.
- `estimate`, `estimate_all`, `forecast` and `should_stop` refuse a numpy
  array as runs (a count matrix used to be read as one run per row, each
  returning the keys 0 and 1) and say how to pass either reading; `None`, a
  number, bytes or a mapping as runs, a level that is not a number in (0, 1)
  and a bootstrap count that is not 0 or an integer of at least 20 are
  refused with a message that names the argument; a numpy scalar is accepted
  as a level by every estimator (the log-linear models and the forecast used
  to refuse a 32-bit one); `diagnose` names its argument when it is not a
  `CaptureHistory`.
- `simulate` refuses an output directory that holds run files it would not
  replace. A second, shorter simulation into the same directory used to leave
  the last run of the first world next to the new ones, where `run*.jsonl`
  reads them as one set of runs.
- Input in which every record is malformed (a `--layout` or `--adapter` that
  does not fit the files) is reported as such, with the file and line of the
  first problem. The commands used to answer "no runs were given", "nothing
  to diagnose" or, for `stop` and `resolve`, a result for zero runs.
- `simulate` refuses a world of more than 10,000,000 entity-run pairs, which
  it cannot draw in memory, and names the two options. One zero too many in
  `--entities` used to end with the process killed for lack of memory.
- Text output is at most 88 characters wide: long sentences are folded at
  spaces and the table of `stop` is narrower. Wider lines were cut off in the
  README on the repository page and wrapped badly in a terminal.
- An option value out of range is reported with the name of the option
  (`--target-recall must be a recall above 0 and at most 1, got 1.5`). The
  messages named arguments of the Python API (`target_recall`, `max_looks`,
  `n_entities`) or suggested `allow_long_horizon=True`.
- `estimate --bootstrap` accepts at most 100,000 replicates. A larger count,
  one that would run for hours or never finish, is refused with the name of
  the option.
- An output that cannot be written (`report -o`, `bench --output-dir`) is
  reported as the path and the reason, as `resolve --output` already did,
  instead of `[Errno 2] No such file or directory: '...'`.
- Code blocks of every document fit the 88 columns a repository page shows;
  seven lines of `docs/SCHEMA.md` and `docs/THEORY.md` were wider. A test
  checks every Markdown file.
- A reader that stops early (`missing-mass ... | head`) is no longer reported
  as bad input: no "Broken pipe" message, exit status 141 instead of 2.
- `should_stop` refuses an unknown estimator name. The rule reads an
  estimator that fails at a look as "continue", so a misspelt name used to
  give a rule that never stops.
- `CaptureHistory.from_matrix` accepts unsigned integer matrices (a small
  `uint64` matrix used to be refused as too large); costs passed to a history
  must be finite non-negative numbers, as in the file loader (an infinite
  cost used to be accepted, a string gave an unrelated error); pooling works
  for runs whose ids are not strings.
