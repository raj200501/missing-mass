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
- Command line: `estimate`, `diagnose`, `forecast`, `stop`, `resolve`,
  `simulate`, `bench`. Python API: `estimate`, `forecast`, `should_stop`,
  `diagnose`.
- Benchmarks with committed results: a simulation study and a retrieval replay
  (`missing-mass bench`).
