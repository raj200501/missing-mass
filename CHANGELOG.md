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
- Recall with an interval, bootstrap intervals over entities.
- Entity resolution with pluggable normalisers, blocking and fuzzy matching.
- JSON Lines input in two layouts and an adapter for recorded entity-discovery
  API results.
- `missing-mass estimate` command and the Python API `estimate`.
