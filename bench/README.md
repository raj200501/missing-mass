# Benchmarks

Committed results of the two studies that back the numbers in the README.

| Directory | Study | Command |
|-----------|-------|---------|
| `sim/`    | Simulation study: closed worlds with known size; bias, RMSE and interval coverage of every estimator; entity-resolution errors; false-stop rate of the stopping rule | `missing-mass bench sim` |
| `replay/` | Retrieval replay: BM25 over a seeded offline corpus, several query formulations per information need as passes; naive, estimated and true recall; stopping rules against an oracle; yield forecast against the next pass | `missing-mass bench replay` |

`missing-mass bench all` runs both and rewrites `results.json` (everything
that was measured, with the seed, the command and the environment) and
`RESULTS.md` (tables rendered from `results.json`) in each directory. The
studies are deterministic for a given seed; on the same versions of numpy and
scipy the numbers are reproduced exactly, and only the timestamp, the
environment block and the wall time change.

`missing-mass bench all --smoke` runs a reduced version of both studies in a
few seconds and writes nothing unless `--output-dir` is given. It checks that
the studies run; its numbers are too noisy to quote.

The code of the studies is in `src/missing_mass/bench/`, so the command also
works from an installed package. The design of the studies and how to read the
two reference recalls of the replay are described in `docs/DESIGN.md`,
section 11.
