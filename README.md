# missing-mass

Recall without a gold set: capture-recapture estimators, confidence intervals
and stopping rules for entity-discovery systems.

An entity-discovery run ("find every company that matches these criteria")
has no gold set in production, so its recall is unknown. `missing-mass`
estimates it from the overlap structure of repeated, differently formulated
runs: if several runs keep returning the same entities little is left to find;
if each run surfaces mostly new ones, a lot is.

Status: the estimators, diagnostics, yield forecast, stopping rules, entity
resolution, the simulator, every command and both benchmarks work. Measured
results are in `bench/sim/RESULTS.md` and `bench/replay/RESULTS.md`; the
decisions behind them are in `docs/DESIGN.md` and the data formats in
`docs/SCHEMA.md`. This README is still a summary; see the Roadmap.

## Quickstart

```bash
pip install -e ".[dev]"
missing-mass estimate examples/runs/pass*.jsonl
missing-mass diagnose examples/runs/pass*.jsonl
python examples/demo.py
missing-mass bench all --smoke
```

The example runs are four passes over a simulated world of 400 entities; the
passes find 225 of them (true recall 56.25%). `examples/README.md` lists the
other commands.

## Roadmap

- hardening for degenerate and very large inputs, continuous integration
- full README with the measured results and guidance on choosing an estimator
- a second replay on a public test collection
- `docs/THEORY.md`

## License

MIT, see `LICENSE`.
