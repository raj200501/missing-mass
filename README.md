# missing-mass

Recall without a gold set: capture-recapture estimators, confidence intervals
and stopping rules for entity-discovery systems.

An entity-discovery run ("find every company that matches these criteria")
has no gold set in production, so its recall is unknown. `missing-mass`
estimates it from the overlap structure of repeated, differently formulated
runs: if several runs keep returning the same entities little is left to find;
if each run surfaces mostly new ones, a lot is.

Status: under active construction. The estimators, entity resolution, the input
layer and `missing-mass estimate` work today; see the Roadmap.

## Quickstart

```bash
pip install -e ".[dev]"
missing-mass estimate examples/runs/pass*.jsonl
```

The example runs are four passes over a simulated world of 400 entities; the
passes find 225 of them (true recall 56.25%).

## Roadmap

- `diagnose`, `forecast`, `stop`, `resolve`, `simulate` and `bench` commands
- simulation study and retrieval replay with committed results
- full README with measured results, `docs/THEORY.md`

## License

MIT, see `LICENSE`.
