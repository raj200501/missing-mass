# Examples

## `runs/`

`runs/pass1.jsonl` to `runs/pass4.jsonl` are four passes over a simulated
closed world of 400 fictional companies: unequal discoverability (lognormal,
sigma 1.0), a mean detection probability of 0.25 per pass, dependence between
passes 1 and 2 and between passes 3 and 4 (latent correlation 0.2), 15% of the
names perturbed and a URL on 70% of the records. Each pass costs 2.5 units.

The four passes together find 225 of the 400 entities, so the true recall is
56.25%. `runs/truth.json` holds the true figures, including the recall after
each pass (23.75%, 35.5%, 47%, 56.25%), and the options of the generating
command:

```bash
missing-mass simulate --output-dir examples/runs --prefix pass --entities 400 --runs 4 \
    --detection 0.25 --heterogeneity lognormal --sigma 1.0 --rho 0.2 \
    --name-noise 0.15 --url-rate 0.7 --cost 2.5 --seed 7
```

The command is deterministic: running it again reproduces the files byte for
byte.

```bash
missing-mass estimate examples/runs/pass*.jsonl
missing-mass diagnose examples/runs/pass*.jsonl
missing-mass forecast examples/runs/pass*.jsonl --horizon 3
missing-mass stop examples/runs/pass*.jsonl --rule recall --target-recall 0.8
missing-mass resolve examples/runs/pass*.jsonl --sensitivity
missing-mass report examples/runs/pass*.jsonl
```

## `demo.py`

```bash
python examples/demo.py
```

runs the whole chain through the Python API on the example passes (estimate
with four estimators, diagnostics, yield forecast, both stopping rules) and
then on eight freshly simulated worlds of 1000 entities, comparing the
estimated recall with the true one. It needs no network access and finishes
in a few seconds.
