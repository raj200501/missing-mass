# Examples

`runs/pass1.jsonl` to `runs/pass4.jsonl` are four passes over a simulated
closed world of 400 fictional companies with heterogeneous discoverability
(lognormal, sigma 1.0), a mean per-pass detection probability of 0.25, mild
dependence between passes 1-2 and 3-4, and noisy names. The four passes
together find 225 of the 400 entities, so the true recall is 56.25%.

```bash
missing-mass estimate examples/runs/pass*.jsonl
```
