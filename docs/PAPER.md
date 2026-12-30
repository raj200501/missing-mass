# Recall without a gold set: capture-recapture estimation for entity discovery

Technical report for `missing-mass` 0.1.0. The [README](../README.md) has the
commands behind every number below.

## Abstract

An entity-discovery query asks for every entity that matches some criteria,
and in production there is no gold set against which to measure recall. The
package described here estimates recall from the overlap of repeated,
differently formulated passes over the same question, and derives an
interval, a yield forecast and two stopping rules. In a simulation with a
known universe the default estimator has a mean recall error of -1.1 points
where the naive count errs by +48.8, and its 95% intervals cover in 78% of
the cases. On a synthetic retrieval replay it understates recall. On a public
test collection the sequentially corrected recall rule stopped early for 5 of
24 queries, which no simulated world reproduces.

## 1 Problem

A query such as "find every company that matches these criteria", as served
by products like [Parallel FindAll](https://parallel.ai/products/findall),
returns a list, and nobody knows what fraction of the matching entities it
holds. The naive figure, entities found over entities known, is 100% by
construction. Repeated passes carry the missing information in how much they
overlap: if they keep returning the same entities, little is left to find; if
each returns mostly new ones, a lot is. The quantity to estimate is the
number `N` of entities the passes could have found.

Recall here always means recall over the *discoverable universe*: the entities
that passes of this kind can return. Entities that no pass can reach are
invisible to every estimator.

## 2 Method

Formulas are in [THEORY.md](THEORY.md), decisions in [DESIGN.md](DESIGN.md),
file formats in [SCHEMA.md](SCHEMA.md).

- **Entity resolution.** Records are matched by registered domain, normalised
  name and location and caller ids, then by fuzzy name matching inside blocks
  (threshold 0.90). Every merge is logged.
- **Capture history.** The entity-by-pass matrix; everything else is computed
  from it.
- **Estimators of `N`**, each with a standard error and an interval: Chapman,
  Schnabel, Schumacher-Eschmeyer, the Chao1 and Chao2 lower bounds, two
  jackknives, ACE, ICE and log-linear models.
- **Default.** For three to twelve passes, log-linear models with a term for
  heterogeneity and terms for dependent pairs of passes, fitted by Poisson
  regression and averaged with Akaike weights; the standard error includes
  the disagreement between models. Two passes use Chapman, more than twelve
  Chao2.
- **Interval.** The unseen count `f0 = N_hat - D`, with `D` entities found,
  is treated as log-normal: `[D + f0/C, D + f0*C]`. Recall is `D / N` and `D`
  is known exactly, so the interval maps to recall with the same coverage.
- **Forecast.** The expected number of new entities in the next pass lies
  between a one-node Gauss quadrature value and the Good-Turing value; the
  default is the small-sample form of the lower bound.
- **Stopping rules.** The recall rule stops when the lower confidence bound
  for recall reaches a target `r` at confidence `1 - delta`; the cost rule
  stops when the forecast cost per new entity exceeds a budget, and its
  confident version uses an upper confidence limit of the yield. Looks after
  every pass are corrected by error spending with a union bound: look `t`
  receives the share `delta * 6 / (pi^2 t^2)` of the error probability. The
  first look is after the third pass.

## 3 Evaluation

The numbers are copied from the committed results
([simulation](../bench/sim/RESULTS.md),
[synthetic replay](../bench/replay/RESULTS.md),
[public replay](../bench/public/RESULTS.md)).

**Worked example.** [`examples/runs`](../examples/runs) holds four passes over
a simulated world of 400 companies. They found 225. The default estimates 434
(95% interval 333 to 630), a recall of 52% (36% to 68%); the true recall is
225 / 400 = 56%.

**Simulation with a known universe.** Recall error over the 60 scenarios with
at least three passes:

| estimator | mean recall error (points) | recall RMSE (points) | interval coverage | interval overstates recall |
|---|---|---|---|---|
| naive | +48.8 | 48.9 | 0% | 100% |
| chapman | +19.2 | 19.9 | 20% | 80% |
| chao2 | +19.0 | 19.6 | 15% | 85% |
| loglinear (default) | -1.1 | 7.6 | 78% | 7% |

The summary hides the shape of discoverability. When it is lognormal the
default is within 2% of `N`, with a coverage of 85% to 89%. When it is Zipf
distributed the default overestimates `N` by 49% (coverage 23%). On sequences
of seven passes the corrected recall rule made no false stop with the default
estimator, under independent or correlated passes; without the correction, up
to 9.5%.

**Retrieval replays.** One corpus is synthetic (6000 fictional companies, 12
information needs, 16 query formulations each, BM25). The other is CISI, a
public test collection of 1,460 abstracts with human relevance judgements (24
queries). Two references bracket the recall that the estimators aim at:
*discoverable* counts the relevant entities that any of the 16 formulations
returns, *all* counts every relevant entity. With four passes:

| collection | estimator | mean error vs discoverable (points) | covers discoverable | mean error vs all (points) |
|---|---|---|---|---|
| synthetic | naive | +18.2 | 0% | +26.6 |
| synthetic | chao2 | +0.8 | 52% | +9.2 |
| synthetic | default | -13.2 | 51% | -4.8 |
| CISI | naive | +21.2 | 1% | +52.0 |
| CISI | chao2 | +7.9 | 82% | +38.8 |
| CISI | default | +3.5 | 83% | +34.4 |

On the synthetic replay the default understates recall against the
discoverable reference by 7 to 16 points from three passes on, and its
interval lies below both references in 19% to 51% of the cases. On CISI, for
the first four formulations of each query, its interval contains the
discoverable figure for 20 of 24 queries and the all-documents figure for 6,
and lies entirely above both for 4:

![Estimated recall with 95% intervals for 24 CISI queries after four passes, against the recall over discoverable documents and over all relevant documents](figures/public_replay.svg)

Over the first 8 formulations, the corrected recall rule (target 0.8) fired
for 3 of 12 needs on the synthetic replay, never too early, and saved 9% of
the cost where an oracle would have saved 53%. On CISI it fired for 8 of 24
queries, 5 of them too early. The confident cost rule made no premature stop
on either collection and saved 5% and 21%. The forecast for the next pass was
11.1 new entities against 9.3 realised on the synthetic replay, with 64% of
the realised numbers inside the 95% prediction interval (CISI: 1.6 against
1.8, 94%).

## 4 Limitations

- **Discoverable universe.** The two references differ by 8 points of recall
  on average on the synthetic replay with four passes and by 31 points on the
  public collection. Only different kinds of pass widen the universe.
- **Coverage.** The 95% intervals of the default cover in 78% of simulated
  cases over the 60 scenarios with at least three passes, and in 23% under
  Zipf discoverability, where the default overestimates `N` by half.
- **Correlated passes.** At a latent correlation of 0.6 in the simulation the
  bias of `N` is -7% for the default (coverage 82%) and -41% for Chao2.
- **Stopping on real passes.** On the public collection the corrected recall
  rule stopped early for 5 of 24 queries, twice its nominal error probability
  of 10%. No simulated world reproduces it, so the cause is not established.
- **Entity-resolution errors.** In the simulation, 7% surplus entities from
  missed merges raise the bias of `N` from 6% to 43%.
- **Small samples.** With 200 entities and four passes the relative RMSE of
  `N` is 19% to 54% for the default.

## 5 Related work

The estimators come from the statistics of closed populations sampled
repeatedly. The bibliographic records of four classic papers give their
subjects as: Good (1953), the population frequencies of species and the
estimation of population parameters; Good and Toulmin (1956), the number of
new species, and the increase in population coverage, when a sample is
increased; Chao (1987), estimating the population size for
capture-recapture data with unequal catchability; Fienberg (1972), the
multiple recapture census for closed populations and incomplete `2^k`
contingency tables.

Orlitsky, Suresh and Wu (2015) state that the estimator of Good and Toulmin
predicts the yield of a further sample no larger than the one observed, and
derive estimators with guarantees for a further sample larger by a factor
proportional to `log n`; the forecast here claims only the shorter range.
Chung, Mortensen, Binnig and Kraska (2015) use the overlap between data
sources to estimate the number and values of missing items and their effect
on aggregate queries, the closest setting to this one. Cormack and Grossman
(2015) study continuous active learning for technology-assisted review, in
which documents are reviewed with relevance feedback until substantially all
relevant ones have been reviewed; this package uses overlap alone.

## References

Titles are omitted, as in [THEORY.md](THEORY.md).

- Chao (1987), Biometrics 43(4), from page 783.
  [doi:10.2307/2531532](https://doi.org/10.2307/2531532)
- Chung, Mortensen, Binnig and Kraska (2015),
  [arXiv:1507.05591](https://arxiv.org/abs/1507.05591)
- Cormack and Grossman (2015),
  [arXiv:1504.06868](https://arxiv.org/abs/1504.06868)
- Fienberg (1972), Biometrika 59(3), 591-603.
  [doi:10.1093/biomet/59.3.591](https://doi.org/10.1093/biomet/59.3.591)
- Good (1953), Biometrika 40(3-4), 237-264.
  [doi:10.1093/biomet/40.3-4.237](https://doi.org/10.1093/biomet/40.3-4.237)
- Good and Toulmin (1956), Biometrika 43(1-2), 45-63.
  [doi:10.1093/biomet/43.1-2.45](https://doi.org/10.1093/biomet/43.1-2.45)
- Orlitsky, Suresh and Wu (2015),
  [arXiv:1511.07428](https://arxiv.org/abs/1511.07428)
- CISI collection, Glasgow IDOM test collections:
  [ir.dcs.gla.ac.uk/resources/test_collections/cisi](https://ir.dcs.gla.ac.uk/resources/test_collections/cisi/);
  archive URL and checksum in
  [`src/missing_mass/bench/public.py`](../src/missing_mass/bench/public.py).
- Parallel FindAll product page:
  [parallel.ai/products/findall](https://parallel.ai/products/findall).
