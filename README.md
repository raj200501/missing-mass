# missing-mass

`missing-mass` estimates the recall of an entity-discovery system ("find every
company that matches these criteria") when there is no gold set. It reads the
results of repeated passes over the same question and turns how much they
overlap into an estimate of how many entities there are to find
(capture-recapture), with a confidence interval, a forecast of what one more
pass would add and a rule for when to stop.

Four passes over a simulated world of 400 companies, of which they found 225:

```bash
missing-mass estimate examples/runs/pass*.jsonl
```

<!-- begin: run: missing-mass estimate examples/runs/pass*.jsonl -->
```text
4 runs, 225 distinct entities after resolution
  run                         size     new  seen before      cost
  pass1                         95      95            0       2.5
  pass2                        100      47           53       2.5
  pass3                        108      46           62       2.5
  pass4                        114      37           77       2.5

method: loglinear (selected by auto), weighted average of 23 models (best:
    heterogeneity+pair(0,1)+pair(1,3))
  estimated total N    433.7   (se 72.7)
  95% interval for N   [332.6, 630.0]   (log)
  estimated unseen     208.7
  estimated recall     51.9%   95% interval [35.7%, 67.7%]
  naive recall         100.0%   (found / union of all runs, by construction)

Recall is relative to the discoverable universe of these runs: the entities that
    a pass of this kind can return. Entities that no pass can ever reach are
    invisible to every estimator and are not counted.
```
<!-- end -->

The true recall is 225 / 400 = 56%, inside the interval; the naive figure is
100% by construction. [Results](#results) measures how often that holds on
simulated worlds, on a synthetic retrieval replay and on a public test
collection with human relevance judgements (the figure there shows it query
by query), and [Limitations](#limitations) lists where it does not.
[Quickstart](#quickstart) has the installation and the other commands, and
[docs/PAPER.md](docs/PAPER.md) is a short technical report with the method,
the evaluation and the limitations in one place.

## The problem

An entity-discovery query ("find every company that matches these criteria",
as in products like [Parallel FindAll](https://parallel.ai/products/findall))
has no gold set in production, so nobody knows what fraction of the matching
entities a run returned. Repeated, differently formulated passes over the same
question do carry that information in how much they overlap: if the passes
keep returning the same entities, little is left to find; if each pass returns
mostly new ones, a lot is.

**Worked example.** `examples/runs` holds the four passes of the example
above. Pass 1 returned 95 companies and pass 2 returned 100, of
which 53 were already in pass 1. If pass 2 is an independent sample of the
same universe, 53 of 100 means pass 1 holds about 53% of it, so the universe
has about 95 x 100 / 53 = 179 companies. That is the whole idea, and on these
data it is wrong by more than a factor of two: popular companies are found by
every pass, and passes 1 and 2 were generated to be correlated, both of which
inflate the overlap. With all four passes and a model that has a term for
unequal discoverability and terms for dependent pairs of passes, the estimate
is 434 companies (95% interval 333 to 630), that is a recall of 52% (36% to
68%) against a true recall of 56%.

## How it works

```
pass1.jsonl -+
pass2.jsonl -+-> entity resolution -> capture history -> estimators
pass3.jsonl -+   (domain, name,       entity  p1 p2 p3    |-> N with interval,
pass4.jsonl -+    fuzzy matching,     acme     1  1  0    |   recall = found / N
                  merge log)          globex   0  1  0    |-> diagnostics
                                      initech  1  0  0    |-> yield forecast
                                                          |-> stop or continue
```

1. **Entity resolution** decides which records in different passes are the
   same entity (registered domain, normalised name and location, caller ids,
   then fuzzy name matching inside blocks). Every merge is logged with the
   rule that caused it.
2. The **capture history** is the entity-by-pass matrix. Everything else is
   computed from it.
3. **Estimators** of the number of discoverable entities `N`, each with a
   standard error and an interval: Chapman, Schnabel, Schumacher-Eschmeyer,
   Chao1 and Chao2 lower bounds, first- and second-order jackknife, ACE and
   ICE, and log-linear models with terms for heterogeneity and for dependence
   between pairs of passes, fitted by a Poisson regression implemented on
   numpy and averaged with Akaike weights.
4. **Recall** is `found / N`. Because `found` is known exactly, the interval
   for `N` maps to an interval for recall with the same coverage.
5. **Forecast and stopping.** A Good-Toulmin style forecast gives the expected
   number of new entities in the next passes and the cost per new entity.
   There are two stopping rules: stop when the lower confidence bound for
   recall reaches a target `r` at confidence `1 - delta` (from the interval
   for `N`, with a correction for looking after every pass), or stop when the
   forecast cost per new entity exceeds a budget.
6. **Report.** The same numbers as text, as JSON, or as one static HTML page
   with the accumulation curve.

Recall here always means recall over the *discoverable universe*: the entities
that passes of this kind can return. Entities that no pass can reach are
invisible to every estimator. See Limitations.

## Quickstart

Requires Python 3.11 or later; the runtime dependencies are numpy (1.26 or
later) and scipy (1.11 or later).

```bash
git clone https://github.com/raj200501/missing-mass.git
cd missing-mass
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
missing-mass estimate examples/runs/pass*.jsonl
```

The last command prints the estimate shown at the top of this page.

Should we stop? The rule below asks for a recall of at least 80% with 95%
confidence and looks after every pass from the third on:

```bash
missing-mass stop examples/runs/pass*.jsonl --rule recall --target-recall 0.8
```

<!-- begin: run: missing-mass stop examples/runs/pass*.jsonl --rule recall --target-recall 0.8 -->
```text
4 runs, 225 distinct entities after resolution
rule: recall; estimator auto; total error probability 0.05 spread over the looks
    (schedule basel)
  after run  found        N  recall  recall >= new next cost/new cum. cost  decision
          3    188    585.5   32.1%      15.1%     24.5    0.102       7.5  continue
          4    225    433.7   51.9%      32.2%     20.5    0.122        10  continue

CONTINUE after run 4: the lower bound for recall at confidence 0.992401 is
    0.3217, below the target 0.8

Recall is relative to the discoverable universe of these runs: the entities that
    a pass of this kind can return. Entities that no pass can ever reach are
    invisible to every estimator and are not counted.
```
<!-- end -->

What would more passes add, and at what cost?

```bash
missing-mass forecast examples/runs/pass*.jsonl --horizon 3
```

<!-- begin: run: missing-mass forecast examples/runs/pass*.jsonl --horizon 3 -->
```text
4 runs, 225 distinct entities after resolution
yield forecast for the next 3 run(s) after 4 runs and 225 entities (method gauss1)
     run   expected new   cumulative
      +1           20.5         20.5
      +2           15.2         35.7
      +3           11.2         47.0

next run: 20.5 new entities expected (se 2.3); lower bound 20.5, Good-Turing
    upper bound 27.8
  95% prediction interval for the number actually returned: 11 to 31
  cost of the next run 2.5: 0.122 per expected new entity (95% interval 0.098 to 0.151)
valid range: the point forecast is reliable up to 4 run(s) ahead; it assumes
    future runs differ from the past ones as the past ones differ from each
    other
```
<!-- end -->

The fifth pass of the same simulated world is not part of the example, so
this forecast is not checked here; the replay below checks forecasts against
passes that were actually run.

Other commands: `missing-mass diagnose` (heterogeneity, dependent passes,
violated assumptions, run-design findings), `missing-mass resolve` (entity
resolution with a merge log and a sensitivity report over merge thresholds),
`missing-mass simulate` (worlds with a known answer), `missing-mass bench`
(the studies below). Every command except `report` and `bench` takes `--json`.

`missing-mass report` writes the same numbers as one static HTML file: the
accumulation curve (distinct entities found after each pass), the estimated
universe as a reference line with its interval as a band, the forecast as a
continuation of the curve, and the tables behind the picture. The file
contains no script and loads nothing from the network.

```bash
missing-mass report examples/runs/pass*.jsonl
```

An offline demo of the Python API, which also compares the estimate with the
truth on eight freshly simulated worlds, runs in a few seconds:

```bash
python examples/demo.py
```

## Results

Every number in this section is copied by `tools/sync_readme.py` from files
that `missing-mass bench` writes, the figure is drawn from the same files by
`tools/results_figure.py`, and the test suite fails if either is stale. To
regenerate everything:

```bash
missing-mass bench all --jobs 4         # about 12 minutes on the hardware below
missing-mass bench public --download    # about 5 minutes; fetches a 775 kB archive
python tools/sync_readme.py
python tools/results_figure.py
```

### Retrieval replay: naive, estimated and true recall

<!-- begin: header: bench/replay/RESULTS.md -->
Generated by `missing-mass bench replay` on 2026-12-30 12:21 UTC.
- Hardware: Intel(R) Xeon(R) Processor @ 2.80GHz, 4 logical CPUs, one process
- Software: Python 3.11.18, numpy 2.4.6, scipy 1.17.1, missing-mass 0.1.0 on Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39
- Seed: 20260101; wall time: 241.1 s
<!-- end -->

A seeded offline corpus of 6000 fictional companies is searched with a BM25
implementation in this package. Each of 12 information needs has a pool of 16
query formulations; one formulation is one pass (top 200 documents). Ground
truth is enumerable from the company attributes. The recall the estimators
aim at (over the entities that passes of this kind can return) is not
observable even here, so two references bracket it: **discoverable** counts
the relevant entities that any of the 16 formulations returns (an upper bound
on recall), **all** counts every relevant entity in the corpus (a lower
bound).

Four passes per need, identities from entity resolution:

<!-- begin: table: bench/replay/RESULTS.md#Headline: naive, estimated and true recall -->
| need | truth | discoverable | found (true) | naive recall | Chapman recall | Chao2 recall (95% interval) | default estimate of recall (95% interval) | true recall, discoverable | true recall, all |
|---|---|---|---|---|---|---|---|---|---|
| robotics-germany | 90 | 90 | 95 (87) | 100% | 92% | 89% (77% to 95%) | 91% (80% to 96%) | 97% | 97% |
| coffee-recent | 71 | 71 | 79 (68) | 100% | 88% | 89% (76% to 96%) | 88% (76% to 95%) | 96% | 96% |
| cooperative-canada | 83 | 69 | 60 (59) | 100% | 98% | 96% (85% to 99%) | 96% (82% to 99%) | 86% | 71% |
| board-games-small | 222 | 221 | 214 (192) | 100% | 86% | 79% (70% to 86%) | 72% (60% to 82%) | 87% | 86% |
| bicycle-makers | 362 | 362 | 391 (344) | 100% | 83% | 81% (75% to 86%) | 82% (75% to 87%) | 95% | 95% |
| family-japan | 160 | 135 | 97 (94) | 100% | 97% | 88% (73% to 95%) | 72% (41% to 90%) | 70% | 59% |
| weather-venture | 127 | 126 | 137 (119) | 100% | 88% | 80% (68% to 89%) | 67% (45% to 84%) | 94% | 94% |
| large-united-states | 164 | 124 | 114 (109) | 100% | 85% | 78% (63% to 88%) | 47% (27% to 69%) | 88% | 66% |
| bookbinding-old | 114 | 112 | 112 (96) | 100% | 71% | 71% (56% to 82%) | 69% (52% to 83%) | 86% | 84% |
| listed-recent | 380 | 196 | 130 (127) | 100% | 92% | 89% (80% to 95%) | 79% (44% to 95%) | 65% | 33% |
| venture-germany-recent | 128 | 88 | 81 (72) | 100% | 57% | 77% (61% to 88%) | 74% (41% to 92%) | 82% | 56% |
| furniture-family | 124 | 124 | 132 (113) | 100% | 93% | 89% (79% to 95%) | 77% (56% to 90%) | 91% | 91% |
<!-- end -->

The same comparison over random subsets of the pool (120 cases per row). The
two interval columns to read are "interval above discoverable" (recall
overstated against both references) and "interval below all" (understated
against both):

<!-- begin: table: bench/replay/RESULTS.md#All estimators over random subsets of passes; rows: naive, chapman, chao2, auto -->
| passes | estimator | cases | mean estimated recall | mean error vs discoverable (points) | mean abs. error vs discoverable | covers discoverable | interval above discoverable | mean error vs all (points) | covers all | interval below all |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | naive | 120 | 100% | +36.9 | 36.9 | 0% | 100% | +43.4 | 0% | 0% |
| 2 | chapman | 120 | 68% | +5.0 | 19.8 | 46% | 32% | +11.5 | 48% | 15% |
| 2 | chao2 | 120 | 67% | +3.4 | 19.9 | 45% | 31% | +9.9 | 48% | 17% |
| 2 | auto | 120 | 68% | +5.0 | 19.8 | 46% | 32% | +11.5 | 48% | 15% |
| 3 | naive | 120 | 100% | +25.5 | 25.5 | 0% | 100% | +33.2 | 0% | 0% |
| 3 | chapman | 120 | 78% | +3.8 | 17.2 | 32% | 36% | +11.5 | 35% | 22% |
| 3 | chao2 | 120 | 77% | +2.5 | 15.7 | 39% | 32% | +10.2 | 41% | 22% |
| 3 | auto | 120 | 68% | -6.6 | 17.5 | 59% | 11% | +1.1 | 67% | 19% |
| 4 | naive | 120 | 100% | +18.2 | 18.2 | 0% | 100% | +26.6 | 0% | 0% |
| 4 | chapman | 120 | 86% | +4.0 | 14.6 | 28% | 41% | +12.4 | 25% | 25% |
| 4 | chao2 | 120 | 83% | +0.8 | 10.6 | 52% | 23% | +9.2 | 39% | 21% |
| 4 | auto | 120 | 69% | -13.2 | 15.7 | 51% | 2% | -4.8 | 62% | 35% |
| 6 | naive | 120 | 100% | +10.8 | 10.8 | 4% | 96% | +20.3 | 4% | 0% |
| 6 | chapman | 120 | 93% | +4.1 | 8.0 | 43% | 37% | +13.6 | 28% | 18% |
| 6 | chao2 | 120 | 87% | -1.8 | 7.6 | 54% | 15% | +7.7 | 37% | 26% |
| 6 | auto | 120 | 74% | -15.5 | 17.0 | 34% | 1% | -6.0 | 55% | 39% |
| 8 | naive | 120 | 100% | +5.8 | 5.8 | 15% | 85% | +16.1 | 13% | 0% |
| 8 | chapman | 120 | 96% | +1.6 | 4.7 | 42% | 25% | +11.9 | 26% | 26% |
| 8 | chao2 | 120 | 90% | -4.1 | 6.0 | 53% | 3% | +6.2 | 39% | 32% |
| 8 | auto | 120 | 80% | -14.1 | 14.2 | 19% | 0% | -3.8 | 38% | 51% |
<!-- end -->

What this shows, without rounding in our favour:

* The naive figure is useless: it reports 100% when the mean true recall is
  between 57% and 94%, depending on the number of passes and the reference.
* Chao2 is close to the discoverable reference from four passes on and
  overstates recall against the full ground truth by 6 to 10 points; its
  interval lies entirely above both references in 23% of the cases with four
  passes.
* The default (`auto`: Chapman for two passes, averaged log-linear models from
  three) errs in the other direction. It understates recall against the
  discoverable reference by 7 to 16 points from three passes on and is within
  6 points of the full ground truth; its interval overstates recall against
  both references in 2% of the cases or fewer from four passes on, and lies
  below both references in 19% to 51% of the cases.
* Neither interval reaches its nominal 95% against either reference. The
  quantity both aim at lies between the two references, so a miss of one of
  them is not necessarily an error, but an interval that lies beyond both is.
  Entity-resolution errors explain a large part of those at four passes (with
  true identities the default's interval lies below both references in 12% of
  the cases, not 35%) and a smaller part at eight (38%, not 51%; second
  aggregate table of `bench/replay/RESULTS.md`). The rest is retrieval
  behaviour that none of the models describes.

### Stopping rules on the replay

Rules applied after every pass over the first 8 formulations of each need.
Cost is the number of documents evaluated; the oracle knows the true recall
and the true yield of the next pass.

<!-- begin: table: bench/replay/RESULTS.md#Stopping rules -->
| rule | fired (of needs) | premature stops | stops below target vs all entities | entities missed by premature stops | cost | cost of running every pass | saved | oracle cost | cost spent after the oracle would have stopped |
|---|---|---|---|---|---|---|---|---|---|
| recall >= 0.8, corrected (basel) | 3 of 12 | 0 | 0 | 0 | 17400 | 19200 | 9% | 9000 | 8400 |
| recall >= 0.8, uncorrected | 7 of 12 | 0 | 2 | 0 | 15400 | 19200 | 20% | 9000 | 6400 |
| cost <= 40 per new entity, point | 9 of 12 | 1 | n/a | 0 | 14200 | 19200 | 26% | 9800 | 4400 |
| cost <= 40 per new entity, confident | 6 of 12 | 0 | n/a | 0 | 18200 | 19200 | 5% | 9800 | 8400 |
<!-- end -->

The recall rule with the sequential correction never stopped too early and
saved 9% of the cost of running all eight passes, where an oracle would have
saved 53%: the price of a lower confidence bound that is honest about a wide
interval. Without the correction it saved 20% and made two stops at which
recall over all relevant entities was below the target. The cost rule in its
point version saved 26% with one premature stop; the confident version saved
5% with none.

The yield forecast was checked against the pass that actually followed (72
cases):

<!-- begin: table: bench/replay/RESULTS.md#Yield forecast -->
| mean predicted new entities | mean realised | mean lower bound | mean upper bound | mean abs. error | realised inside the prediction interval | realised between the two bounds |
|---|---|---|---|---|---|---|
| 11.1 | 9.3 | 11.1 | 16.7 | 6.2 | 64% | 17% |
<!-- end -->

It overpredicts by about two entities per pass on average and its 95%
prediction interval contains the realised number in 64% of the cases. The
forecast assumes exchangeable passes of equal size; query formulations are
neither.

### Replay on a public test collection

<!-- begin: header: bench/public/RESULTS.md -->
Generated by `missing-mass bench public --download` on 2026-12-30 12:26 UTC.
- Hardware: Intel(R) Xeon(R) Processor @ 2.80GHz, 4 logical CPUs, one process
- Software: Python 3.11.18, numpy 2.4.6, scipy 1.17.1, missing-mass 0.1.0 on Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39
- Seed: 20260203; wall time: 294.9 s
<!-- end -->

The corpus above is synthetic, so the experiment is repeated on CISI, a
public test collection of 1,460 abstracts from information science with human
relevance judgements. A document is an entity; the 24 judged queries with at
least 30 relevant documents and at least 8 content terms are the needs; a
pass runs a random half of the query's terms through BM25 and returns the
judged-relevant documents among the top 100. Documents are identified by
number, so there are no entity-resolution errors. The collection is
downloaded on demand and not redistributed here
([`bench/README.md`](bench/README.md)).

![Estimated recall with 95% intervals for 24 CISI queries after four passes, against the recall over discoverable documents and over all relevant documents; naive recall is 100% for every query](docs/figures/public_replay.svg)

Each column is one query after four passes: the default estimate of recall
with its 95% interval, the recall over the documents the formulations can
reach (tick) and the recall over all judged-relevant documents (diamond). The
interval contains the discoverable recall for 20 of 24 queries; the naive
figure is 100% for every query.

<!-- begin: table: bench/public/RESULTS.md#All estimators over random subsets of passes; rows: naive, chapman, chao2, auto -->
| passes | estimator | cases | mean estimated recall | mean error vs discoverable (points) | mean abs. error vs discoverable | covers discoverable | interval above discoverable | mean error vs all (points) | covers all | interval below all |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | naive | 240 | 100% | +38.7 | 38.7 | 0% | 100% | +62.4 | 0% | 0% |
| 2 | chapman | 240 | 82% | +20.4 | 24.7 | 60% | 37% | +44.2 | 19% | 0% |
| 2 | chao2 | 240 | 79% | +17.7 | 23.5 | 63% | 32% | +41.5 | 23% | 0% |
| 2 | auto | 240 | 82% | +20.4 | 24.7 | 60% | 37% | +44.2 | 19% | 0% |
| 3 | naive | 240 | 100% | +28.1 | 28.1 | 1% | 99% | +56.4 | 0% | 0% |
| 3 | chapman | 240 | 89% | +16.7 | 18.9 | 61% | 36% | +45.0 | 10% | 0% |
| 3 | chao2 | 240 | 84% | +12.5 | 17.1 | 72% | 23% | +40.7 | 16% | 0% |
| 3 | auto | 240 | 84% | +12.1 | 15.9 | 84% | 12% | +40.4 | 31% | 0% |
| 4 | naive | 240 | 100% | +21.2 | 21.2 | 1% | 99% | +52.0 | 0% | 0% |
| 4 | chapman | 240 | 92% | +13.6 | 15.1 | 63% | 35% | +44.4 | 2% | 0% |
| 4 | chao2 | 240 | 87% | +7.9 | 12.2 | 82% | 14% | +38.8 | 19% | 0% |
| 4 | auto | 240 | 82% | +3.5 | 13.2 | 83% | 12% | +34.4 | 49% | 0% |
| 6 | naive | 240 | 100% | +12.5 | 12.5 | 3% | 97% | +47.1 | 0% | 0% |
| 6 | chapman | 240 | 96% | +8.3 | 9.2 | 73% | 25% | +42.9 | 0% | 0% |
| 6 | chao2 | 240 | 91% | +3.8 | 8.5 | 85% | 9% | +38.4 | 17% | 0% |
| 6 | auto | 240 | 82% | -5.3 | 12.3 | 74% | 4% | +29.3 | 48% | 0% |
| 8 | naive | 240 | 100% | +8.5 | 8.5 | 10% | 90% | +44.8 | 0% | 0% |
| 8 | chapman | 240 | 98% | +6.0 | 6.8 | 67% | 24% | +42.3 | 1% | 0% |
| 8 | chao2 | 240 | 93% | +1.3 | 7.2 | 80% | 8% | +37.6 | 18% | 0% |
| 8 | auto | 240 | 86% | -5.0 | 9.8 | 69% | 3% | +31.2 | 30% | 0% |
<!-- end -->

* **Against the discoverable reference** the default is within 6 points on
  average from four passes on, and its interval contains the reference in 69%
  to 84% of the cases from three passes on. With two or three passes the
  estimators in the table overstate recall, the default by 20 and 12 points.
* **Against all judged-relevant documents the estimators overstate recall
  by 29 to 45 points** (the naive count by 45 to 62). Eight passes find 91%
  of what the pool of sixteen formulations reaches and 55% of what the judges
  marked relevant: about four in ten relevant documents are not among the top
  100 for any formulation, and nothing computed from these passes can know
  about them. This is the discoverable-universe caveat at its real size for a
  keyword ranker.
* **Intervals that overstate recall against both references** are more
  frequent than in the synthetic replay: 12% of the cases for the default
  with three or four passes, 3% to 4% with six or eight (Chao2: 23%, 14%, 9%,
  8%). Formulations that share half of their terms are positively dependent
  as a group, which no pairwise term describes.
* **A pass that returned everything.** For 2 of the 24 queries one of the
  first four passes returned every relevant document that the four found
  together. The estimate is then the number found, and the interval ends at
  an exact limit that assumes this one pass finds every document with the
  same probability (see Limitations). The default reports 100% with lower
  limits of 88% and 89%, where the discoverable recall is 65% and 94%
  (per-query table in `bench/public/RESULTS.md`).

Stopping rules over the first 8 formulations of each query:

<!-- begin: table: bench/public/RESULTS.md#Stopping rules -->
| rule | fired (of needs) | premature stops | stops below target vs all entities | entities missed by premature stops | cost | cost of running every pass | saved | oracle cost | cost spent after the oracle would have stopped |
|---|---|---|---|---|---|---|---|---|---|
| recall >= 0.8, corrected (basel) | 8 of 24 | 5 | 8 | 16 | 15400 | 19200 | 20% | 12000 | 4500 |
| recall >= 0.8, uncorrected | 15 of 24 | 7 | 15 | 19 | 13200 | 19200 | 31% | 12000 | 2600 |
| cost <= 40 per new entity, point | 24 of 24 | 7 | n/a | 32 | 8300 | 19200 | 57% | 6300 | 2600 |
| cost <= 40 per new entity, confident | 17 of 24 | 0 | n/a | 0 | 15200 | 19200 | 21% | 6300 | 8900 |
<!-- end -->

The recall rule with the sequential correction, which never stopped early on
the synthetic corpus, did so here for 5 of 24 queries, twice its nominal
error probability of 10%, and every one of its 8 stops came at a recall below
the target when counted over all judged-relevant documents. The confident
cost rule made no premature stop and saved 21%; the point version saved 57%
(the oracle 67%) with 7 premature stops. The yield forecast was close on this
collection: 1.6 new documents predicted for the next pass against 1.8
realised, and 94% of the realised numbers inside the 95% prediction interval
(144 cases).

### Simulation study: known universe

<!-- begin: header: bench/sim/RESULTS.md -->
Generated by `missing-mass bench sim --jobs 4` on 2026-12-30 12:59 UTC.
- Hardware: Intel(R) Xeon(R) Processor @ 2.80GHz, 4 logical CPUs, 4 processes
- Software: Python 3.11.18, numpy 2.4.6, scipy 1.17.1, missing-mass 0.1.0 on Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39
- Seed: 20261230; wall time: 486.5 s
<!-- end -->

Closed worlds with a known number of entities: discoverability that is equal,
lognormal or Zipf distributed, independent and correlated passes, two, four
and six passes, 60 replicates per scenario. Error of the recall estimate in
percentage points over the 60 scenarios with at least three passes:

<!-- begin: table: bench/sim/RESULTS.md#Recall error over the whole grid -->
| estimator | mean recall error (points) | recall RMSE (points) | interval coverage | interval overstates recall |
|---|---|---|---|---|
| naive | +48.8 | 48.9 | 0% | 100% |
| chapman | +19.2 | 19.9 | 20% | 80% |
| schnabel | +30.6 | 31.0 | 10% | 90% |
| schumacher-eschmeyer | +28.1 | 28.5 | 45% | 54% |
| chao2 | +19.0 | 19.6 | 15% | 85% |
| jackknife1 | +20.1 | 21.4 | 10% | 82% |
| jackknife2 | +12.6 | 15.4 | 16% | 70% |
| ice | +16.2 | 16.9 | 21% | 78% |
| loglinear-independence | +27.4 | 27.8 | 8% | 92% |
| loglinear-heterogeneity | +4.8 | 10.9 | 62% | 27% |
| loglinear-single | -1.3 | 7.9 | 74% | 10% |
| loglinear-bic | -0.3 | 7.7 | 74% | 11% |
| loglinear | -1.1 | 7.6 | 78% | 7% |
<!-- end -->

`loglinear` is the default; `loglinear-single` reports the single selected
model instead of the average; `loglinear-bic` selects by BIC. Three findings
that the summary row hides (tables in `bench/sim/RESULTS.md`):

* **Equal discoverability:** every estimator except the jackknives is within
  3% of `N`, with a coverage of 92% or more (85% for the single selected
  model). The models buy nothing here and cost precision: relative RMSE of
  `N` 14% for the default against 7% for Chapman.
* **Lognormal discoverability:** Chapman, Schnabel, Chao2, ICE and the
  jackknives underestimate `N` by 18% to 50% (sigma 1 and 1.5) and their
  intervals contain it in 0% to 38% of the replicates. The default is within
  2%, with a coverage of 85% to 89%.
* **Zipf discoverability: nothing works.** The default overestimates `N` by
  49% (coverage 23%); the estimators without a heterogeneity term
  underestimate it by 16% to 43%. A single heterogeneity term cannot describe
  a universe in which a few entities are found by every pass and most by
  almost none.

The same study measures the recall stopping rule on sequences of seven passes
(target 80%, nominal error 5%, 200 sequences per world; section "Sequential
stopping" of [`bench/sim/RESULTS.md`](bench/sim/RESULTS.md)):

* *Independent passes, equal discoverability.* The default estimator stops
  falsely in 0.5% of the sequences without the sequential correction and in
  none with it. The correction costs 0.6 passes on average (6.5 against 5.8;
  an oracle needs 5.0).
* *Correlated passes* (latent correlation 0.3 or 0.6, between consecutive
  pairs of passes or across all of them; four worlds). With the correction
  the default made no false stop in any of them; without it, up to 9.5%. The
  price is a rule that stops late or not at all: with a correlation of 0.6 in
  pairs it stopped within seven passes in 17% of the sequences, where an
  oracle stops after 6.1 passes on average.
* *An estimator that is biased under the dependence.* Chao2 in the same
  worlds stops falsely in 12% and 22% of the sequences with the correction
  (64.5% and 62.5% without). Spreading the error probability over the looks
  does not repair an interval that is centred below `N`.

None of these worlds reproduces the premature stops on the public collection
above, so the simulation understates what real passes can do to the rule. The
study also measures the effect of entity-resolution errors; see Limitations.

## Which estimator to use when

| Situation | Use | Why |
|---|---|---|
| Three to twelve differently formulated passes (the usual case) | `auto` (averaged log-linear models) | The only family here with terms for unequal pass sizes, unequal discoverability and dependent passes; its error is on the side of understating recall |
| Passes that are replicates of one procedure (same query, different random seed), similar sizes | `chao2` or `ice` | Tighter, and their assumption of exchangeable passes holds; read the result as an upper bound on recall |
| Two passes | `chapman` (what `auto` does) | Nothing else is estimable; heterogeneity and dependence cannot be tested and both bias recall upwards. Run a third pass |
| One pass that returns entities several times (many documents per entity) | `chao1` or `ace` | Uses repeat counts inside the pass |
| More than twelve passes | `chao2` (what `auto` does), or merge passes into groups | The pattern table has `2**k` cells |
| Fewer than ten re-found entities in total | none reliably | The relative error is roughly `1 / sqrt(re-found)`, a third or more; `missing-mass diagnose` warns |
| You want all of them side by side | `missing-mass estimate --all` | |

`missing-mass diagnose` tests for heterogeneity and for dependent pairs of
passes and lists the estimators whose assumptions the data contradict.

## Design decisions and trade-offs

The full list, with rejected alternatives, is in [`docs/DESIGN.md`](docs/DESIGN.md);
the formulas and their derivations are in [`docs/THEORY.md`](docs/THEORY.md).
The ones that shape the results:

* **Interval on the unseen count.** Intervals are log-normal on `N - found`,
  so the lower limit is never below what was already found and the interval
  is right-skewed like the sampling distribution.
* **Model averaging, with a guard.** The log-linear default averages the
  models met by a forward search with Akaike weights and adds the disagreement
  between models to the standard error. Models whose own standard error
  exceeds half of their estimate are excluded: they fit the observed cells and
  leave the unseen cell undetermined. In simulation the averaging raises
  coverage from 74% to 78%; it does not bring it to 95%.
* **Conservative entity resolution.** The default merge threshold errs on the
  side of missing merges, which lowers the recall estimate; wrong merges raise
  it. `missing-mass resolve --sensitivity` shows how the estimate moves with
  the threshold.
* **Sequential correction by error spending.** A rule checked after every pass
  gets a decreasing share of its error probability per look. This needs no
  assumption about how successive estimates depend on each other, and costs
  about 0.6 passes in the simulated design. The first look comes after the
  third pass because nothing can be checked with two.
* **numpy and scipy only.** The Poisson regression behind the log-linear
  models is implemented in the package and tested against direct likelihood
  maximisation with scipy.

## Limitations

* **Discoverable universe.** The estimate cannot see entities that no pass of
  the kind you ran can return. In the synthetic replay the two references
  differ by 8 points of recall on average with four passes, and by more than
  30 points for single needs; on the public collection they differ by 31
  points on average. Different kinds of pass (other query attributes, other
  sources, another ranker) are the only way to widen the universe.
* **Correlated passes.** Positive dependence between passes inflates overlap
  and recall. The default has pair terms for it and loses accuracy as
  dependence grows (bias of `N` -7% at a latent correlation of 0.6 in the
  simulation, coverage 82%); estimators without such terms are hit harder
  (Chao2: -41%). In the simulated stopping study the default with the
  sequential correction made no false stop under correlated passes and
  stopped late or not at all. That does not carry over to real passes: on the
  public collection the same rule stopped early for 5 of 24 queries, and no
  simulated world reproduces it, so the cause is not established.
* **A pass that returned everything.** When one pass contains everything the
  passes found together, they show no entity that this pass misses: the
  estimate equals the number found, and Chapman and the log-linear models
  compute a variance of zero. The interval then ends at the largest universe
  from which a random draw the size of that pass would still contain
  everything the other passes found (3 entities that all reappear among 30
  are compatible with 100). That limit assumes equal discoverability inside
  the containing pass and is too low when the other passes found the easy
  entities, as for the first of the two queries above.
* **Entity-resolution errors.** A missed merge turns one re-found entity into
  two singletons. In the simulation, 7% surplus entities from missed merges
  raise the bias of `N` from 6% to 43%; at the default threshold the surplus
  is 0.1% and the bias stays at 7%. In the replay, resolution errors lower the
  recall estimate of the default by 5 to 7 points on average.
* **Small samples.** With 200 entities and four passes the relative RMSE of
  `N` is 19% to 54% for the default, depending on the shape of
  discoverability. Intervals are wide and should be read.
* **Heavy tails.** See the Zipf result above: with a few very prominent
  entities and a long tail the default overestimates `N` by half.
* **Coverage.** The 95% intervals of the default cover in 78% of simulated
  cases over the 60 scenarios with at least three passes. Treat them as a
  lower bound on the uncertainty.
* **Forecast.** Reliable for about as many future passes as were made, under
  exchangeable passes; see the replay check above.
* **Speed.** The pattern table doubles with every pass and the model search
  of the default slows down accordingly; beyond ten passes it takes many
  seconds, and bootstrap intervals multiply that.

## Using your own runs

One JSON Lines file per pass, one record per returned entity:

```json
{"name": "Northwind Robotics", "url": "https://northwind-robotics.example"}
{"name": "Juniper Software GmbH", "location": "Berlin"}
```

Optional fields are `id` (a stable identifier, if you have one), `location`,
`count` (how often the pass returned the entity) and, on a line of its own,
`{"run_cost": 2.5}`. One file with a `run` field on every record works too.
The full specification, including how malformed records are reported, is in
[`docs/SCHEMA.md`](docs/SCHEMA.md).

```bash
missing-mass estimate monday.jsonl tuesday.jsonl wednesday.jsonl
missing-mass diagnose monday.jsonl tuesday.jsonl wednesday.jsonl
missing-mass report monday.jsonl tuesday.jsonl wednesday.jsonl -o week.html
```

Saved results of an entity-discovery API in the FindAll response shape
(candidates with name, URL and match status) are read with
`--adapter findall`; `missing_mass.io.fetch_findall_result` downloads one
result and reads its key from the environment. No test, example or benchmark
needs network access.

From Python:

```python
from missing_mass import estimate, forecast, should_stop

# Identifiers that are already canonical: one collection per pass.
runs = [
    ["acme", "globex", "initech", "hooli", "umbrella", "stark"],
    ["acme", "globex", "wonka", "hooli", "tyrell", "cyberdyne"],
    ["acme", "initech", "wonka", "soylent", "hooli", "wayne"],
]
result = estimate(runs)
print(f"N = {result.n_hat:.1f}, recall = {result.recall:.0%}")
low, high = result.recall_ci
print(f"95% interval for recall: {low:.0%} to {high:.0%}")
print(f"expected new entities in the next pass: {forecast(runs).expected_new[0]:.1f}")
print(should_stop(runs, rule="recall", target_recall=0.9).message)
```

For records that need entity resolution, `missing_mass.io.load_runs` and
`missing_mass.resolution.resolve` produce the capture history that all three
functions accept; `examples/demo.py` shows the chain. A matrix of counts (one
row per entity, one column per pass) goes in through
`CaptureHistory.from_matrix(matrix)`. A bare numpy array is refused, because
it could equally hold one row of entity keys per pass and the two readings
give different answers.

Three rules matter more than the choice of estimator:

1. Include every pass that was run, also those that returned nothing.
2. Keep passes blind to each other. A pass that excludes what an earlier pass
   found has no overlap by construction.
3. Vary how a pass looks (wording, attributes, sources), not only when it is
   run. Identical passes overlap completely and make the universe look
   exhausted.

## Roadmap

Not done yet:

* more replicates per scenario of the simulation grid (60 now), and a
  simulated world that reproduces the premature stops of the recall rule on
  the public collection
* a faster model search for ten or more passes

## Development

```bash
ruff check . && ruff format --check .
mypy --strict src
pytest
missing-mass bench all --smoke
```

Continuous integration runs these on Python 3.11, 3.12 and 3.13 and the tests
once more against the lowest supported numpy and scipy.
`tools/release_check.sh` repeats all of it, and the quickstart above, from a
fresh clone. The property tests draw the same cases on every run;
`tools/property_sweep.sh` runs them with random cases over 300 seeds. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CHANGELOG.md`](CHANGELOG.md).

## License

MIT, see [`LICENSE`](LICENSE).
