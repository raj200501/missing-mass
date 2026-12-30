# Design decisions

This file records the engineering and statistical decisions behind
`missing-mass`, in the order they were taken, with the alternative that was
rejected and the reason. When a choice was a judgement call the conservative
option was taken and is marked as such. Numbers quoted here come from the
committed benchmark results (`bench/sim/RESULTS.md`, `bench/replay/RESULTS.md`)
unless the text says otherwise.

## 1. Data model

**One matrix.** Every estimator consumes a `CaptureHistory`: an integer matrix
with one row per resolved entity and one column per run, in execution order.
Cell `(i, t)` is how many times run `t` returned entity `i`. The incidence
matrix, the frequency-of-frequencies counts `Q_j` (found by exactly `j` runs)
and `f_j` (returned exactly `j` times in total), the sequential mark and
recapture counts and the `2**k` capture-pattern table are all derived from it.
Alternative rejected: separate containers for incidence and abundance data;
they would have to be kept in step by every caller.

**Duplicates inside a run** are one detection for the incidence statistics and
add to the abundance count. This keeps incidence estimators insensitive to a
run that repeats itself, and still lets the abundance-form estimators (Chao1,
ACE) use the repeats as information when there is only one run.

**Unobserved entities do not exist in the matrix.** A row of zeros is rejected;
the count of unseen entities is the thing being estimated.

**Run order matters and is preserved.** Schnabel, Schumacher-Eschmeyer, the
yield forecast and the stopping rules read the runs as a sequence.

**Limits on counts.** A cell holds a 64-bit integer and the sum of all cells
must stay below `2**62`; a matrix beyond that is refused with an error instead
of wrapping around silently (a row whose sum overflowed used to be dropped as
"all zero"). The frequency table `f_j` is exact up to `j = 1000` and pools
every larger total in one last cell. No estimator reads a frequency beyond
that (ACE limits its cutoff to the same value), and the table then needs a
thousand cells however large the largest count is; indexing it by the largest
total needed memory proportional to that total. Alternative rejected:
arbitrary-precision counts, which would cost every estimator its vectorised
arithmetic for inputs that carry no extra information.

## 2. Estimators

**One result type.** Every estimator returns an `Estimate` holding the point
estimate of `N`, a standard error, an interval and the derived recall figures.

**Interval on the unseen count, not on N.** The default interval treats the
unseen count `f0 = N_hat - D` as log-normal: `[D + f0/C, D + f0*C]` with
`C = exp(z sqrt(log(1 + var/f0**2)))`. The lower limit can never fall below
the number of entities already seen, and the interval is right-skewed like the
sampling distribution. Alternative rejected: the symmetric Wald interval, whose
lower limit regularly falls below `D` and whose upper limit is too short.
Schnabel uses the exact Poisson interval for the recapture total and
Schumacher-Eschmeyer the t interval of its regression, as in their original
derivations.

**One variance device for frequency-count estimators.** Chao1, Chao2, both
jackknives, ACE, ICE and the coverage estimate get their variance from the
delta method under the multinomial covariance of the frequency counts
(`Var(f_i) = f_i (1 - f_i/N)`, `Cov(f_i, f_j) = -f_i f_j / N`). For classic
Chao and for the jackknife this reproduces the published closed forms exactly
(tested); for ACE and ICE the gradient is taken numerically at the cells that
hold entities. Alternative rejected: transcribing one closed-form variance per
estimator from the literature, which is error-prone and gives inconsistent
approximations.

**Bias-corrected Chao by default.** `f1 (f1 - 1) / (2 (f2 + 1))` is defined
when no entity was found twice and has smaller bias in small samples. When
`f2 = 0` the upper confidence limit is reported as unbounded: with no entity
seen twice nothing in the data limits `N` from above.

**ICE and ACE follow the formulas of the SPADE reference implementation**
(coverage with the second-order Chao-Jost correction for ICE, `n (n - 1)` in
the denominator of the CV term). When the estimated coverage of the rare group
is zero the estimator is undefined; the bias-corrected Chao bound is returned
and the result says so.

**Chapman with more than two runs pools them** into two samples (first
`ceil(k/2)` runs against the rest). It is kept as the "plain Chapman" baseline.
Alternative rejected: using only the first two runs, which throws data away.

**Degenerate inputs return flagged results where a number exists and raise
`InsufficientDataError` where none does.** Zero overlap gives a finite point
estimate for the bias-corrected formulas, an unbounded upper limit and a
warning; total overlap gives `N_hat = D` and a warning that identical runs and
an exhausted universe cannot be told apart; one run without repeats, or no
entities, raises. Non-finite numbers serialise as JSON `null`.

**A run that returned every entity found gets an exact upper limit.** When one
run contains everything the runs found together, the runs show no entity that
this run misses, and the usual formulas turn that into certainty. Chapman's
variance has the factor `n1 - m`, which is zero. A log-linear model with a main
effect for that run fits a detection probability of 1 for it, whatever its
other terms: raising the coefficient of the run and lowering the intercept by
the same amount leaves the cells the run is part of unchanged and shrinks all
others, which hold no count, so the likelihood increases all the way to an
unseen cell of zero. The estimate is `D` with a standard error of 0. The data
do not carry that: three entities from one run that all reappear among the
thirty of a second run are compatible with a universe of a hundred. The defect
was found on the public replay (section 11), where the default reported a
recall of 100% with an interval of zero width for two queries.

The upper limit is replaced by an exact one. If the containing run is a random
draw of `D` entities out of `N`, made independently of the other runs, it
contains all `m` entities that the other runs found with probability
`C(N - m, D - m) / C(N, D)`. The limit is the largest `N` for which this is at
least `(1 - level) / 2`: the hypergeometric test of `N` against smaller values,
inverted at its largest outcome. `D = 15, m = 13` gives 17; `D = 30, m = 3`
gives 100; five entities in every run give 7; fifty in every run give 50. The
limit applies to every estimator (for Chapman to its two pooled samples), it
only ever widens an interval, it is recorded as `details.containment_limit`
with a warning, and the interval method reads `exact` when the limit is the
reported upper limit. Decisions inside this:

- *The other runs enter as one set.* The alternative, the product over the
  runs of the probability that each is contained, treats all runs as
  independent of each other and tightens with every run that agrees. Runs that
  agree completely are more often copies of each other than evidence of an
  exhausted universe, so the pooled form was chosen. Its price: the limit does
  not tighten when several independent runs agree.
- *No model is fitted at the boundary.* Every fit ends there with a diverging
  coefficient. Before this change the result depended on which fits passed the
  convergence check, and the reported standard error was 0 in every case.
- *The profile-likelihood interval is not the replacement.* For the
  independence model it ends at 33.8 for `D = 30, m = 3`, a third of the exact
  limit (asserted in `tests/test_containment.py`).
- *What it does not repair.* The limit assumes that the containing run finds
  every entity with the same probability. Under unequal discoverability the
  entities the other runs found are the easy ones, the containing run
  recaptures them more readily than it would find a random entity, and the
  limit is too low. It replaces a claim of certainty by the weakest claim the
  equal-discoverability reading supports, nothing more.
- *Measured effect.* The three benchmark reports were regenerated with the
  limit in place. The simulation results are identical. The tables of the
  synthetic replay are identical; in its data file the mean interval width of
  Chapman, the independence model and the default with two passes and of
  Chapman with three and six passes grew by at most 0.4 points of recall. On
  the public collection the two zero-width intervals became 88% to 100% and
  89% to 100% (discoverable recall 65% and 94%), the default's interval
  contains the discoverable figure for 20 of the 24 queries of the headline
  table instead of 19, and with two passes it does so in 60% of the cases
  instead of 56%. The number of premature stops of the recall rule did not
  change (5 of 24).

**Recall interval.** Recall is `D / N`. `D` is observed, so the event
`L <= N <= U` is the event `D/U <= D/N <= D/L`: the recall interval is the
image of the interval for `N` and has exactly its coverage. No delta-method
step is needed and none is used.

**What recall is relative to.** Every recall figure is relative to the
discoverable universe of the runs: entities that a pass of this kind can
return. Entities no pass can reach are invisible to every estimator. The
statement is attached to CLI output and JSON (`recall_note`).

## 3. Bootstrap

Bootstrap replicates resample entities from the estimated population:
`round(N_hat)` draws with replacement from the `D` observed entities plus
`N_hat - D` unseen ones; draws on unseen entities are discarded. The number of
distinct entities then varies between replicates as it does under repeated
sampling. Alternative rejected: resampling the observed rows only, which holds
the amount of unseen mass fixed and gives intervals that are too narrow. The
whole estimator is rerun on each replicate, model selection included.

Interval limits are order statistics of the replicate estimates, rounded
outwards (the lower limit down, the upper limit up), not interpolated
quantiles. Rounding outwards is the conservative direction, and it keeps the
limits defined when some replicates have no finite estimate (a replicate
without any re-found entity estimates an unbounded universe): the upper limit
is then reported as unbounded when more than `alpha/2` of the replicates are,
where interpolation between a finite and an infinite value is undefined. A
replicate on which the estimator fails is counted and reported, not dropped
silently.

At the boundary of section 2 (a run that returned every entity found) the
estimate is `D`, no replicate can contain an unseen entity and every replicate
estimates its own number of entities: the percentile interval has zero width
for the same reason as the analytic one. The bootstrap result therefore keeps
the exact limit of that section as its upper limit.

## 4. Log-linear models

**Model family.** The table of capture patterns (`2**k - 1` observed cells) is
fitted by Poisson regression with a log link. Every model has an intercept and
a main effect per run, so runs may have any sizes. Two kinds of interaction
terms can be added:

* a *heterogeneity* term, one column equal to `C(j, 2)` for a pattern with `j`
  detections (the number of pairs of runs that both found the entity). One
  coefficient serves all pairs. Given the main effects this is the column
  `j**2 / 2` of the quasi-symmetry model of Darroch, Fienberg, Glonek and
  Junker (1993): it describes entities that differ in discoverability in the
  same way for every run;
* a *pair* term `x_a x_b` for two specific runs, which describes dependence
  between those two runs only (two formulations that share most of their
  words, say).

The estimate is `N_hat = D + exp(b0)`, the fitted count of the cell that no
run reached, with variance `mu0 + mu0**2 Var(b0)`.

**Own Poisson regression.** `missing_mass.glm` implements Fisher scoring with
a QR decomposition of the column-scaled weighted design, step halving and an
explicit rank check that raises instead of returning an arbitrary solution.
The tests compare coefficients and covariance with a direct maximisation of
the likelihood by `scipy.optimize` on random problems. Alternative rejected: a
dependency on statsmodels; the runtime requirement is numpy and scipy only,
and a Poisson regression is a small amount of linear algebra.

**Which terms: a forward search.** The search starts at the independence
model and at each step fits every model with one more term, keeping the one
with the lowest AIC if it improves on the current model. At most eight terms
are added in automatic mode. Alternative rejected: fitting all subsets of
terms, which is `2**(1 + k(k-1)/2)` models (65,536 for six runs, more than
500 million for eight).

**AIC, not BIC.** With BIC the search stops earlier and keeps the independence
model more often; when discoverability is unequal that model overstates recall.
The simulation study has both rows (`loglinear` and `loglinear-bic`). Over its
grid the BIC variant has the same error (RMSE of recall 7.7 against 7.6
points) but lower interval coverage (74% against 78%) and more intervals that
overstate recall (11% against 7%); under mild heterogeneity (lognormal 0.5,
independent passes) it underestimates `N` by 6% with a coverage of 70% against
86%. BIC is available as `criterion="bic"`; its sample size is the number of
observed entities, not the number of cells.

**Identifiability guard (judgement call).** A model with many interaction
terms can fit the observed cells well and leave the unseen cell undetermined:
the overlaps are explained by dependence alone and the fitted `N` runs away,
together with its standard error. On one replay table of four passes and 109
entities a model with four pair terms has a lower AIC than the model the
guarded search selects, and estimates more than 700 entities with a standard
error of more than 700 (the table is in `tests/test_loglinear.py`). A
candidate is
therefore eligible only if its standard error is at most half of its own
estimate of `N` (and `mu0 <= 1e4 D`, a backstop). The independence model is
exempt, so there is always a model to report.

Two alternatives were tried and rejected. A cap on the standard error of
`log(mu0)` (the relative error of the unseen count) rejects good models when
recall is close to 100%: an unseen count of half an entity has a large
relative error although `N` is known to within one entity. No guard at all
lets single estimates of `N` come out several times too large on the replay.
The constant 0.5 was compared with 0.25, 0.35, 0.7 and 1 in a side experiment
(not part of the committed benchmarks) on a simulation grid of 48 scenarios
and on the replay with true identities. In simulation the mean absolute error
of recall was 5.9 to 6.0 points for 0.5, 0.7 and 1, 6.3 for 0.35 and 6.9 for
0.25, with interval coverage of 84%, 84%, 84%, 83% and 79%. On the replay
smaller constants reduced the largest errors. 0.5 is the smallest constant
that cost nothing in simulation. Because that comparison used the replay
itself, the replay figures of the default estimator are not out-of-sample
with respect to this one constant.

**Ties are broken by the estimates, never by run order.** Two different models
can have exactly the same criterion on a small table with repeated counts.
The candidate with the larger `N_hat` (the lower recall) is taken, then the
larger standard error. The estimate is then invariant under permutation of the
runs, which the property tests check for every estimator.

**Model averaging by default.** Reporting the single selected model ignores
that the data rarely single out one model, and the interval of the selected
model is too narrow as a result. `loglinear(model="auto")` therefore reports
the Akaike-weighted average over the eligible models that the search fitted
(the neighbours of every model on the search path): `w_m` proportional to
`exp(-(AIC_m - AIC_min) / 2)`, `N_hat = sum w_m N_m`, and the unconditional
standard error `sum w_m sqrt(se_m**2 + (N_m - N_hat)**2)` of Buckland, Burnham
and Augustin (1997), which adds the disagreement between models to the
sampling error of each. The simulation study reports the single selected model
as `loglinear-single` next to the default: averaging raises interval coverage
over the grid from 74% to 78%, lowers the share of intervals that overstate
recall from 10% to 7% and leaves the error unchanged (RMSE of recall 7.6
against 7.9 points). The gain is modest and the coverage is still below the
nominal 95%. `average=False` gives the single model; the profile-likelihood
interval belongs to one model and switches averaging off.

**Intervals.** The default is the log-normal interval on the unseen count
(section 2) with the standard error above. `interval="profile"` inverts the
likelihood-ratio test of the multinomial likelihood in `N` for the selected
model; it needs no standard error and is the better choice for very small
tables, at the cost of ignoring model uncertainty.

## 5. Default estimator

`method="auto"` uses

* Chao1 for a single run with repeated detections,
* Chapman for two runs,
* the averaged log-linear estimate for three to twelve runs,
* Chao2 beyond twelve runs (the pattern table has `2**k` cells and the search
  would fit thousands of models).

**Why the log-linear family.** It is the only family here that models unequal
run sizes, unequal discoverability and dependence between specific runs at the
same time, and the only one whose interval can widen when the data cannot tell
these apart. The frequency-count estimators (Chao2, ICE, jackknife) treat runs
as exchangeable replicates. Chao2 is a lower bound on `N` under unequal
discoverability, so the recall it reports is biased upwards, and its interval
is centred on the bound, not on `N`.

**Evidence, and where it is mixed.** In the simulation study, where the
universe is unambiguous, the default has the smallest error of all estimators
over the grid (mean error of recall -1.1 points, RMSE 7.6, interval coverage
78%), while Chao2 overstates recall by 19 points on average with a coverage of
15%, and ICE and Chapman are similar (first table of `bench/sim/RESULTS.md`).
Two things are wrong with the default even there. Its coverage is below the
nominal 95%. And under Zipf-distributed discoverability no estimator works:
the log-linear models overestimate `N` by about half (coverage 23%) and the
others underestimate it by 16% to 43%. On the retrieval replay the picture
depends on the
reference. With true identities and four or more passes, the default is
within one point of the full-ground-truth figure on average and Chao2
overstates it by 9 to 13 points; against the entities that the finite pool of
formulations reaches, Chao2 is within about four points and the default
understates recall by 8 to 10 points. The quantity being
estimated lies between the two references, so neither estimator is refuted,
but the default is clearly not uniformly better. It is kept because the
direction of its error is the cheaper one for a tool whose purpose is to say
how much is still missing: understated recall costs extra passes, overstated
recall ends a search that is not finished. Chao2 and ICE remain one option
away (`--method chao2`) and `estimate --all` prints every estimator side by
side.

**Two runs.** With two runs the three observed cells are fitted exactly by the
independence model; any dependence or heterogeneity is confounded with `N` and
cannot be tested. Chapman is reported with a warning that says so.

## 6. Entity resolution

**Deterministic rules, not a trained matcher.** Records are linked by exact
keys from a list of normalisers (caller id, registered domain, normalised name
with location, normalised name) and then by fuzzy comparison of names:
normalised Levenshtein similarity at or above a threshold, within blocks.
Every link made or refused is in a merge log with the rule that caused it, so
any merge can be explained in one line (`missing-mass resolve --explain`).
Alternative rejected: probabilistic record linkage or embedding similarity;
both need training data or a model, and neither can explain a merge without
reference to it.

**Order independence.** Records are reduced to signatures and sorted by
content before any link is made; links are processed in a fixed order
(strongest normaliser first, then decreasing similarity, ties
lexicographically). The result does not depend on the order of records or
runs, and the links at one threshold are a subset of the links at any lower
threshold.

**Vetoes.** Two clusters with different caller ids, or with registered domains
and none in common, are never merged by a weaker rule.

**Threshold 0.90 (conservative).** Resolution errors bias the estimate in
opposite directions: a missed merge leaves two singletons where there was one
recaptured entity, which raises `N_hat` and lowers recall; a wrong merge
removes an entity and adds a recapture, which raises recall. The default
errs on the side of missing merges. `resolve --sensitivity` reruns the
estimate over a range of thresholds so that the dependence of the estimate on
this choice is visible, and both benchmarks measure it: the simulation study
has a block with noisy names, and the replay reports every result with
resolved and with true identities.

## 7. Diagnostics

**Tests, not thresholds on descriptive statistics.** Heterogeneity is tested
by the likelihood-ratio test of the heterogeneity term against the
independence model. Dependence between two runs is tested by adding their pair
term to a baseline (the heterogeneity model when the heterogeneity test is
significant, otherwise the independence model), with Holm adjustment over the
pairs. Descriptive measures (overlap, Jaccard, containment, the pairwise
Chapman estimate) are reported next to the tests but do not decide anything.

**Assumption report.** For every estimator the report states whether it
applies to the input and which of its assumptions the tests contradict:
equal discoverability for Chapman, Schnabel, Schumacher-Eschmeyer and the
independence model; independent runs for all estimators without pair terms;
exchangeable runs of similar size for the frequency-count estimators.

**Run design.** A separate list of findings covers what no estimator can
repair: runs with no overlap, runs contained in other runs, one run that
dominates, too few recaptures. The guidance text on making passes usefully
different is fixed and printed with every report.

## 8. Yield forecast

**A bracket, and a point forecast inside it.** With `T_j = Q_j / C(k, j)` the
expected number of new entities in the next run lies between the one-node
Gauss quadrature value `T_1**2 / (T_1 + T_2)` and the Good-Turing value
`T_1 = Q_1 / k`; both bounds hold in expectation for any distribution of
discoverability when passes are exchangeable. The default forecast is the
small-sample form of the lower bound. Its marginal yields decay geometrically
and add up to the bias-corrected Chao2 estimate of the unseen count, so
forecast and population estimate agree by construction. `method="plugin"`
makes the forecast consistent with any other estimator's unseen count.

**The raw Good-Toulmin series is not used.** Its coefficients `1 / C(k, j)`
grow again for `j > k/2`, so the high-order terms are driven by the few
entities that nearly every run returns. The partial sums are exposed for
inspection only.

**Valid range.** The point forecast is reported for horizons up to the number
of runs made, flagged as an extrapolation up to twice that number and refused
beyond unless explicitly allowed. The forecast assumes that future passes are
as different from past ones as the past ones were from each other.

**Prediction interval.** The number of new entities actually returned is
modelled as negative binomial with the forecast as mean and the predictive
variance `u + Var(u_hat)`.

## 9. Stopping rules

**Recall rule.** Stop after run `t` when the one-sided lower confidence bound
for recall at level `1 - delta_t` reaches the target. **Cost rule.** Stop when
the cost of the next run divided by its expected number of new entities
exceeds a budget; the confident version divides by an upper confidence limit
of the expected yield (the exact Poisson limit of the Good-Turing bound) so
that neither noise nor heterogeneity can trigger an early stop.

**Sequential correction: error spending with a union bound.** A rule that is
checked after every run has several chances to stop on a fluke. Look `t`
receives the share `delta_t = delta * 6 / (pi**2 t**2)` of the total error
probability (the shares add up to `delta` over any number of looks), and the
probability of stopping at some look whose true recall is below the target is
at most the sum of the shares. The bound needs no assumption about the
dependence between looks. A fixed number of looks can use equal shares
(`schedule="bonferroni"`); `schedule="none"` switches the correction off and
is there for comparison. Alternatives rejected: group-sequential boundaries
(they need the joint distribution of the estimates at successive looks, which
is not available for these estimators) and no correction.

**The guarantee is conditional on the interval.** The bound holds when the
upper limit for `N` at each look has its nominal one-sided coverage. The
simulation study measures the realised false-stop rate with and without the
correction (section "Sequential stopping" of `bench/sim/RESULTS.md`, target
80%, nominal error 5%). With an interval that covers (equal discoverability,
default estimator) the uncorrected rule stops falsely in 0.5% of the
replicates and the corrected one in none, at a price of 0.6 runs on average
(6.5 against 5.8 runs; an oracle needs 5.0). With an interval that does not
cover (Chao2 under lognormal discoverability) the uncorrected rule stops
falsely in 43% of the replicates and equal shares still in 10.5%; the default
schedule gets to 1% only by almost never stopping. No schedule repairs an
interval that is centred below `N`.

**Correlated passes in the stopping study.** The block also has four worlds
with a latent correlation between passes: 0.6 between consecutive pairs, 0.3
and 0.6 across all seven passes, and 0.6 across all passes on top of
lognormal discoverability. With the default estimator the corrected rule
made no false stop in any of them (200 sequences each) and the uncorrected
rule 1.5% (pairs) and 9.5% (0.3 across all passes, above the nominal 5%).
The corrected rule pays for it by not stopping: under pairwise correlation it
stopped within seven passes in 17% of the sequences while an oracle stops
after 6.1 passes on average. Chao2, which has no term for dependence, stops
falsely in 62.5% and 64.5% of the sequences without the correction and still
in 22% and 12% with it. Two things follow. The correction is worth its price
only together with an estimator whose interval holds up under the dependence
at hand. And the simulated worlds are kinder than real passes: the replay on
the public collection has premature stops of the corrected default rule (5 of
24 queries) that none of these worlds reproduces. That gap is listed in the
README under Roadmap rather than explained away.

**A look at the boundary uses the exact limit.** When a run returned every
entity found so far, the bound of the recall rule is `D` over the exact limit
of section 2 at the level of that look. Three identical runs of five entities
give a bound of 5/7 at the first look and do not reach a target of 0.8; three
identical runs of sixty entities give a bound of 1 and do. Before this limit
existed both stopped with a bound of 1.

**First look after three runs (judgement call).** With two runs the only
estimate is Chapman's and its assumptions cannot be checked from the data. On
the example runs in `examples/runs`, a rule with a target of 60% that looks
after two runs stops there, with a lower bound for recall of 69% when the true
recall is 36%. The
default therefore starts looking after the third run (`min_runs=3`); a first
look after two runs is available by setting `min_runs=2`. The simulation study
reports the false-stop rate of both and finds no difference in its design
(independent passes, target 80%: the Chapman bound after two runs stays below
the target), so this decision rests on the argument and on the example, not on
the simulation.

## 10. Input and adapters

**Two layouts, detected per file.** One file per run (records without a `run`
field; the file stem is the run id) or one file with a `run` field on every
record. Runs that returned nothing must be present, because leaving them out
biases the estimate upwards; an empty file or a metadata record declares one.

**Malformed records are skipped and reported, not fatal.** `load_runs`
returns the runs together with every issue (file, line, reason); the CLI
prints the count and the first issues. `--strict` turns any issue into an
error. Alternative rejected: failing on the first bad line, which makes a
million-line export unusable because of one truncated record.

**FindAll adapter.** `adapter="findall"` reads the result object of the
Parallel FindAll API as documented (run status, candidates with name, URL and
match status). Only matched candidates become records by default. The
`candidate_id` is deliberately not used as the identity: it is generated per
run, so the same company has a different id in every run and no overlap would
ever be observed. The fixtures under `tests/fixtures` are written to the
documented response shape; they are not recordings of live calls. The live
adapter (`fetch_findall_result`) reads its key from the environment, uses the
standard library only and is not exercised by the tests, the demo or the
benchmarks.

## 11. Benchmarks

**Simulation study.** Closed worlds with known `N` from
`missing_mass.simulate`: discoverability that is equal, lognormal or Zipf
distributed; dependence between passes through a Gaussian copula with exact
marginals; two, four and six runs (seven in the stopping block, which has
worlds with independent passes, with correlation between consecutive pairs of
passes and with correlation across all passes); noisy names for the
resolution block. Every estimator is scored on bias, RMSE, interval
coverage and on how often the whole interval overstates recall.

**Retrieval replay.** A seeded corpus of fictional companies, a BM25
implementation in the package and several query formulations per information
need, each formulation being one pass. Two decisions shape how its results
must be read:

* *Two references.* The recall over "entities that passes of this kind can
  return" is not observable even here. It lies between found/pool (entities
  that any formulation in the finite pool returns; an upper bound on recall)
  and found/all (every relevant entity; a lower bound). Both are reported, and
  every interval is scored against both.
* *Two identity variants.* Results are computed with the identities that
  entity resolution produces (what a user gets) and with true identities
  (which isolates the error of the estimators). The difference is the cost of
  resolution errors.

**Stopping rules are scored against an oracle** that knows the true recall or
the true yield of the next pass: cost saved against always running every
pass, cost wasted against the oracle, and the number of stops that came too
early.

**A second replay on a public test collection.** The offline corpus is
synthetic, so its ground truth is exact but its documents are written by a
generator. `missing-mass bench public` repeats the replay on CISI (1,460
abstracts from information science, 76 queries with human relevance
judgements), where neither the documents nor the judgements were made for
this package. The decisions:

* *Which collection.* It has to be reachable without an account, small enough
  to download in seconds and to index with the BM25 of this package, and
  judged per query with enough relevant documents to estimate anything. CISI
  qualifies (a 775 kB archive, a median of 32 relevant documents per judged
  query). Larger entity-centred collections were looked at and rejected for
  this purpose: they are distributed as files of about a gigabyte in formats
  that need more than numpy to read.
* *The collection is not committed.* Its redistribution terms are not stated
  where it is published, so the command downloads it on demand, verifies a
  pinned SHA-256 before writing anything, and extracts only the three files
  it reads under fixed names. The committed results refer to queries by
  number and contain no text of the collection. The test suite uses a small
  invented collection in the same format and never touches the network.
* *What a pass is.* The collection has one wording per query. A formulation
  is a random half of the query's content terms (stop words and terms that
  occur in no document removed), and no two formulations of a query are the
  same set of terms. This is a mechanical stand-in for rephrasing: each
  formulation mentions some aspects of the need and omits others. It is not
  a model of how a person rewrites a query, and formulations that share half
  of their terms on average are correlated passes by construction, which is
  the situation the estimators have to cope with in practice.
* *Verification by judgement.* A pass evaluates its top 100 documents and
  returns the ones judged relevant; the judgement plays the role of the
  match-condition check of an entity-discovery system. Cost is counted as in
  the synthetic replay: documents evaluated.
* *Which queries.* Judged queries with at least 30 relevant documents and at
  least 8 content terms: fewer relevant documents leave too little to
  estimate, fewer terms do not allow sixteen distinct formulations that
  differ enough. Both thresholds were fixed before the estimators were run on
  the collection, and the counts of queries they exclude are reported.
* *Identity is exact.* A document is an entity and is identified by its
  number, so this replay measures the estimators without entity-resolution
  errors, like the "true identities" variant of the synthetic replay.
* *Incomplete judgements.* As in every pooled test collection, a document
  nobody judged counts as not relevant. This affects the "all" reference
  (the true number of relevant documents is at least the judged number) and
  not what the estimators see.

**Fixed seeds, one random stream per task.** Every study derives all random
streams from one seed, so the committed results are reproducible bit for bit
on the same versions of numpy and scipy. In the simulation study every
scenario, the resolution block and every row of the sequential block has a
stream of its own (`SeedSequence([seed, task])`), which makes the tasks
independent of the order in which they run. `missing-mass bench sim --jobs N`
spreads them over `N` worker processes. The results are identical for any
`N`: a test asserts it on the smoke configuration, and the full study with
four processes reproduced the committed single-process results exactly while
its wall time fell from 1024 s to 349 s on the four-core machine of the
committed run (the committed study has since gained worlds in its stopping
block and takes 487 s with four processes). An earlier version of this decision rejected parallel
execution on the grounds that the order in which workers consume random
numbers would depend on the number of cores; that holds for a shared stream
and does not arise with one stream per task. Workers are started with the
`spawn` method on every platform, so that they share no state with the
calling process and no process with running threads is forked (Python 3.12
warns about that, and the default differs between platforms). The two
replays run in one process.

**Smoke mode.** `missing-mass bench all --smoke` runs a reduced version of
both studies in a few seconds and writes nothing unless an output directory is
given. Continuous integration runs it; the committed results come from the
full run.

## 12. Process decisions

* The repository is public from the first push: no generated data larger than
  a few hundred kilobytes, no credentials, no scratch files.
* Runtime dependencies are numpy and scipy only.
* Benchmark engines live inside the package (`missing_mass.bench`) so that
  `missing-mass bench` works from an installed wheel; the committed results
  live under `bench/sim` and `bench/replay`.
* The package exports the functions `estimate`, `forecast`, `should_stop` and
  `diagnose`. The module that implements the forecast is called
  `missing_mass.forecasting` so that importing it cannot shadow the function
  `missing_mass.forecast`.
* Example data come from the simulator (`missing-mass simulate`), so the true
  recall of the example runs is known and stored next to them.
* Numerical warnings are errors in the test suite, and so is any warning
  attributed to this package. A division by zero or an overflow that numpy
  only warns about produces a NaN or an infinity somewhere downstream, and
  the place to find out is the test that triggers it. Deprecation warnings
  that third-party libraries raise in each other stay warnings: they are not
  ours to fix, and they differ between the library versions that continuous
  integration installs.
* Degenerate inputs have defined results. Every command is run in the tests
  on empty runs, a single run, no overlap, complete overlap, repeats inside a
  run, malformed records and extreme counts and costs, and must either print
  a result without NaN or exit with status 2 and a one-line message. An
  estimate that does not exist (no overlap at all) is reported as unbounded,
  with a recall interval that starts at zero, not as an error: "the data do
  not bound the universe" is a result.
* No command writes over its input. `report -o` and `resolve --output` take
  input files and an output file on the same command line; a mistyped output
  path that names one of the inputs (directly, by another spelling or through
  a link) is refused before anything is read or written. Found by trying it:
  the report replaced the first run file with HTML.
* Run positions are normalised before they are compared. `select_runs`,
  `prefix` and `pool` take positions of runs; a negative position counts from
  the end, as in indexing. The check for a run named twice used to compare the
  positions as given, so `pool([[0, -k]])` passed it and added the first run
  to itself: counts doubled, cost doubled, no error. Positions are now mapped
  to `0..k-1` first; a fractional position is refused instead of truncated, a
  boolean is refused instead of read as 0 or 1 (a mask is not a list of
  positions), and a pool without runs is refused instead of becoming an empty
  run with an empty name. Found by probing the method with the inputs a
  caller could plausibly pass.
* An array is not guessed at. `estimate(matrix)` with a 200 by 4 numpy count
  matrix used to return a result: the rows were read as 200 runs, each
  returning the entity keys 0 and 1, and the estimate was 2 entities, both
  found (interval 2 to 9). A two-dimensional array can equally be one row of
  entity keys per run, so neither reading is taken: the entry points raise and name both spellings,
  `CaptureHistory.from_matrix(array)` and `array.tolist()`. A list of arrays
  (one array of keys per run) is unambiguous and accepted.
* A stopping rule that cannot fail must not hide a mistake. At every look
  the rule treats an estimator that cannot be computed as "continue", which
  is right for data that are too thin and wrong for a misspelt estimator
  name: `should_stop(runs, target_recall=0.8, method="chao")` returned
  "continue" at every look, for ever. The name is now checked before the
  first look.
* A history built through the Python API obeys the rules of one read from
  files. Costs are finite non-negative numbers in both (the constructor used
  to accept an infinite cost, which turns every cost per new entity into
  infinity or `nan`), and a count matrix may have any integer type: an
  unsigned 64-bit matrix was refused as "too large" whatever it held, because
  the conversion to signed integers was attempted with a cast that numpy
  never allows for that type.
* `simulate` does not leave two worlds in one directory. It replaces the
  files it writes, so repeating a command is harmless; but three runs
  followed by two into the same directory left `run3.jsonl` of the first
  world beside the two new runs and a `truth.json` that describes only the
  second, and `estimate dir/run*.jsonl` then read all three as one set. A
  directory that holds a run file the command would not replace is refused
  before anything is written.
* A reader that stops early is not bad input. `missing-mass resolve ...
  --sensitivity | head -3` printed "Broken pipe" and exited with status 2,
  the status for input that cannot be used. The entry point now flushes
  standard output itself, so that the closed pipe is noticed there and not
  when the interpreter exits, says nothing and returns 141, which is what a
  shell reports for any command that stopped because nobody was reading.
* Input of which nothing can be used is an error, not an empty result.
  Per-run files read with `--layout long`, or with `--adapter findall`, have
  every record skipped as malformed. The commands then went on with nothing:
  `estimate` said "no runs were given", `diagnose` "nothing to diagnose", and
  `stop` and `resolve` printed a result for zero runs with status 0. When no
  record was accepted and at least one was skipped, every command now stops
  with status 2 and names the first problem with its file and line, and the
  two options that decide how the files are read. Empty runs with nothing
  malformed remain a valid input.
* `simulate` refuses a world it cannot draw. The world is held in memory,
  about 200 bytes per entity and run, and `--entities 100000000` ended with
  the process killed by the operating system, which reports nothing about
  the cause. `--entities` times `--runs` is limited to 10,000,000 (about
  2 GB); the message names both options.
* Text output is folded at 88 characters. A code block on a repository page
  does not wrap, so the long lines of `estimate`, `stop` and `forecast` shown
  in the README were cut off there, the sentence about the discoverable
  universe among them. The commands now break such lines at spaces and
  indent the continuation; the table of `stop` lost a few blanks. JSON output
  is unchanged.
* Property tests are reproducible, and swept on purpose. Hypothesis drew new
  random cases on every run, so a first run on another machine could fail on
  a case that no check of this repository had seen. An ordinary run now
  draws the same cases every time for a given Python and hypothesis version
  (`tests/conftest.py`), and `tools/property_sweep.sh` runs the property
  tests with random cases once per seed. The sweep over seeds 1 to 300 that
  preceded this change, 36 property tests for each seed, found no
  counterexample, so there was none to pin.
* Errors of the operating system are shown as the path and the reason. An
  output that could not be written came out as Python formats it,
  `[Errno 2] No such file or directory: '...'`. `report -o` and
  `bench --output-dir` now say `<path>: cannot be written (<reason>)`, as
  `resolve --output` did, and any other such error is shown as path and
  reason without the error number.
* The number of bootstrap replicates is limited on the command line.
  `--bootstrap 1000000000` fits the estimator a billion times and does not
  finish; a count above 100,000 is refused with the name of the option. The
  Python API keeps no upper limit.
* Errors about option values use the words of the command line. The library
  checks its arguments, but its messages name them as a Python caller wrote
  them: `rule 'recall' needs target_recall in (0, 1], got None` for a missing
  `--target-recall`, `n_entities must be non-negative` for `--entities -5`.
  The command checks every numeric option against its range first and names
  the option; the one remaining library hint, `allow_long_horizon=True`, is
  translated.
* Option values are checked where a slip is likely. `--threshold` is a
  similarity between 0 and 1; the Python API reads a larger value as "no
  fuzzy merging", but on the command line `--threshold 90` is far more likely
  to be 0.90 mistyped than a request to merge nothing, so it is refused and
  `--no-fuzzy` is the way to switch fuzzy matching off. `--bootstrap` takes 0
  or at least 20 replicates and says so in terms of the option.
* Every measured number in the README sits in a block that
  `tools/sync_readme.py` copies from command output or from the committed
  benchmark reports, and a test fails when a block is stale. Sentences that
  interpret the tables quote numbers by hand and are checked against the
  tables when the benchmarks are regenerated; the tables are the reference.

## 13. HTML report

**One static file, no script.** `missing-mass report` writes a single HTML
document with an inline style sheet and an inline SVG. It has no JavaScript
and refers to no font, image or library, so it opens from disk or from a mail
attachment, can be archived next to the runs, and nothing in it contacts a
server. Alternatives rejected: a plotting library (a new dependency for one
picture) and a page that loads a charting script (needs the network when the
report is read).

**What the picture shows.** One point per run at the number of distinct
entities found so far, in the order in which the runs were given. The
estimate is a dashed reference line and its interval a neutral band, so that
the distance between the curve and the line is the estimated number of
entities still missing. The forecast continues the curve with open points at
the expected totals of the next runs: by default as many runs as were made
and at most three, which stays inside the range in which the forecast is
reliable (section 8).

**Vertical axis.** From zero to the first whole tick above the largest
plotted value. The upper limit of the interval counts as a plotted value when
it is at most twice the largest of the others (found, forecast, estimate). A
wider or unbounded interval would press the curve into the bottom of the
plot, so the band is then cut at the top and the note under the chart gives
the limit in numbers.

**Values without a script.** Every run has an invisible target as wide as
its column; pointing at it, or reaching it with the tab key, shows a
crosshair and the numbers of that run through CSS alone. The same numbers
are in the table under the chart, so no value exists only in the picture, and
the report prints without the hover layer.

**Colour.** One colour for the data (found and forecast), neutral ink for
the estimate and its band, text in text colours only, and a light and a dark
palette that follow the reader's system setting. The page was rendered in a
browser in both modes for the example runs, for a run that returned
everything (estimate equal to the count), for two runs without overlap
(unbounded interval) and for a sequence of thirty runs. The tests parse the
SVG and check that every point sits at the height the scale implies, that
all coordinates are finite and inside the view box, and that text taken from
the input is escaped.
