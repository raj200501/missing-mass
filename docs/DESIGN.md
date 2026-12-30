# Design decisions

This file records the engineering and statistical decisions behind
`missing-mass`, in the order they were taken, with the alternative that was
rejected and the reason. When a choice was a judgement call the conservative
option was taken and is marked as such.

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

**Recall interval.** Recall is `D / N`. `D` is observed, so the event
`L <= N <= U` is the event `D/U <= D/N <= D/L`: the recall interval is the
image of the interval for `N` and has exactly its coverage. No delta-method
step is needed and none is used.

**What recall is relative to.** Every recall figure is relative to the
discoverable universe of the runs: entities that a pass of this kind can
return. Entities no pass can reach are invisible to every estimator. The
statement is attached to CLI output and JSON (`recall_note`).

## 3. Default estimator

`method="auto"` uses Chapman for two runs (nothing else is estimable without
further assumptions) and the bias-corrected Chao2 lower bound for three or
more. A lower bound is the conservative default until the simulation study has
measured the alternatives; the default will be revisited with those results.

## 4. Bootstrap

Bootstrap replicates resample entities from the estimated population:
`round(N_hat)` draws with replacement from the `D` observed entities plus
`N_hat - D` unseen ones; draws on unseen entities are discarded. The number of
distinct entities then varies between replicates as it does under repeated
sampling. Alternative rejected: resampling the observed rows only, which holds
the amount of unseen mass fixed and gives intervals that are too narrow. The
whole estimator is rerun on each replicate, model selection included.

## 5. Process decisions

* The repository is public from the first push: no generated data larger than
  a few hundred kilobytes, no credentials, no scratch files.
* Runtime dependencies are numpy and scipy only.
* Benchmark engines live inside the package (`missing_mass.bench`) so that
  `missing-mass bench` works from an installed wheel; the study definitions and
  the committed results live under `bench/sim` and `bench/replay`.
* Benchmarks run in a single process. Results are deterministic for a given
  seed and do not depend on the number of cores.
