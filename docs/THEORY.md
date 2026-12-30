# Theory

The statistics behind `missing-mass`, with the formulas as they are
implemented. Decisions and rejected alternatives are in
[`DESIGN.md`](DESIGN.md); measured behaviour is in
[`../bench/sim/RESULTS.md`](../bench/sim/RESULTS.md),
[`../bench/replay/RESULTS.md`](../bench/replay/RESULTS.md) and
[`../bench/public/RESULTS.md`](../bench/public/RESULTS.md). Every formula
below names the function that computes it.

## 1. Setting and notation

A search need has a fixed set of `N` entities that passes of a given kind can
return: the *discoverable universe*. `k` passes (runs) are made. After entity
resolution the data are a table of which run returned which entity
(`CaptureHistory`).

| Symbol | Meaning |
|--------|---------|
| `N` | number of discoverable entities (unknown) |
| `k` | number of runs |
| `D` | number of distinct entities found by at least one run |
| `n_t` | number of distinct entities in run `t` |
| `m_t` | entities of run `t` that an earlier run had found (recaptures) |
| `M_t` | distinct entities found before run `t` (marked) |
| `Q_j` | entities found by exactly `j` of the `k` runs; `Q_0 = N - D` is unseen |
| `f_j` | entities returned exactly `j` times in total, repeats inside a run included |
| `U` | `sum_j j Q_j`, the number of (entity, run) detections |
| `y_h` | entities with capture pattern `h`, a subset of the runs |
| `p_it` | probability that run `t` returns entity `i` |

Recall is `D / N`. `D` is observed, so an estimate `N_hat` gives the recall
estimate `D / N_hat`, and an interval `[N_low, N_high]` for `N` gives the
interval `[D / N_high, D / N_low]` for recall with exactly the same coverage:
the two events are the same event. No further approximation enters between
`N` and recall.

The population is *closed*: `N` does not change between runs. Everything
below is conditional on the kind of pass. An entity that no pass of this kind
can return has `p_it = 0` for every `t`, contributes to no count and is
outside `N`; no method based on the overlap of the runs can detect it.

## 2. Two runs

### Lincoln-Petersen and Chapman

Let the first run mark `n_1` entities and let the second run return `n_2`
entities of which `m` are marked. If the second run is a simple random sample
of the universe, `m` is hypergeometric and `m / n_2` estimates the marked
share `n_1 / N`, which gives the Lincoln-Petersen estimate
`n_1 n_2 / m`. It is infinite when `m = 0` and biased upwards for small `m`.
Chapman's version (`estimators.chapman`)

```
N_hat = (n_1 + 1)(n_2 + 1) / (m + 1) - 1
Var   = (n_1 + 1)(n_2 + 1)(n_1 - m)(n_2 - m) / ((m + 1)^2 (m + 2))
```

is exactly unbiased under the hypergeometric model when `n_1 + n_2 >= N` and
nearly so otherwise; the variance estimator is Seber's.

### What breaks it

Write `p_i1`, `p_i2` for the detection probabilities of entity `i` and assume
only that the two runs detect a given entity independently. Then

```
E[n_1] = sum_i p_i1 = N a,   E[n_2] = N b,   E[m] = sum_i p_i1 p_i2 = N (a b + c)
```

with `a`, `b` the mean detection probabilities and `c` the covariance of
`p_i1` and `p_i2` *across entities*. The estimate converges to

```
N a b / (a b + c) = N / (1 + c / (a b)).
```

If entities that are easy for one run are easy for the other (`c > 0`) the
estimate is too low and recall is overstated. This is the usual case for
retrieval: a prominent entity is prominent for every formulation. The same
happens when the runs are positively dependent for a given entity (a shared
index, shared query terms). Two runs carry three counts and the model has
three parameters, so neither failure can be detected from two runs. That is
why the default rule uses Chapman only when nothing else is available and why
the stopping rules take their first look after the third run.

With more than two runs `chapman` pools the first `ceil(k / 2)` runs against
the rest and applies the same formulas.

## 3. Several runs, equal discoverability

`estimators.schnabel` treats each run after the first as a recapture sample
of everything found before it:

```
N_hat = sum_t n_t M_t / (sum_t m_t + 1).
```

The total number of recaptures `R = sum_t m_t` is treated as Poisson: the
interval is the exact Poisson interval for `R` mapped through
`N = sum_t n_t M_t / R`, and `se = N_hat / sqrt(R + 1)`.

`estimators.schumacher_eschmeyer` regresses the recapture fraction
`m_t / n_t` on `M_t` through the origin with weights `n_t`; the slope
estimates `1 / N`:

```
N_hat = sum_t n_t M_t^2 / sum_t m_t M_t
s2    = (sum_t m_t^2 / n_t - (sum_t m_t M_t)^2 / sum_t n_t M_t^2) / (s - 2)
se(1 / N_hat) = sqrt(s2 / sum_t n_t M_t^2)
```

with `s` the number of non-empty runs. The interval for `1 / N` uses
Student's t with `s - 2` degrees of freedom and is inverted. Its variance
comes from the scatter of the recapture fractions around the line, so it
widens when the runs do not behave like repeated samples of one universe.

Both assume what Chapman assumes and depend on the order of the runs through
`M_t`.

## 4. Frequency counts: unequal discoverability

Now let entity `i` be returned by every run independently with its own
probability `p_i`. The runs are replicates, and the counts `Q_j` are
sufficient. Their expectations are

```
E[Q_j] = C(k, j) sum_i p_i^j (1 - p_i)^(k - j).
```

### Chao's lower bound

By the Cauchy-Schwarz inequality,

```
(sum_i p_i (1 - p_i)^(k-1))^2 <= (sum_i (1 - p_i)^k) (sum_i p_i^2 (1 - p_i)^(k-2)),
```

that is `(E[Q_1] / k)^2 <= E[Q_0] E[Q_2] / C(k, 2)`, or

```
E[Q_0] >= ((k - 1) / k) E[Q_1]^2 / (2 E[Q_2]),
```

with equality exactly when all `p_i` are equal. Replacing expectations by
counts gives Chao2; `estimators.chao2` uses the bias-corrected form

```
N_hat = D + ((k - 1) / k) Q_1 (Q_1 - 1) / (2 (Q_2 + 1)),
```

which is defined for `Q_2 = 0`. The estimate is a *lower bound in
expectation* whatever the distribution of the `p_i`: unbiased when the rarely
found entities are equally discoverable, too low otherwise, and pushed
further down by positive dependence between runs. `estimators.chao1` is the
same bound on the abundance counts `f_j` with `(n - 1) / n` in place of
`(k - 1) / k`, `n` being the number of detections. It needs repeats; with
`estimators.ace` it is the only estimator that works on a single run.

### Jackknife

`estimators.jackknife` removes the leading terms of the bias of `D` as an
estimate of `N`:

```
order 1:  N_hat = D + ((k - 1) / k) Q_1
order 2:  N_hat = D + ((2k - 3) / k) Q_1 - ((k - 2)^2 / (k (k - 1))) Q_2
```

Both are linear in the counts, `N_hat = sum_j a_j Q_j`, with
`Var = sum_j a_j^2 Q_j - N_hat`. They are not bounds: too high when coverage
is high and too low when it is low.

### Sample coverage, ACE and ICE

The Good-Turing *sample coverage* is the share of detection probability that
belongs to entities already found, `C = sum_{i found} p_i / sum_i p_i`. Its
complement, the *missing mass*, is the chance that the next detection is a
new entity. Coverage is not recall: it weights entities by how easy they are
to find, so it exceeds recall whenever discoverability is unequal.
`estimators.sample_coverage` estimates it by

```
C_hat = 1 - (Q_1 / U) (k - 1) Q_1 / ((k - 1) Q_1 + 2 Q_2).
```

With equal discoverability `N = D / C`. `estimators.ice` corrects that for
the coefficient of variation of the `p_i` among the infrequently found
entities (those found by at most ten runs, `D_inf` entities with `U_inf`
detections):

```
cv^2  = max(D_inf / C * k / (k - 1) * sum_j j (j - 1) Q_j / (U_inf (U_inf - 1)) - 1, 0)
N_hat = D_frequent + D_inf / C + (Q_1 / C) cv^2.
```

`estimators.ace` is the abundance form. When the estimated coverage of the
rare entities is zero both are undefined and the bias-corrected Chao bound is
returned with a note.

### Variance of the frequency-count estimators

The vector `(Q_0, Q_1, ..., Q_k)` is multinomial with total `N`, so
`Var(Q_j) = Q_j (1 - Q_j / N)` and `Cov(Q_j, Q_l) = -Q_j Q_l / N`. For an
estimator `g(Q)` with gradient `g_j` the delta method gives
(`core.multinomial_delta_variance`)

```
Var(g) = sum_j g_j^2 Q_j - (sum_j g_j Q_j)^2 / N,
```

with `N` replaced by its estimate. Chao, the jackknives and the coverage
estimators all use it; the gradient of ACE and ICE is taken numerically.

## 5. Log-linear models

The `k` runs cross-classify the entities into `2^k` capture patterns; the
pattern "found by no run" is the one cell that is not observed.
`loglinear.fit_loglinear` models the `2^k - 1` observable counts as
independent Poisson variables with

```
log mu_h = b_0 + sum_t b_t x_ht + (interaction terms),     x_ht = 1 if run t is in pattern h.
```

Every indicator of the unseen cell is zero, so its expected count is
`mu_0 = exp(b_0)` and

```
N_hat = D + exp(b_0),        Var(N_hat) = mu_0 + mu_0^2 Var(b_0).
```

The first variance term is the Poisson variation of the unseen count itself,
the second the uncertainty of its mean. Fitting the Poisson model to the
observable cells is the conditional maximum-likelihood method for the
incomplete multinomial table.

**Terms.** Main effects for every run are always present; alone they are the
independence model (independent runs, equal discoverability within a run,
unequal run sizes allowed). For two runs this model is saturated and
reproduces Lincoln-Petersen. The *heterogeneity* term is one column equal to
`C(j, 2)` for a pattern with `j` runs: a single pairwise interaction shared
by all pairs, the log-linear form of a model in which entities have normally
distributed discoverability effects. A *pair* term `x_ha x_hb` describes two
runs that resemble each other more than the rest. Interaction terms need
three runs, and the sum of all pair columns equals the heterogeneity column,
so rank-deficient combinations are rejected.

**The untestable assumption.** Every model sets the highest-order interaction
it leaves out to zero. That statement is about the unseen cell and cannot be
checked from the observed ones. Two models can fit the observed cells equally
well and disagree about `mu_0`.

**Fitting.** `glm.fit_poisson` is Fisher scoring, which for the canonical log
link is Newton's method: each step is the weighted least-squares regression
of `z = eta + (y - mu) / mu` on the design with weights `mu`. The estimate is
finite unless a direction exists along which the fitted means of the empty
cells shrink without changing the others; then the coefficients diverge, the
fitted means still converge, and the fit is reported as not converged. The
implementation is compared with a direct maximisation of the likelihood by
scipy in `tests/test_glm.py`.

**Choosing terms.** `loglinear.select_model` searches forward from the
independence model, adding the term that lowers `AIC = -2 l + 2 p` most
(`BIC = -2 l + p log D` on request). A candidate is eligible only if its
design has full rank, a residual degree of freedom remains, the fit
converged, `mu_0 <= 10^4 D`, and its standard error is at most half of its
estimate. The last two rules are identifiability guards: with enough
interaction terms a model explains every overlap by dependence and leaves the
unseen cell undetermined, which shows as a standard error of the size of the
estimate.

**Averaging.** A single selected model ignores that several models fit about
equally well. The default (`loglinear.average_models`) weights the models met
on the search path by

```
w_m   = exp(-d_m / 2) / sum_j exp(-d_j / 2),      d_m = AIC_m - min AIC,
N_hat = sum_m w_m N_m,
se    = sum_m w_m sqrt(se_m^2 + (N_m - N_hat)^2).
```

The second term under the root is the disagreement between models.

## 6. Intervals

**Log-normal interval on the unseen count** (`core.log_interval`). The
sampling distribution of every estimator here is right-skewed and bounded
below by `D`. The unseen count `f_0 = N_hat - D` is treated as log-normal:

```
[D + f_0 / C,  D + f_0 C],      C = exp(z sqrt(log(1 + Var / f_0^2))).
```

The lower limit cannot fall below what was found.

**Profile likelihood** (`loglinear.profile_interval`). For a trial `N` the
count `N - D` is placed in the unseen cell and the model is refitted to the
complete table; with `p_h = mu_h / N` the multinomial log-likelihood is

```
l(N) = lgamma(N + 1) - lgamma(N - D + 1) + (N - D) log p_0 + sum_h y_h log p_h,
```

and the interval is `{N : 2 (l_max - l(N)) <= chi2(level, 1)}`. It needs no
standard error and is defined for a single model.

**Bootstrap** (`api.bootstrap_estimate`). A replicate draws `round(N_hat)`
entities with replacement from the `D` observed entities and `N_hat - D`
unseen ones and keeps the observed ones, so the number of distinct entities
varies as under repeated sampling. The whole estimator, model search
included, is rerun on each replicate. The limits are order statistics rounded
outwards.

**A run that returned every entity found** (`core.containment_upper_limit`).
If one run contains everything the runs found together, every method above
that has a parameter for that run estimates its detection probability as 1,
`N_hat = D`, and the variance formulas give 0. For a log-linear model:
raising the coefficient of that run and lowering the intercept by the same
amount leaves the cells that contain the run unchanged and shrinks all
others, which are empty, so the likelihood increases all the way to
`mu_0 = 0`. The data do not support a zero-width interval, and an exact one
replaces it. Let the other runs have found `m` of the `D` entities. If the
containing run is a simple random draw of `D` out of `N`, independent of the
other runs, the number of those `m` entities it contains is hypergeometric,
and it contains all of them with probability

```
P(N) = C(N - m, D - m) / C(N, D) = prod_{i < m} (D - i) / (N - i).
```

`P` decreases in `N`. The upper limit is the largest `N` with
`P(N) >= alpha = (1 - level) / 2`: the test of `N` against smaller values,
inverted at its largest possible outcome. For `m = 1` it is `D / alpha`
rounded down; for `m = D` it is the largest `N` with `C(N, D) <= 1 / alpha`.
Three entities that all reappear among thirty give 100; fifty entities found
by every run give 50. The other runs
enter only through the set they found, so nothing is assumed about how they
depend on each other. The assumption that remains, equal discoverability
inside the containing run, is the one of section 2 and fails in the same
direction: the limit is too low when the other runs found the easy entities.

## 7. Yield forecast

`forecasting.forecast_yield` predicts how many new entities the next runs
return, for runs exchangeable with the past ones. With
`T_j = E[Q_j] / C(k, j) = sum_i p_i^j (1 - p_i)^(k - j)` and
`x_i = p_i / (1 - p_i)`, the `T_j` are moments of the positive measure
`mu = sum_i p_i (1 - p_i)^(k - 1) delta(x_i)`: `T_{j+1} = integral x^j dmu`.
The expected number of entities that the `s`-th future run returns for the
first time is

```
u_s = sum_i p_i (1 - p_i)^(k + s - 1) = integral (1 + x)^(-s) dmu.
```

- *Good-Turing upper bound.* `u_1 <= T_1 = Q_1 / k` in expectation: the first
  partial sum of the alternating Good-Toulmin series
  `u_1 = T_1 - T_2 + T_3 - ...`, whose odd partial sums are upper bounds and
  even partial sums lower bounds.
- *Lower bound and point forecast.* Replacing `mu` by one point mass `T_1` at
  `x* = T_2 / T_1` reproduces `T_1` and `T_2`; `(1 + x)^(-s)` is convex, so by
  Jensen's inequality `u_s >= T_1 rho^s` with `rho = T_1 / (T_1 + T_2)`, with
  equality when all `p_i` are equal. The marginal yields decay geometrically
  and add up to `T_1^2 / T_2`, the Chao2 estimate of the unseen count: the
  forecast and the lower-bound estimator are the same approximation. The
  implemented form uses the bias-corrected counts,
  `u_s = (Q_1 / k) rho^s` with
  `rho = (k - 1)(Q_1 - 1) / ((k - 1)(Q_1 - 1) + 2 (Q_2 + 1))`.
- *Plug-in.* Given an unseen count `f_0` from any estimator,
  `u_s = f_0 q (1 - q)^(s - 1)` with `q = Q_1 / (k f_0 + Q_1)`, which lies
  between the two bounds and never forecasts more than `f_0` in total.

The cost per expected new entity is the cost of the next run divided by
`u_1`.

## 8. Stopping rules and the sequential correction

A rule that is evaluated after every run has several chances to stop on a
fluke. `stopping.evaluate_stopping` gives look `t` the share

```
delta_t = delta * 6 / (pi^2 t^2),        sum_t delta_t = delta,
```

of the total error probability `delta`.

**Recall rule.** Stop at look `t` when `D_t / N_upper(t) >= r`, where
`N_upper(t)` is the upper limit of the two-sided interval at level
`1 - 2 delta_t`. Suppose the rule stops at a look whose true recall
`D_t / N` is below the target `r`. Then `D_t / N_upper(t) >= r > D_t / N`,
so `N_upper(t) < N`: the upper limit of that look missed. Hence

```
P(stop at some look with true recall below r) <= sum_t P(N_upper(t) < N) <= sum_t delta_t = delta,
```

provided each upper limit has its nominal one-sided coverage. The union bound
needs no assumption about the dependence between looks, which share data,
and is conservative for the same reason. True recall never decreases as runs
are added, so a stop that was justified stays justified.

The proviso is the whole content of the guarantee. An interval that is
centred below `N` (any lower-bound estimator under unequal discoverability,
any estimator under dependence it has no term for) misses with probability
far above `delta_t`, and no schedule repairs that. The simulation study and
both replays report the realised false-stop rates.

**Cost rule.** Stop when `cost_next / u_1 > budget`. The confident version
divides by an upper confidence limit of the expected yield built on the
Good-Turing bound, `u_upper = G(Q_1, delta_t) / k`, where
`G(q, d) = chi2.ppf(1 - d, 2 (q + 1)) / 2` is the exact Poisson upper limit
for the mean of `Q_1`. `E[Q_1] / k` bounds the expected yield from above
under any heterogeneity, and `Q_1` is a sum of independent indicators, no
more dispersed than a Poisson variable with the same mean, so both
heterogeneity and noise err on the side of continuing.

## 9. Entity resolution enters before the statistics

Every count above is a count of resolved entities. A missed merge turns one
entity found twice into two entities found once: `Q_2` loses one and `Q_1`
gains two, which raises every estimate of the unseen count (in Chao's bound
`Q_1` enters squared). A wrong merge does the opposite. The estimators have
no term for this error; `missing-mass resolve --sensitivity` shows how the
estimate moves with the merge threshold, and the simulation study measures
the effect.

## 10. References

Titles are omitted; the entries identify the source of each formula.

- Buckland, Burnham and Augustin (1997), Biometrics 53, 603-618: model
  averaging with Akaike weights and the unconditional standard error.
- Burnham and Overton (1978), Biometrika 65, 625-633: jackknife estimators.
- Chao (1984), Scandinavian Journal of Statistics 11, 265-270: the lower
  bound in abundance form.
- Chao (1987), Biometrics 43, 783-791: the lower bound in incidence form and
  the log-normal interval.
- Chao and Lee (1992), Journal of the American Statistical Association 87,
  210-217: the abundance-based coverage estimator.
- Chapman (1951), University of California Publications in Statistics 1,
  131-160: the bias-corrected two-sample estimator.
- Cormack (1989), Biometrics 45, 395-413: log-linear models for capture
  histories.
- Darroch, Fienberg, Glonek and Junker (1993), Journal of the American
  Statistical Association 88, 1137-1148: the heterogeneity term.
- Fienberg (1972), Biometrika 59, 591-603: the incomplete `2^k` table.
- Good (1953), Biometrika 40, 237-264: sample coverage.
- Good and Toulmin (1956), Biometrika 43, 45-63: the series for the yield of
  a further sample.
- Lee and Chao (1994), Biometrics 50, 88-97: the incidence-based coverage
  estimator.
- Schnabel (1938), American Mathematical Monthly 45, 348-352.
- Schumacher and Eschmeyer (1943), Journal of the Tennessee Academy of
  Science 18, 228-249.
- Seber (1982), the standard monograph on estimating the size of a closed
  population from recaptures, second edition: the variance of Chapman's
  estimator and the general theory.
