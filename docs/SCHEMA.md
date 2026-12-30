# Data schema

This document specifies the data formats of `missing-mass`.

## Input

The input is a set of **runs**. A run is one pass of a retrieval system (one
query, one crawl, one call to a discovery API) and consists of the entities it
returned and, optionally, what it cost. The estimators work from the overlap
between runs, so two things matter more than anything else on the input side:

1. **Every run that was executed must be present, including runs that returned
   nothing.** Leaving out empty or unproductive runs makes the remaining runs
   look more productive than the system is and biases the estimated total
   upwards.
2. **The same entity must be recognisable in different runs.** Either supply a
   stable `id`, or supply a `name` and/or `url` and let entity resolution decide
   which records are the same entity.

Input is read by `missing_mass.io.load_runs`, which returns the runs together
with a list of everything it had to skip.

### File format

All files are [JSON Lines](https://jsonlines.org): UTF-8 text, one JSON object
per line. Blank lines are ignored. A leading byte order mark and Windows line
endings are accepted. Lines are separated by line feeds only.

Two layouts are supported.

#### Per-run layout

One file per run. Every line is an entity record. The **run id is the file
stem** (`batch-07.jsonl` gives run `batch-07`) and the **run order is the order
in which the files are passed** to `load_runs`.

`monday.jsonl`

```json
{"name": "Northwind Robotics", "url": "https://northwind-robotics.example", "location": "Austin, TX"}
{"name": "Bluebird Logistics", "url": "bluebird-logistics.example", "count": 3}
{"run_cost": 1.5}
```

`tuesday.jsonl`

```json
{"name": "Northwind Robotics Inc.", "url": "www.northwind-robotics.example"}
{"name": "Juniper Books", "url": "juniper-books.example"}
```

```python
from missing_mass.io import load_runs

result = load_runs(["monday.jsonl", "tuesday.jsonl"])
```

Two per-run files with the same stem are rejected, because they would silently
be merged into one run. For the same reason a per-run file is rejected when its
stem is also a run id of a long-layout file given in the same call.

#### Long layout

One record per run and entity; every record has a `run` field. Several files
are read as if they were concatenated in the order given. The **run order is
the order in which each run id first appears**; the records of one run do not
have to be contiguous.

```json
{"run": "monday", "run_cost": 1.5}
{"run": "monday", "name": "Northwind Robotics", "url": "https://northwind-robotics.example"}
{"run": "tuesday", "name": "Juniper Books", "url": "juniper-books.example"}
{"run": "monday", "name": "Bluebird Logistics", "url": "bluebird-logistics.example", "count": 3}
{"run": "wednesday", "run_cost": 1.0}
```

Here `wednesday` is a run that cost 1.0 and returned nothing.

#### Choosing the layout

`load_runs(..., layout=...)` accepts `"auto"` (default), `"per-run"` and
`"long"`.

| `layout`    | Behaviour |
|-------------|-----------|
| `"auto"`    | Each file is classified by its first JSON object: if it has a non-null `run` field the file is long, otherwise per-run. Every later object in that file must be of the same kind; **a file that mixes the two raises `InputError`**. A file without any JSON object is an empty per-run file. Different files may use different layouts. |
| `"per-run"` | The run id is always the file stem. A `run` field is ignored like any unknown field. |
| `"long"`    | A record without a usable `run` field is skipped and reported. A file without records declares no run. |

### Entity records

All fields are optional, but **at least one of `id`, `name` and `url` (or
`domain`) must be present and non-empty**.

| Field      | Type              | Meaning |
|------------|-------------------|---------|
| `id`       | string or integer | Stable identifier supplied by the caller. Integers are converted to strings (`42` and `"42"` are the same id). Use it only if the same entity has the same `id` in every run. |
| `name`     | string            | Display name of the entity. |
| `url`      | string            | Web address or bare host of the entity. Passed on unchanged; normalisation is done by entity resolution. |
| `domain`   | string            | Alternative to `url`; read only when `url` is absent or empty. |
| `location` | string            | Free-text location, used to tell apart entities that share a name. Never sufficient as an identifier on its own. |
| `count`    | positive integer  | How many times the run returned this entity (for example the number of retrieved documents that mention it). Default 1. An integral float such as `3.0` is accepted. The largest accepted value is `2**63 - 1`. |
| `run`      | string or integer | Run id. Required on every record in the long layout; integers are converted to strings. |
| `run_cost` | number >= 0       | Cost of the run this record belongs to; see below. |

Text values are stripped of surrounding whitespace; a string that is empty
after stripping is treated as absent, and so is `null`. **Unknown fields are
ignored.** A run may list the same entity on several lines; the records are
kept in file order and combined by entity resolution.

### Run metadata records and cost

A **run metadata record** is an object that has a `run_cost` field and no
entity field (`id`, `name`, `url`, `domain`, `location`, `count`). It does two
things:

* it states the cost of the run, and
* it declares that the run took place, even if no entity record follows.

In the long layout it must also carry `run`. In the per-run layout it applies
to the file it is in. It may appear anywhere in the file.

```json
{"run": "wednesday", "run_cost": 1.0}
```

Cost semantics:

* `run_cost` is the cost of the **whole run**, not of one record, in any unit
  the caller chooses (currency, API credits, seconds). The unit must be the
  same for all runs. Costs are never summed over the lines of a run.
* It must be a finite number that is not negative. `0` is a valid cost.
* `run_cost` may instead be written on entity records. If the same run states
  two different values, the **first value wins** and the conflict is reported
  as an issue (no record is dropped). Repeating the same value is fine.
* `"run_cost": null` states nothing about the cost. On a metadata record it
  still declares the run, which is how an empty run of unknown cost is written.
* A run without any `run_cost` has cost `None` (unknown). Cost-based outputs
  need the cost of every run.

### Empty runs

A run that returned nothing is data and has to be recorded:

* per-run layout: an **empty file** (or a file holding only a metadata record);
* long layout: a **run metadata record** for that run, for example
  `{"run": "wednesday", "run_cost": null}`.

### Run order

| Layout  | Order of runs |
|---------|---------------|
| per-run | Order of the `paths` argument. |
| long    | Order of first appearance of each run id, across files in the order of the `paths` argument. |

Run order matters for sequential outputs such as discovery curves and stopping
rules; give the runs in the order in which they were executed.

### Malformed records

By default a malformed line is **skipped and reported**; loading continues.
`LoadResult.issues` holds one `Issue(path, line, message)` per problem, with the
file path and the 1-based line number. A line is skipped when

* it is not valid UTF-8 or not valid JSON,
* it is not a JSON object,
* it has no usable identifier (none of `id`, `name`, `url`/`domain`),
* `id`, `name`, `url`, `domain` or `location` has the wrong type,
* `count` is not a positive integer, or is larger than `2**63 - 1` (counts are
  stored as 64-bit integers; in addition the counts of all records together
  must stay below `2**62`, otherwise the command exits with an error),
* `run_cost` is not a finite non-negative number,
* `run` is missing or unusable in a file read with `layout="long"`.

`LoadResult.n_records` is the number of entity records accepted and
`LoadResult.n_skipped` the number of lines dropped. A conflicting `run_cost` is
reported as an issue without dropping the line.

A run is created by its first accepted line. If every line of a run is
malformed, the run is therefore absent in the long layout, and present but
empty in the per-run layout (the file itself declares the run). Both distort
the estimates, so a non-empty `issues` list should be read before the results
are used.

With `strict=True` the first problem of any kind raises
`InputError("path:line: message")`.

Independently of `strict`, `InputError` is raised for input that cannot be used
at all: a missing or unreadable file, a file that mixes the two layouts, two
per-run files with the same stem, a per-run file whose stem repeats a
long-layout run id, or an unknown option value. `InputError`
derives from `missing_mass.core.MissingMassError`.

### Reading other field names: `field_map`

`field_map` maps the schema's field names to the names used in the files. Keys
are schema names (`id`, `name`, `url`, `domain`, `location`, `count`, `run`,
`run_cost`); values are the input names. Fields that are not mapped keep their
schema name. A mapped schema name is no longer read under its original name.

```json
{"pass": 1, "company_name": "Harbor Foods", "website": "harbor-foods.example", "crunch_id": "x-9"}
```

```python
result = load_runs(
    ["export.jsonl"],
    field_map={"name": "company_name", "url": "website", "id": "crunch_id", "run": "pass"},
)
```

Issue messages use the mapped names. `field_map` applies to the generic adapter
only.

### Runs from identifiers already in memory

`runs_from_keys(runs, run_ids=None, costs=None)` builds runs from collections
of canonical identifiers without going through files. Each distinct key of a
run becomes a record with that `id`; a key that occurs `m` times in a run gets
`count = m`. Run ids default to `run1`, `run2`, ...

### Writing runs

`write_runs(runs, path)` writes one file in the long layout: per run, a
metadata record when the cost is known or the run is empty, then one record per
entity. Fields that are absent and a `count` of 1 are omitted. Loading the file
gives back the same runs.

`write_run_files(runs, directory)` writes the per-run layout instead: one file
`<directory>/<run id>.jsonl` per run, with the same metadata record and with
records that carry no `run` field. A run id that cannot be a file name (it
contains a path separator or starts with a dot) is rejected before anything is
written. `missing-mass simulate` uses it.

### The `findall` adapter

`load_runs(paths, adapter="findall")` and `runs_from_findall(results)` read
recorded results of the Parallel FindAll API, that is, the JSON body returned
by `GET /v1beta/findall/runs/{findall_id}/result`:

```json
{
  "run": {
    "findall_id": "findall_a1b2c3d4e5f60001",
    "status": {
      "status": "completed",
      "is_active": false,
      "metrics": {"generated_candidates_count": 2, "matched_candidates_count": 1},
      "termination_reason": "candidates_exhausted"
    },
    "generator": "base",
    "metadata": {"cost": 2.5}
  },
  "candidates": [
    {
      "candidate_id": "candidate_0a01",
      "name": "Northwind Robotics",
      "url": "northwind-robotics.example",
      "match_status": "matched"
    },
    {
      "candidate_id": "candidate_0a05",
      "name": "Juniper Software",
      "url": "juniper-software.example",
      "match_status": "unmatched"
    }
  ]
}
```

Each path given to `load_runs` is either **one JSON document** holding one
result object (pretty-printed or not; an array of result objects is accepted as
well), or **JSON Lines** with one result object per line. One result is one
run; the run order is the order of the results.

Mapping:

| Result field                    | Used as | Notes |
|---------------------------------|---------|-------|
| `run.findall_id`                | run id  | If absent, the run id is `run<n>` (`n` is the 1-based position of the result) and an issue is reported. A repeated id is renamed `<id>#2`, `<id>#3`, ... and reported. |
| `run.metadata["cost"]`          | run cost | Used when it is a finite non-negative number. Overridden by `costs[findall_id]` when `runs_from_findall(..., costs=...)` is given. Otherwise the cost is unknown. |
| `run.status.is_active`          | check only | `true` means the run had not finished when it was recorded; an issue is reported because its candidate list is incomplete. |
| `candidates[].match_status`     | filter  | One of `generated`, `matched`, `unmatched`, `discarded`. Only candidates whose status is in `include_statuses` (default `("matched",)`) become records. |
| `candidates[].name`             | `name`  | |
| `candidates[].url`              | `url`   | May be a bare host (`northwind-robotics.example`) or a full URL; passed on unchanged. |
| `candidates[].candidate_id`     | ignored | See below. |
| `candidates[].description`, `output`, `basis` | ignored | Evidence and explanations for one candidate in one run; they do not help to identify the entity. |
| `run.status` (other fields), `run.generator`, `run.created_at`, `run.modified_at`, `last_event_id` | ignored | |

**Why `candidate_id` is not used as the identity.** `candidate_id` is generated
for each candidate of each run. The same company found by two runs has two
different candidate ids. If it were used as `Record.id`, no entity would ever
be seen twice, every run would look disjoint from every other, and the overlap
that all estimates are computed from would be zero. Identity across runs
therefore comes from the URL and the name, through entity resolution. Records
produced by this adapter always have `id = None` and `count = 1`.

The default `include_statuses=("matched",)` estimates the number of entities
that satisfy the match conditions. Other choices estimate other populations
(for example all four statuses: everything the generator can surface); the
filter must be the same for all runs.

Malformed input is handled as for the generic adapter. A candidate that is not
an object, has an unknown `match_status`, a non-string `name` or `url`, or
neither a name nor a URL is skipped and reported with its index
(`candidates[3]: ...`). A result that is not an object or has no `candidates`
array is skipped as a whole and reported: it cannot be told apart from a run
that was never recorded, so it is not turned into an empty run. For JSON Lines
the issue carries the line number of the result; for a single JSON document and
for `runs_from_findall` the line is 0. A file that is not a JSON document and
has no line holding a JSON object (a truncated document, for example) is
reported once, with the line of the first syntax error, not once per line.
`runs_from_findall` also accepts a single result object in place of a
sequence. `field_map` and `layout` do not apply to this adapter.

### Live adapter

`fetch_findall_result(findall_id, *, api_key=None, base_url=None, timeout=30.0)`
downloads one result object with the standard library and returns it as a
dictionary, ready for `runs_from_findall` or to be saved as a file for
`load_runs(..., adapter="findall")`. It is optional: no estimator, test or
example needs network access.

| Setting  | Argument   | Environment variable             | Default |
|----------|------------|----------------------------------|---------|
| API key  | `api_key`  | `PARALLEL_API_KEY`               | none; `InputError` if neither is set |
| Base URL | `base_url` | `MISSING_MASS_FINDALL_BASE_URL`  | `https://api.parallel.ai` |

An argument takes precedence over its environment variable. The base URL must
be `http(s)://host`, optionally with a path prefix, without query or fragment.
The request is
`GET {base_url}/v1beta/findall/runs/{findall_id}/result` with the key in the
`x-api-key` header. The key is never written to logs, error messages or return
values, and it is sent with the original request only: it is not forwarded if
the server answers with a redirect. A failed request, a response that is not JSON, or a response that is
not a JSON object raises `InputError` with the HTTP status or the transport
error.

## Output

Every command prints text by default and one JSON document with `--json`.
The text is for reading: a line that would be wider than 88 characters is
folded at spaces to at most 80 and continued on indented lines. Programs
should read the JSON.
Numbers that are not finite (an unbounded upper limit, an undefined standard
error) are `null` in JSON. On failure the exit status is 2, the message goes to
standard error, and with `--json` standard output holds
`{"error": "<message>", "type": "<exception class>"}`. A message about an
option value names the option and, for a file, the path and line. When every record of
the input was skipped as malformed, which is what a `--layout` or `--adapter`
that does not fit the files looks like, the commands do not go on with nothing:
they exit with status 2 and name the first problem with its file and line. A command whose reader
stops early (`missing-mass estimate ... | head`) ends without a message and
with exit status 141, the status a shell reports for any command stopped
because nobody reads its output.

All commands that read runs put the same `input` object first:

| Field | Meaning |
|-------|---------|
| `n_runs`, `run_ids`, `costs` | The runs in execution order; `costs` is `null` when no run has a cost |
| `n_observed` | Distinct entities after entity resolution (`D`) |
| `run_sizes`, `new_per_run`, `recaptures` | Per run: distinct entities, entities not seen before, entities seen before |
| `incidence_freq` | `Q_1..Q_k`: entities found by exactly `j` runs |
| `total_incidences`, `total_detections` | Sum of run sizes; the same counting repeats inside a run |
| `records`, `skipped_records`, `issues` | Records read, records skipped, and up to 20 `path:line: message` strings |
| `resolution` | Counters of the entity-resolution step (`n_records`, `n_entities`, `n_exact_merges`, `n_fuzzy_merges`, `n_vetoed`, `n_within_run_duplicates`, `n_dropped`, blocking counters) |

### `estimate --json`

`{"input": ..., "estimate": ..., "recall_note": "..."}`, plus `all_estimators`
with `--all` (estimator name to an `estimate` object, or to the reason it does
not apply).

| Field of `estimate` | Meaning |
|---------------------|---------|
| `method` | Estimator that produced the result |
| `n_hat`, `se` | Estimated number of discoverable entities and its standard error |
| `ci`, `level`, `interval_method` | Interval for `N`, its level, and how it was built: `log` (log-normal on the unseen count, the default), `poisson` (Schnabel), `t` (Schumacher-Eschmeyer), `profile` (profile likelihood of a log-linear model, on request), `bootstrap`, `exact` (the upper limit is the exact limit for a run that returned every entity found), `none` (the naive count, which has no interval) |
| `n_observed`, `n_runs` | `D` and `k` |
| `unseen` | `n_hat - n_observed` |
| `recall`, `recall_ci` | `n_observed / n_hat` and the image of `ci` under that map |
| `warnings` | Conditions that weaken the estimate (no overlap, two runs only, ...) |
| `details` | Estimator-specific values; `selected_by: "auto"` when the default rule chose the method; `containment_limit` when one run returned every entity found (the exact upper limit for `N` in that case, `null` when unbounded; `interval_method` is `exact` when it is the reported limit) |

For the log-linear estimator `details` holds `model` (the model the search
selected), `averaged` and `n_models_averaged`, `criterion`, `aic`, `bic`,
`deviance`, `df_resid`, `n_params`, `converged` and `coefficients` of the
selected model, `mu0` (the reported unseen count), `n_models_considered`, and
`criterion_table`: up to 30 rows `{model, aic, bic, n_hat, weight}` ordered by
the criterion, where `weight` is the share of the model in the average. When
one run returned every entity found no model is fitted: `model` is the
requested one (`auto` for the search), `mu0` is 0 and `criterion_table` is
empty.

### `diagnose --json`

`{"input": ..., "diagnostics": ...}` with

| Field of `diagnostics` | Meaning |
|------------------------|---------|
| `n_runs`, `n_observed`, `recaptures` | Size of the input and the number of re-detections |
| `heterogeneity` | `{cv, lr_statistic, p_value, testable, verdict}`: likelihood-ratio test of the heterogeneity term and the coefficient of variation of detection probabilities |
| `dependence_baseline` | Model the pair tests were added to: `independence` or `heterogeneity` |
| `pairs` | One object per pair of runs: `runs`, `overlap`, `jaccard`, `containment`, `pairwise_n` (Chapman on the pair), `log_odds`, `se`, `lr_statistic`, `p_value`, `p_adjusted` (Holm), `flagged` |
| `assumptions` | One object per estimator: `method`, `applicable`, `ok`, `violations` |
| `design` | Findings about the runs: `{severity, message}` with severity `info`, `warning` or `error` |
| `guidance` | The fixed list of recommendations for designing passes |

### `forecast --json`

`{"input": ..., "forecast": ...}` with

| Field of `forecast` | Meaning |
|---------------------|---------|
| `horizon`, `valid_horizon` | Number of future runs forecast, and the horizon up to which the point forecast is reliable (the number of runs made) |
| `expected_new`, `cumulative_new` | Expected new entities in each future run, and their running sum |
| `se_next` | Standard error of `expected_new[0]` |
| `lower_next`, `upper_next` | Lower bound (one-node quadrature) and Good-Turing upper bound for the next run, in expectation |
| `prediction_interval_next`, `level` | Interval for the number of new entities the next run actually returns |
| `cost_next`, `cost_per_new`, `cost_per_new_ci` | Cost of the next run, cost per expected new entity, and its interval; `null` without costs |
| `method` | `gauss1` (default lower-bound forecast) or `plugin` (consistent with an estimator's unseen count) |
| `warnings` | Extrapolation and input caveats |

### `stop --json`

`{"input": ..., "decision": ...}` with

| Field of `decision` | Meaning |
|---------------------|---------|
| `rule`, `schedule`, `delta` | The rule, the error-spending schedule and the total error probability (`null` for the point version) |
| `stop`, `stopped_at` | Whether the rule has fired, and the run after which it first fired |
| `message` | One-sentence summary |
| `looks` | One object per look, in run order |

Each look has `run_index`, `n_observed`, `n_hat`, `recall_hat`, `recall_lower`
(the one-sided lower bound at this look's confidence), `expected_new` and
`cost_per_new` for the next run, `cumulative_cost`, `delta_spent`, `stop` and
`reason`. With `--exit-code` the exit status is 0 when the rule says stop and 1
when it says continue.

### `resolve --json`

`{"config", "stats", "entities", "merges", "history", "skipped_records"}`, plus
`sensitivity` with `--sensitivity`. `entities` holds `{key, name, aliases,
runs, n_records}` per resolved entity; `merges` is the log of every link made
or refused, with the normaliser or similarity that caused it; `sensitivity`
holds one row `{threshold, n_entities, n_fuzzy_merges, n_hat, ci_low, ci_high,
recall}` per merge threshold (`threshold: null` means exact keys only).
`--output FILE` writes the resolved runs in the long layout with the entity key
as `id`, so later commands need no resolution.

### `report`

Writes one HTML file (`-o FILE`, default `missing-mass-report.html` in the
current directory) and prints its path. The file is self-contained: an inline
style sheet and an inline SVG, no script and no reference to any other
resource. It holds, in this order:

| Part | Content |
|------|---------|
| Heading | `--title`, the number of runs, the estimator and the interval method |
| Figures | Distinct entities found; the estimated universe with its interval; the estimated recall with its interval |
| Note | The discoverable-universe statement |
| Accumulation curve | One filled point per run at the number of distinct entities found so far; a dashed line at the estimate and a band for its interval; one open point per forecast run (`--horizon`, default as many runs as were made and at most three, `0` for none) at the expected total |
| Runs | `run`, `returned`, `new`, `seen before`, `found so far` and, when the runs have costs, `cost`; then one row per forecast run with the expected new entities and the expected total |
| All estimators | With `--all`: estimate, interval and recall of every estimator, or the reason it does not apply |
| Warnings | The warnings of the estimate and of the forecast |

An interval whose upper limit is unbounded or exceeds twice the largest other
plotted value is drawn to the top of the plot, and the note under the chart
gives the limit. `missing_mass.html_report.render_report` returns the same
document as a string. Like `resolve --output`, the command refuses to write
over one of its input files (exit status 2), whatever spelling or link the
path is given by.

### `simulate`

Writes `<prefix><t>.jsonl` for every run (per-run layout) and `truth.json`:

| Field of `truth.json` | Meaning |
|-----------------------|---------|
| `n_entities` | True number of entities in the world |
| `n_found`, `true_recall` | Entities found by at least one run, and their share |
| `true_recall_after_each_run` | Cumulative true recall after run 1, 2, ... |
| `seed`, `config` | The seed and every option the world was drawn with |
| `files` | Names of the run files |

The same object is printed with `--json`. Files of an earlier invocation with
the same names are replaced; if the directory holds any other `.jsonl` file
the command exits with status 2 and writes nothing, because a glob over the
directory would read the runs of two worlds as one set. The world is drawn in
memory, about 200 bytes per entity and run, so `--entities` times `--runs` is
limited to 10,000,000; a larger world is refused with status 2.

### `bench`

A full run writes `results.json` and `RESULTS.md` under `<output-dir>/sim`,
`<output-dir>/replay` and, for `bench public`, `<output-dir>/public` (default
output directory `bench`). `results.json` holds everything that was measured,
the `command` that produced it, the `seed`, and an `environment` object
(`date_utc`, `cpu`, `cpu_count`, `platform`, `python`, `numpy`, `scipy`,
`missing_mass`); `RESULTS.md` is rendered from it. The simulation study also
records `jobs`, the number of worker processes (`--jobs`, default 1), which
changes its wall time and none of its numbers. `bench public` reads a test
collection in the SMART format from `--data-dir` (three files, `CISI.ALL`,
`CISI.QRY` and `CISI.REL`; default directory `bench/public/data`) and records
its `collection` (name, address, SHA-256 of the files, sizes) and the
`selection` thresholds in `results.json`.
