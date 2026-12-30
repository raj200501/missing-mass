# Benchmarks

Committed results of the three studies that back the numbers in the README.

| Directory | Study | Command |
|-----------|-------|---------|
| `sim/`    | Simulation study: closed worlds with known size; bias, RMSE and interval coverage of every estimator; entity-resolution errors; false-stop rate of the stopping rule | `missing-mass bench sim --jobs 4` |
| `replay/` | Retrieval replay: BM25 over a seeded offline corpus, several query formulations per information need as passes; naive, estimated and true recall; stopping rules against an oracle; yield forecast against the next pass | `missing-mass bench replay` |
| `public/` | The same replay on a public test collection with human relevance judgements (CISI: 1,460 abstracts, 76 judged queries); documents are the entities, random halves of the query terms are the passes | `missing-mass bench public --download` |

`missing-mass bench all` runs the two offline studies and rewrites
`results.json` (everything that was measured, with the seed, the command and
the environment) and `RESULTS.md` (tables rendered from `results.json`) in
each directory. The studies are deterministic for a given seed; on the same
versions of numpy and scipy the numbers are reproduced exactly, and only the
timestamp, the environment block and the wall time change.

`--jobs N` runs the simulation study in `N` worker processes. Its scenarios
are independent tasks with their own random streams, so the numbers do not
depend on `N`; only the wall time does. Measured on the machine of the
committed run, for the study as it stood when the option was added: 1024 s
with one process, 349 s with four. The committed run, which has more worlds
in its stopping block, took 487 s with four. The replays run in one process.

`missing-mass bench all --smoke` runs a reduced version of both studies in a
few seconds and writes nothing unless `--output-dir` is given. It checks that
the studies run; its numbers are too noisy to quote.

## The public collection

`missing-mass bench public` needs the CISI test collection, which is not
redistributed in this repository. With `--download` the command fetches the
archive from the Information Retrieval Group of the University of Glasgow
(https://ir.dcs.gla.ac.uk/resources/test_collections/cisi/), checks it against
a pinned SHA-256 and stores the three files it reads (`CISI.ALL`, `CISI.QRY`,
`CISI.REL`) in `bench/public/data/`, which git ignores. This is the only place
where a benchmark uses the network. To use a copy you already have, pass
`--data-dir DIR`. `results.json` records the SHA-256 of the files that were
read.

No text of the collection appears in the committed results: queries are
referred to by number. The test suite and the smoke run use a small invented
collection in the same format (`tests/fixtures/cisi_mini`):

```bash
missing-mass bench public --smoke --data-dir tests/fixtures/cisi_mini
```

The code of the studies is in `src/missing_mass/bench/`, so the command also
works from an installed package. The design of the studies and how to read the
two reference recalls of the replays are described in `docs/DESIGN.md`,
section 11.
