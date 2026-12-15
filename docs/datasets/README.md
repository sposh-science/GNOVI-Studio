# Example datasets: sources

These are the example datasets used by the GNOVI Studio User Manual. They
also serve as validated test fixtures. This file is a guide for
maintainers and is not part of the built manual; the reader-facing
catalogue is `docs/examples/datasets.md`.

Every dataset is **synthetic**: it is computed from a stated model with
known true parameters. None of them is a measurement.

## Layout

```
datasets/
├── LICENSE              CC0 1.0 legal code, for the data files
├── <domain>/
│   ├── manifest.json    the single source of truth (see below)
│   ├── generate.py      fixed-seed generator (GPL-3.0-or-later)
│   └── <data files>     committed output of generate.py (CC0 1.0)
```

The domains are `fitting`, `xrd`, `cv`, `raman` and `iv`. The CV files
were previously the test fixtures `tests/data/synthetic_cv_*.csv`. They
were moved here, not copied, and their content is byte-for-byte
unchanged.

## `manifest.json`

| Key | Meaning |
|---|---|
| `summary` | The model in one paragraph, shown in the manual's "Synthetic data" box |
| `seed` | Seed for `numpy.random.default_rng` |
| `parameters` | The true model parameters: `value`, `unit`, `description`. The generator reads its parameters from here, and the manual's tables are rendered from here. |
| `files` | Every data file in the directory: `name`, `description`, `columns` |
| `reference_results` | Analyses whose results the manual may quote (see below) |

Each reference result names a `file`, an `analysis` (a runner in
`tests/test_docs_datasets.py`) and its `settings`. It records
`results`, and each result has:

- `value`: what the manual quotes;
- `tolerance`: how close GNOVI Studio's current result must be to `value`
  (the quoted precision);
- optionally `truth`, with `true_tolerance`: the true value, named either as
  a manifest parameter or as an attribute or function of `generate.py`,
  and how close `value` must be to it.

A reference with `known_issue` documents a current GNOVI Studio defect. Its
reproduction test is a strict expected failure, so it starts failing (and
must be updated) as soon as the defect is fixed. A reference with
`requires` is skipped when an optional package is missing.

## Rules

- **Never edit a data file by hand.** Change `manifest.json` (or the model
  in `generate.py`), then run `python docs/datasets/<domain>/generate.py`
  and commit the regenerated files.
- After any change, update the affected `reference_results` and run
  `pytest tests/test_docs_datasets.py`. Then run the CV tests, which use
  the CV files as fixtures:
  `tests/test_cv_peaks.py`, `tests/test_cv_couple_assignment.py`,
  `tests/test_cv_analysis_workspace_gui.py`.
- Files must import with GNOVI Studio's importer and the documented column
  names. Give every file a header line, `.xy` included: a headerless file
  imports with generated names (`Column 1`, `Column 2`, ...), which the
  manual's instructions should not depend on.
- To add a domain:
  1. Create its directory with these three kinds of file.
  2. Add the domain to `DOMAINS` in `tests/docs_datasets.py` and
     `docs/_ext/gnovi_datasets.py`.
  3. Add a runner for any new analysis type.
  4. Add a section to `docs/examples/datasets.md`.

## Licences

- **Data files:** CC0 1.0 (`LICENSE`).
- **Generators and tests:** GPL-3.0-or-later (SPDX header in each script).
- **Manifests:** CC0 1.0, like the data they describe.
