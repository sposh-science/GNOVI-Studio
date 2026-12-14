# GNOVI Studio User Manual: sources

This directory holds the sources of the GNOVI Studio User Manual. It is
written in MyST Markdown and built with Sphinx and the Furo theme.
HTML and PDF (XeLaTeX) are built from the same files, and Read the Docs
publishes both (see `../.readthedocs.yaml`). This file is a guide for
authors and is not part of the built manual.

## Building

```bash
python -m venv .venv-docs
source .venv-docs/bin/activate
pip install -r docs/requirements.txt

# HTML: open docs/_build/html/index.html
python -m sphinx -W --keep-going -n -b html docs docs/_build/html

# PDF: needs XeLaTeX, latexmk and the FreeFont fonts, e.g. on Debian/Ubuntu:
#   sudo apt install latexmk texlive-xetex texlive-latex-recommended \
#        texlive-latex-extra texlive-fonts-recommended fonts-freefont-otf
python -m sphinx -W --keep-going -n -b latex docs docs/_build/latex
make -C docs/_build/latex all-pdf
```

Warnings are errors. The `Docs` GitHub workflow builds both outputs on
every pull request and uploads them as artifacts (`manual-html`,
`manual-pdf`), so check the PDF there whenever you change the layout,
figures, tables or equations.

## Layout

| Chapter | File | Sidebar group |
|---|---|---|
| 1 Introduction | `introduction.md` | Getting Started |
| 2 Getting Started (with the Quick Start) | `getting-started/index.md`, `getting-started/quick-start.md` | Getting Started |
| 3 Working with Data | `user-guide/data/index.md` | User Guide |
| 4 Scientific Plotting | `user-guide/plotting/index.md` | User Guide |
| 5 General Scientific Analysis and Curve Fitting | `analysis/curve-fitting/index.md` | Scientific Analysis |
| 6 X-ray Diffraction | `analysis/xrd/index.md` | Scientific Analysis |
| 7 Cyclic Voltammetry | `analysis/cv/index.md` | Scientific Analysis |
| 8 Raman Spectroscopy | `analysis/raman/index.md` | Scientific Analysis |
| 9 Electrical Characterization (I–V) | `analysis/iv/index.md` | Scientific Analysis |
| 10 Projects and Workbenches | `user-guide/projects/index.md` | Projects and Figures |
| 11 Publication-Quality Figures | `user-guide/figures/index.md` | Projects and Figures |
| 12 Worked Examples | `examples/index.md` | Tutorials & Examples |
| 13 Reference and Support | `reference/index.md` | Reference & Support |

- The toctrees in `index.md` set the chapter order, and with it the PDF
  chapter numbers. The landing-page cards in `index.md` are HTML only.
- Each chapter is a directory with its own `index.md`. A chapter that grows
  is split into pages inside its directory, so its URL stays the same.
- Each chapter begins with a label (`(ch-xrd)=`). Cross-reference chapters
  with ``{ref}`ch-xrd` `` and never by chapter number, because the numbers
  are not shown in HTML.
- `_ext/gnovi_docs.py` (provenance boxes) and `_ext/gnovi_datasets.py`
  (dataset catalogue and download archive) are local extensions, and
  `_static/gnovi.css` holds the HTML styling.
- `datasets/` holds the example datasets and their generators; see
  `datasets/README.md`. `tests/test_docs_datasets.py` validates them.

### Adding a scientific domain

1. Create `analysis/<domain>/index.md` with a `(ch-<domain>)=` label.
2. Add it to the *Scientific Analysis* toctree in `index.md`.
3. Add it to the *Scientific Analysis* card on the landing page.
4. Follow the analysis chapter template below.
5. Put its datasets in `datasets/<domain>/`, following
   `datasets/README.md`, and add a section to `examples/datasets.md`.

## What to document

- **Document only what the current application does.** Check every
  statement against the code or the running application. Do not describe
  planned, partial or roadmap features. Where a reader would reasonably
  expect a capability that does not exist, say so in the chapter's
  limitations section ("not available in 1.0").
- **Say each thing once.** Every topic has one canonical place. Link to it
  with `{ref}` and do not repeat it. Worked examples (Chapter 12) and
  *Try it* sections link back to the chapters for explanations; they do
  not re-explain them.
- **Name controls exactly as the application labels them.** Use
  ``{guilabel}`Find Peaks` `` for controls and
  ``{menuselection}`Figure --> Export Figure…` `` for menus. Do not describe
  a control by its position, colour or icon. The interface is being
  modernized for 1.1, and labels survive that change better than layout
  descriptions do.

### Analysis chapter template

Chapters 5–9, and any future domain, use these sections in this order:

1. Scientific background
2. What GNOVI Studio does and does not do
3. Data requirements
4. Workflow
5. Analysis parameters (a table)
6. Results and interpretation
7. Assumptions and limitations
8. Try it (a short exercise with a dataset from `datasets/`)
9. Further reading

## Data provenance

Every example states where its data came from, using one of the two
directives from `_ext/gnovi_docs.py`:

````md
```{synthetic-data}
Uses `xrd_fcc_as_prepared.xy`; see {ref}`datasets-xrd` for its model
and true parameters.
```

```{experimental-data}
Measured by … on …; contributed under CC0 1.0 with permission.
```
````

Synthetic data must never be described as measured or experimental.

For the bundled datasets, `{dataset-catalogue} <domain>` renders the
model, the files (with download links) and the true parameters straight
from `datasets/<domain>/manifest.json`. Never restate those parameters by
hand. Any analysis result the manual quotes must be a `reference_results`
entry in the manifest, so that a test checks it.

## Figures, equations and screenshots

- Give every figure, table and display equation a label, so that it is
  numbered in both HTML and PDF:

  ````md
  ```{figure} /_static/figures/xrd-window.svg
  :name: fig-xrd-window

  The proposed fit window.
  ```

  $$ d = \frac{\lambda}{2 \sin\theta} $$ (eq-bragg)
  ````

  Refer to them as ``{numref}`fig-xrd-window` `` and ``{eq}`eq-bragg` ``.
- Prefer a plot of the data, or a diagram, to a screenshot. Use a
  screenshot only when the text cannot reasonably show where something is.
  Screenshots go in `_static/screenshots/<chapter>/`, are PNG, and are taken
  from the released application with real plotted data. They will be
  retaken after the 1.1 interface modernization, so keep them few.

## Licences

- **Manual text** (everything in `docs/` except `datasets/`): CC BY-SA 4.0.
  The full text is in `docs/LICENSE`.
- **Example datasets** (`docs/datasets/**` data files): CC0 1.0.
- **Dataset generator scripts and tests**: GPL-3.0-or-later, the same as
  the application.
- **The GNOVI Studio logo and icon** come from `assets/identity/` and keep
  their own licence (GPL-3.0-or-later).
