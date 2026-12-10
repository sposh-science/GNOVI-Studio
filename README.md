<p align="left">
  <img src="assets/identity/gnovi-studio-logo.svg"
       alt="GNOVI Studio"
       width="420">
</p>

[![CI](https://github.com/sposh-science/GNOVI-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/sposh-science/GNOVI-Studio/actions/workflows/ci.yml)
[![CodeQL](https://github.com/sposh-science/GNOVI-Studio/actions/workflows/codeql.yml/badge.svg)](https://github.com/sposh-science/GNOVI-Studio/actions/workflows/codeql.yml)
[![Python](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fsposh-science%2FGNOVI-Studio%2Fmain%2Fpyproject.toml&query=%24.project.requires-python&label=python)](pyproject.toml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22066802.svg)](https://doi.org/10.5281/zenodo.22066802)
[![OpenAIRE](https://img.shields.io/badge/Indexed%20in-OpenAIRE-blue.svg)](https://explore.openaire.eu/search/software?pid=10.5281/zenodo.22066803)
[![Software Heritage (v0.9.0 archive)](https://archive.softwareheritage.org/badge/directory/788767f5421078a3a97b3c9cc94a4c310c90c075/)](https://archive.softwareheritage.org/swh:1:dir:788767f5421078a3a97b3c9cc94a4c310c90c075;origin=https://doi.org/10.5281/zenodo.22066802;visit=swh:1:snp:e3fdd6a23a82d9ec656225cd5c3612e15d68e528;anchor=swh:1:rel:0938fb937d72a19cbe55c00b33e3cb9b4ec486c6;path=wavicles-GNOVI-Studio-ad7c865)
[![Software Heritage (origin)](https://archive.softwareheritage.org/badge/origin/https://github.com/sposh-science/GNOVI-Studio/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/sposh-science/GNOVI-Studio)
[![Software Heritage (source tree)](https://archive.softwareheritage.org/badge/swh:1:dir:c8b895ac2eb96da1700b5666408a655d91515371/)](https://archive.softwareheritage.org/swh:1:dir:c8b895ac2eb96da1700b5666408a655d91515371;origin=https://github.com/sposh-science/GNOVI-Studio;visit=swh:1:snp:8077e6b88da029e94e562bbfe23d676c4256cd2f;anchor=swh:1:rev:7dd12a6b0aac3fae441e2918bdd54e658f0c80e6)

**Scientific Plotting & Analysis Studio** — a cross-platform Python desktop
application for scientific plotting, experimental data analysis, and
publication-quality figure creation.

GNOVI Studio helps researchers, students, and scientific Python users import
experimental data, build multi-panel figures, and run reproducible
curve-fitting analysis in a single open-source desktop application.

## Overview

GNOVI Studio is built on NumPy, SciPy, pandas, and Matplotlib, and is
designed to keep the full analysis workflow — from imported data, through
curve fitting, to a finished figure — transparent and reproducible. It
targets researchers and students who want a dedicated plotting and analysis
tool rather than assembling one from scripts and notebooks each time.

## Features

**Data import**
- CSV, TXT, TSV, and DAT import
- Preview-driven import with automatic header/data-row detection
- Raw and working-data workflow, so imported data is never modified in place
- Calculated/derived columns using mathematical expressions

**Plotting & figures**
- Multi-series plotting
- Stacked/offset curves: Auto-Stack Offsets stacks line and scatter series
  in series-list order (first series at the bottom). Move Up/Down changes
  the list and legend order but keeps each curve's offset, so click
  Auto-Stack Offsets again to re-stack in the new order
- Multi-panel figures
- 3D plotting with camera, grid, and legend controls for publication-ready figures
- Workbenches for organizing related plots and datasets
- Graph Library for saving and reusing graph definitions
- Focus/Extract for isolating or splitting a panel out into its own view
- Panel/layout and figure customization

**Analysis**
- Curve fitting
- Fit diagnostics and residual analysis
- Panel-scoped analysis history
- Add/Remove Fit Curve on a figure

**Project & output**
- Project save/open
- Undo/redo
- Publication-quality figure export (PNG, TIFF, SVG, PDF)

## Scientific Analysis

**Curve fitting**

GNOVI Studio's curve fitting is built around a small, well-tested set of
models:

- Linear
- Polynomial
- Exponential
- Gaussian

For each fit, GNOVI reports R², adjusted R², and parameter uncertainty
estimates, and provides residual diagnostics to help assess fit quality.
Analysis results are kept in a persistent, panel-scoped history, and fitted
curves can be added to or removed from a figure directly.

**XRD analysis**

- Background and smoothing preprocessing
- Peak detection with an editable peak table
- Single-peak profile fitting (Gaussian, Lorentzian, and pseudo-Voigt),
  reporting centre, FWHM, area, height, and d-spacing

**Cyclic Voltammetry (CV) analysis**

- Cycle and sweep selection
- Anodic/cathodic peak detection with manual curation
- Couple summary (ΔEp, E½) computed from the raw peak extrema

## Platform Support

Linux is the primary development platform, with Ubuntu as the reference
Linux environment.

Continuous integration currently validates:

- Debian
- Fedora
- Ubuntu
- Windows

macOS is not currently CI-validated.

## Installation & Running from Source

GNOVI Studio is currently run from source. It is not yet published on PyPI,
and no packaged installer or executable is provided.

The commands below install GNOVI Studio in editable mode together with the
`test` and `xrd` extras. These are the dependencies required to run the
complete test suite, including the XRD arPLS baseline tests, which need the
optional `pybaselines` package provided by the `xrd` extra. To run the
application only, `pip install -e .` is sufficient.

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test,xrd]"
python -m gnovi_plot
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[test,xrd]"
python -m gnovi_plot
```

**Running tests**

The installation steps above include the `test` and `xrd` extras, which
together provide everything the complete test suite needs. Run it with:

```bash
pytest -n auto
```

This runs the tests in parallel worker processes (pytest-xdist); plain
`pytest` runs them one at a time.

## Development Status

GNOVI Studio 1.0.0 is the current stable release, covering 2D and 3D
plotting, general curve fitting, and the XRD and Cyclic Voltammetry
analysis workspaces described above. Development continues on further
scientific analysis modules and plotting capabilities — see
[PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the current roadmap.

## Testing & Quality

GNOVI Studio is developed with an automated pytest test suite covering data
import, plotting, analysis, project persistence, and the GUI. Continuous
integration runs on Debian, Fedora, Ubuntu, and Windows on every push and
pull request, alongside CodeQL static analysis.

## Project Philosophy

GNOVI Studio is built as open, reproducible scientific software:

- Reproducible scientific workflows, from raw data to figure
- Transparent analysis, with visible fit statistics and residual diagnostics
- Publication-quality output as a first-class goal
- A modular, domain-organized codebase
- Cross-platform development, with Linux as the primary platform

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the full development guide,
including architecture, conventions, and contribution rules.

## Research Software & Preservation

GNOVI Studio is maintained as open research software with persistent
identification, versioned archival, source-code preservation, and research
discovery.

- **[Zenodo](https://doi.org/10.5281/zenodo.22066802)** — provides versioned
  archival and persistent DOI identification for GNOVI Studio releases.
- **[Software Heritage](https://archive.softwareheritage.org/swh:1:dir:788767f5421078a3a97b3c9cc94a4c310c90c075;origin=https://doi.org/10.5281/zenodo.22066802;visit=swh:1:snp:e3fdd6a23a82d9ec656225cd5c3612e15d68e528;anchor=swh:1:rel:0938fb937d72a19cbe55c00b33e3cb9b4ec486c6;path=wavicles-GNOVI-Studio-ad7c865)**
  — preserves the source-code history in the Software Heritage archive.
- **[OpenAIRE](https://explore.openaire.eu/search/software?pid=10.5281/zenodo.22066803)**
  — indexes GNOVI Studio as research software for discovery through the
  OpenAIRE Research Graph and OpenAIRE Explore.

## Citation

If you use GNOVI Studio in your work, please cite it using the information
in [`CITATION.cff`](CITATION.cff). GitHub's "Cite this repository" feature,
available in the repository sidebar, can generate a citation from this file
in several formats.

## License

GNOVI Studio is licensed under the [GPL-3.0-or-later](LICENSE).

## Contributing & Issues

Bug reports, feature requests, and contributions are welcome. Please open an
issue at [github.com/sposh-science/GNOVI-Studio/issues](https://github.com/sposh-science/GNOVI-Studio/issues).

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute, and
[PROJECT_GUIDE.md](PROJECT_GUIDE.md) for development setup and
architecture.
