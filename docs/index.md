# {{ app }} User Manual

::::::{only} html

**{{ app }} {{ version }}**: a desktop application for scientific plotting,
data analysis and publication-quality figures.

:::{admonition} New to {{ app }}?
:class: tip gnovi-quick-start
Start with the **{ref}`Five-minute Quick Start <quick-start>`**: import a
file, plot it and export a publication-ready figure.
:::

:::::{container} gnovi-landing

::::{container} gnovi-landing-card
**Getting Started**

- {ref}`ch-introduction`
- {ref}`ch-getting-started`
- {ref}`quick-start`
::::

::::{container} gnovi-landing-card
**User Guide**

- {ref}`ch-data`
- {ref}`ch-plotting`
- {ref}`ch-projects`
- {ref}`ch-figures`
::::

::::{container} gnovi-landing-card
**Scientific Analysis**

- {ref}`ch-curve-fitting`
- {ref}`ch-xrd`
- {ref}`ch-cv`
- {ref}`ch-raman`
- {ref}`ch-iv`
::::

::::{container} gnovi-landing-card
**Tutorials & Examples**

- {ref}`ch-examples`
- {ref}`datasets`
::::

::::{container} gnovi-landing-card
**Reference & Support**

- {ref}`ch-reference`
::::

:::::

The manual is also available as a PDF from the version menu on Read the
Docs. Its text is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the
example datasets are dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

::::::

% Chapter order (and PDF chapter numbering) follows the approved outline
% in issue #52. The toctree captions drive the HTML sidebar grouping.

```{toctree}
:hidden:
:caption: Getting Started

introduction
getting-started/index
```

```{toctree}
:hidden:
:caption: User Guide

user-guide/data/index
user-guide/plotting/index
```

```{toctree}
:hidden:
:caption: Scientific Analysis

analysis/curve-fitting/index
analysis/xrd/index
analysis/cv/index
analysis/raman/index
analysis/iv/index
```

```{toctree}
:hidden:
:caption: Projects and Figures

user-guide/projects/index
user-guide/figures/index
```

```{toctree}
:hidden:
:caption: Tutorials & Examples

examples/index
```

```{toctree}
:hidden:
:caption: Reference & Support

reference/index
```
