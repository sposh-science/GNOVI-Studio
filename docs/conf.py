"""Sphinx configuration for the GNOVI Studio User Manual.

One source tree builds both outputs:

* HTML -- ``sphinx-build -W -b html docs docs/_build/html`` (Furo theme)
* PDF  -- ``sphinx-build -W -M latexpdf docs docs/_build`` (XeLaTeX)

See ``docs/README.md`` for the authoring conventions.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
sys.path.insert(0, str(DOCS_DIR / "_ext"))


def _app_info_constant(name: str) -> str:
    """Read a string constant from ``gnovi_plot/core/app_info.py`` without
    importing the application (the docs build does not install PySide6)."""
    source = (REPO_ROOT / "gnovi_plot" / "core" / "app_info.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise RuntimeError(f"{name} not found in gnovi_plot/core/app_info.py")


# -- Project information -----------------------------------------------------

APP_NAME = _app_info_constant("APP_NAME")
project = f"{APP_NAME} User Manual"
author = "Praveen Patil"
copyright = f"2026, {author}. Licensed under CC BY-SA 4.0"
release = _app_info_constant("__version__")
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "gnovi_docs",
    "gnovi_datasets",
]

source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "README.md", "datasets/**", "Thumbs.db", ".DS_Store"]
templates_path = []

# Warnings are errors in CI (-W); keep references strict.
nitpicky = True

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "substitution",
]
myst_heading_anchors = 3
myst_dmath_double_inline = True
myst_substitutions = {
    "app": APP_NAME,
    "version": release,
}

# Numbered figures, tables, code blocks and equations, in HTML and PDF.
numfig = True
math_numfig = True
math_eqref_format = "Eq. ({number})"

# -- HTML output (Furo) ------------------------------------------------------

html_theme = "furo"
html_title = f"{APP_NAME} {release} User Manual"
html_short_title = f"{APP_NAME} Manual"
html_static_path = ["_static"]
html_css_files = ["gnovi.css"]
html_logo = str(REPO_ROOT / "assets" / "identity" / "gnovi-studio-logo.svg")
html_favicon = str(REPO_ROOT / "assets" / "identity" / "gnovi-studio-icon.svg")
html_show_sourcelink = False
html_copy_source = False

_NAVY = "#10235F"
_GRAPH_BLUE = "#347FBE"
html_theme_options = {
    "sidebar_hide_name": True,
    "navigation_with_keys": True,
    "source_repository": "https://github.com/sposh-science/GNOVI-Studio/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": _NAVY,
        "color-brand-content": "#2a6aa3",
    },
    "dark_css_variables": {
        "color-brand-primary": "#8fbbe6",
        "color-brand-content": "#8fbbe6",
    },
}

# -- LaTeX / PDF output (XeLaTeX) --------------------------------------------

latex_engine = "xelatex"
# No general index: makeindex/xindy add a toolchain dependency for little
# value in a task-oriented manual; Chapter 13 carries a glossary instead.
latex_use_xindy = False
latex_domain_indices = False
latex_show_urls = "footnote"
latex_logo = str(REPO_ROOT / "assets" / "identity" / "gnovi-studio-logo-1000x400.png")

latex_documents = [
    (root_doc, "gnovi-studio-manual.tex", project, author, "manual"),
]

_COVER = r"""
\makeatletter
\begin{titlepage}
  \pagestyle{empty}
  \centering
  \vspace*{30mm}
  \includegraphics[width=0.62\linewidth]{gnovi-studio-logo-1000x400.png}
  \vspace{25mm}
  {\color{GnoviNavy}\rule{\linewidth}{1.2pt}}\par\vspace{8mm}
  {\fontsize{30}{36}\selectfont\bfseries\color{GnoviNavy} User Manual\par}
  \vspace{5mm}
  {\Large\color{GnoviSlate} Scientific plotting and data analysis\par}
  \vspace{8mm}
  {\color{GnoviNavy}\rule{\linewidth}{1.2pt}}\par
  \vfill
  {\large Version @RELEASE@\par}
  \vspace{3mm}
  {\normalsize \@date\par}
  \vspace{12mm}
  {\small\color{GnoviSlate}
    Documentation licensed under CC BY-SA 4.0.\quad
    Example datasets dedicated to the public domain under CC0 1.0.\par}
\end{titlepage}
\makeatother
""".replace("@RELEASE@", release)

latex_elements = {
    "papersize": "a4paper",
    "pointsize": "10pt",
    "fontpkg": r"""
\setmainfont{FreeSerif}[Scale=1.0]
\setsansfont{FreeSans}[Scale=MatchLowercase]
\setmonofont{FreeMono}[Scale=MatchLowercase]
""",
    "preamble": r"""
\definecolor{GnoviNavy}{HTML}{10235F}
\definecolor{GnoviBlue}{HTML}{347FBE}
\definecolor{GnoviSlate}{HTML}{66758A}
\setcounter{tocdepth}{1}
\AtBeginDocument{\hypersetup{pdftitle={@TITLE@}, pdfauthor={@AUTHOR@},
  pdfsubject={User manual for @APP@ @RELEASE@},
  pdfkeywords={scientific plotting, data analysis, XRD, cyclic voltammetry, Raman, I-V}}}
""".replace("@TITLE@", f"{APP_NAME} {release} User Manual")
    .replace("@AUTHOR@", author)
    .replace("@APP@", APP_NAME)
    .replace("@RELEASE@", release),
    "sphinxsetup": (
        "TitleColor={HTML}{10235F},"
        "InnerLinkColor={HTML}{2A6AA3},"
        "OuterLinkColor={HTML}{2A6AA3},"
        "VerbatimColor={HTML}{F6F7FA},"
        "VerbatimBorderColor={HTML}{D6DAE1},"
        # Data-provenance admonitions (_ext/gnovi_docs.py): synthetic is
        # drawn as "important" (blue), experimental as "hint" (green).
        "div.important_border-TeXcolor={HTML}{347FBE},"
        "div.important_title-background-TeXcolor={HTML}{DCE8F4},"
        "div.important_title-foreground-TeXcolor={HTML}{347FBE},"
        "div.hint_border-TeXcolor={HTML}{2E8B57},"
        "div.hint_title-background-TeXcolor={HTML}{DCEFE3},"
        "div.hint_title-foreground-TeXcolor={HTML}{2E8B57}"
    ),
    # Screen-first PDF: no blank pages before chapters.
    "extraclassoptions": "openany,oneside",
    # Sphinx would otherwise title the contents page after the first
    # toctree caption ("Getting Started").
    "tableofcontents": r"\renewcommand{\contentsname}{Contents}\sphinxtableofcontents",
    "maketitle": _COVER,
    "printindex": "",
}
today_fmt = "%B %Y"
