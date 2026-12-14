# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic synthetic Raman spectrum.

Run ``python docs/datasets/raman/generate.py`` to (re)write
``raman_fluorescence_background.csv``.

Model: five Lorentzian bands (given by their peak height above the
background and their FWHM) on a broad Gaussian-shaped fluorescence
background plus a constant offset. Counts are Poisson-distributed about the
model (seeded). The material is hypothetical; the band positions are not
those of any particular compound.

Every parameter, and the seed, comes from ``manifest.json``. The data file
is dedicated to the public domain under CC0 1.0; this script is
GPL-3.0-or-later.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((_HERE / "manifest.json").read_text(encoding="utf-8"))
_P = {name: entry["value"] for name, entry in MANIFEST["parameters"].items()}

SPECTRUM_FILE = "raman_fluorescence_background.csv"
band_centers = _P["band_centers"]


def shift_axis() -> np.ndarray:
    n = round((_P["shift_max"] - _P["shift_min"]) / _P["shift_step"])
    return np.round(np.linspace(_P["shift_min"], _P["shift_max"], n + 1), 6)


def fluorescence(x: np.ndarray) -> np.ndarray:
    hump = np.exp(-(((x - _P["fluorescence_center"]) / _P["fluorescence_width"]) ** 2))
    return _P["fluorescence_offset"] + _P["fluorescence_amplitude"] * hump


def lorentzian(x: np.ndarray, height: float, center: float, fwhm: float) -> np.ndarray:
    half = fwhm / 2.0
    return height * half**2 / ((x - center) ** 2 + half**2)


def expected_counts() -> np.ndarray:
    x = shift_axis()
    y = fluorescence(x)
    for height, center, fwhm in zip(_P["band_heights"], _P["band_centers"], _P["band_fwhm"]):
        y = y + lorentzian(x, height, center, fwhm)
    return y


def write(directory: Path = _HERE) -> list[Path]:
    """Write the spectrum into ``directory`` and return its path."""
    rng = np.random.default_rng(MANIFEST["seed"])
    x = shift_axis()
    counts = rng.poisson(expected_counts())
    lines = ["Raman shift (cm-1),Intensity (counts)"] + [f"{s:.1f},{int(c)}" for s, c in zip(x, counts)]
    path = directory / SPECTRUM_FILE
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return [path]


def main() -> None:
    for path in write():
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
