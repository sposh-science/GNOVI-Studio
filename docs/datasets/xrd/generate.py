# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic synthetic X-ray diffraction patterns.

Run ``python docs/datasets/xrd/generate.py`` to (re)write:

* ``xrd_fcc_as_prepared.xy`` -- broader peaks (FWHM 0.25°)
* ``xrd_fcc_annealed.xy``    -- narrower peaks (FWHM 0.12°)

Model: a hypothetical face-centred cubic phase. Each reflection's position
follows first-order Bragg's law for Cu Kα1 only (no Kα2 doublet). Each peak
is an area-normalized pseudo-Voigt profile with a shared centre and FWHM:
``(1 − η)·Gaussian + η·Lorentzian``, so its integrated area is exactly the
manifest value. The background is a constant plus a decaying low-angle
term. Counts are Poisson-distributed about the model (seeded).

The profile and Bragg's law are implemented here independently of
GNOVI Studio's own code, so the validation tests compare GNOVI's results
with an independent model.

Every parameter, and the seed, comes from ``manifest.json``. The data files
are dedicated to the public domain under CC0 1.0; this script is
GPL-3.0-or-later.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((_HERE / "manifest.json").read_text(encoding="utf-8"))
_P = {name: entry["value"] for name, entry in MANIFEST["parameters"].items()}

AS_PREPARED_FILE = "xrd_fcc_as_prepared.xy"
ANNEALED_FILE = "xrd_fcc_annealed.xy"


def two_theta_axis() -> np.ndarray:
    n = round((_P["two_theta_max"] - _P["two_theta_min"]) / _P["two_theta_step"])
    return np.round(np.linspace(_P["two_theta_min"], _P["two_theta_max"], n + 1), 6)


def d_spacing(hkl: str) -> float:
    """Cubic d-spacing, d = a / sqrt(h² + k² + l²), in Å."""
    h, k, l = (int(c) for c in hkl)
    return _P["lattice_a"] / np.sqrt(h * h + k * k + l * l)


def peak_positions() -> list[float]:
    """True 2θ positions (degrees) from λ = 2 d sin θ."""
    return [
        float(2.0 * np.degrees(np.arcsin(_P["wavelength"] / (2.0 * d_spacing(hkl)))))
        for hkl in _P["reflections"]
    ]


# True values of the (111) reflection, which the manual's fitting example uses.
center_111 = peak_positions()[0]
d_111 = d_spacing("111")
area_111 = _P["areas"][0]


def pseudo_voigt(x: np.ndarray, area: float, center: float, fwhm: float, eta: float) -> np.ndarray:
    """Area-normalized pseudo-Voigt; η is the Lorentzian fraction."""
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gauss = np.exp(-((x - center) ** 2) / (2.0 * sigma**2)) / (sigma * np.sqrt(2.0 * np.pi))
    gamma = fwhm / 2.0
    lorentz = gamma / (np.pi * ((x - center) ** 2 + gamma**2))
    return area * ((1.0 - eta) * gauss + eta * lorentz)


def background(x: np.ndarray) -> np.ndarray:
    decay = np.exp(-(x - _P["two_theta_min"]) / _P["background_decay"])
    return _P["background_constant"] + _P["background_amplitude"] * decay


def expected_counts(fwhm: float) -> np.ndarray:
    """The noise-free model for a pattern with peak width ``fwhm``."""
    x = two_theta_axis()
    y = background(x)
    for area, center in zip(_P["areas"], peak_positions()):
        y = y + pseudo_voigt(x, area, center, fwhm, _P["eta"])
    return y


def build_patterns() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(MANIFEST["seed"])
    x = two_theta_axis()
    return {
        AS_PREPARED_FILE: (x, rng.poisson(expected_counts(_P["fwhm_as_prepared"]))),
        ANNEALED_FILE: (x, rng.poisson(expected_counts(_P["fwhm_annealed"]))),
    }


def write(directory: Path = _HERE) -> list[Path]:
    """Write both patterns into ``directory`` and return their paths.

    A header line gives the columns meaningful names; without one the
    importer would name them Column 1 and Column 2."""
    paths = []
    for name, (x, counts) in build_patterns().items():
        lines = ["TwoTheta Intensity"] + [f"{tt:.2f} {int(c)}" for tt, c in zip(x, counts)]
        path = directory / name
        path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        paths.append(path)
    return paths


def main() -> None:
    for path in write():
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
