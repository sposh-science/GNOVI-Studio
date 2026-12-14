# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic synthetic curve-fitting datasets.

Run ``python docs/datasets/fitting/generate.py`` to (re)write:

* ``exponential_decay.csv``   -- y = a·exp(b·x) + c
* ``gaussian_peak.csv``       -- y = amplitude·exp(−(x − mean)²/(2·sigma²)) + offset
* ``quadratic_response.csv``  -- y = c0 + c1·x + c2·x²

Each follows one of GNOVI Studio's fit models exactly, written in the same
form and with the same parameter names, plus seeded Gaussian noise, so a fit
should recover the manifest parameters within their standard errors.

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

EXPONENTIAL_FILE = "exponential_decay.csv"
GAUSSIAN_FILE = "gaussian_peak.csv"
QUADRATIC_FILE = "quadratic_response.csv"


def _axis(start: float, stop: float, step: float) -> np.ndarray:
    n = round((stop - start) / step)
    return np.round(np.linspace(start, stop, n + 1), 6)


def build() -> dict[str, tuple[list[str], np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(MANIFEST["seed"])
    t = _axis(0.0, 15.0, 0.1)
    decay = _P["decay_a"] * np.exp(_P["decay_b"] * t) + _P["decay_c"]
    decay = decay + rng.normal(0.0, _P["decay_noise"], size=t.shape)
    x = _axis(0.0, 10.0, 0.05)
    peak = _P["gauss_amplitude"] * np.exp(-((x - _P["gauss_mean"]) ** 2) / (2 * _P["gauss_sigma"] ** 2))
    peak = peak + _P["gauss_offset"] + rng.normal(0.0, _P["gauss_noise"], size=x.shape)
    c = _axis(0.0, 10.0, 0.25)
    quad = _P["quad_c0"] + _P["quad_c1"] * c + _P["quad_c2"] * c**2
    quad = quad + rng.normal(0.0, _P["quad_noise"], size=c.shape)
    return {
        EXPONENTIAL_FILE: (["Time (s)", "Signal (mV)"], t, decay),
        GAUSSIAN_FILE: (["Position (mm)", "Intensity (a.u.)"], x, peak),
        QUADRATIC_FILE: (["Concentration (mM)", "Response (a.u.)"], c, quad),
    }


def write(directory: Path = _HERE) -> list[Path]:
    """Write all three datasets into ``directory`` and return their paths."""
    paths = []
    for name, (header, x, y) in build().items():
        lines = [",".join(header)] + [f"{a:g},{b:.6g}" for a, b in zip(x, y)]
        path = directory / name
        path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        paths.append(path)
    return paths


def main() -> None:
    for path in write():
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
