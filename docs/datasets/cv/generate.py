# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic synthetic cyclic voltammetry datasets.

Run ``python docs/datasets/cv/generate.py`` to (re)write:

* ``cv_reversible_couple.csv`` -- clean, 2 complete cycles
* ``cv_sloped_background.csv`` -- 1 anodic peak on a linear charging
  background + seeded noise

Every model parameter, and the seed, comes from ``manifest.json`` next to
this script -- the single source the manual, the tests and this generator
share. The tests derive their expected values (peak potentials, ΔEp, E½,
baseline-corrected peak current) from the constants below rather than
hard-coding textbook numbers.

These are synthetic ALGORITHM-validation data: the peak shapes are
Gaussians, not a Nicholson-Shain current function. The peak SEPARATION is
set to the common reversible one-electron 25 °C approximation (59 mV) by
construction -- named accordingly, not asserted as a universal constant.

The data files are dedicated to the public domain under CC0 1.0; this
script is GPL-3.0-or-later.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((_HERE / "manifest.json").read_text(encoding="utf-8"))
_P = {name: entry["value"] for name, entry in MANIFEST["parameters"].items()}

# --- shared sweep geometry -------------------------------------------------
E_LOW = _P["e_low"]  # V
E_HIGH = _P["e_high"]  # V
STEP = _P["step"]  # V per sample  -> uniform, constant-rate
SCAN_RATE_V_PER_S = _P["scan_rate"]  # V/s  (documented; not stored in the CSV)

# --- reversible-couple model (25 °C, 1 e-, reversible approximation) ------
E_HALF_TRUE = _P["e_half"]  # V  -- midpoint potential
DELTA_EP_TRUE = _P["delta_ep"]  # V  -- 59 mV, the common reversible 25 °C approximation
EPA_TRUE = E_HALF_TRUE + DELTA_EP_TRUE / 2  # 0.2500 V, on the rising sweep
EPC_TRUE = E_HALF_TRUE - DELTA_EP_TRUE / 2  # 0.1910 V, on the falling sweep
PEAK_SIGMA = _P["peak_sigma"]  # V  -- Gaussian width of each wave
PEAK_AMPLITUDE_A = _P["peak_amplitude"]  # A  -- true faradaic peak current magnitude
FLAT_BACKGROUND_A = _P["flat_background"]  # A  -- small constant (double-layer) offset

# --- sloped-background fixture -------------------------------------------
# The slope is chosen so the RAW current extremum still lands near Epa (the
# faradaic peak is the global max of the rising sweep) while the background
# under the peak is a large fraction of the true peak current -- so raw !=
# baseline-corrected by a wide margin, but the raw extremum is not simply
# "the last sample".
SLOPE_A_PER_V = _P["background_slope"]  # A/V  -- linear charging current vs potential
BG_NOISE_A = _P["noise_sigma"]  # A  -- seeded Gaussian noise
NOISE_SEED = MANIFEST["seed"]

REVERSIBLE_FILE = "cv_reversible_couple.csv"
SLOPED_FILE = "cv_sloped_background.csv"


def _triangular_sweep(cycles: int, positive_first: bool = True) -> np.ndarray:
    """`cycles` complete cycles between E_LOW and E_HIGH at STEP, adjacent
    legs sharing the turning-point vertex (no duplicated row)."""
    n = round((E_HIGH - E_LOW) / STEP)
    rising = np.round(np.linspace(E_LOW, E_HIGH, n + 1), 10)
    falling = rising[::-1]
    first, second = (rising, falling) if positive_first else (falling, rising)
    legs = [first]
    for k in range(1, 2 * cycles):
        legs.append((second if k % 2 else first)[1:])
    return np.concatenate(legs)


def _gaussian(e: np.ndarray, center: float, amp: float, sigma: float) -> np.ndarray:
    return amp * np.exp(-((e - center) ** 2) / (2.0 * sigma**2))


def _rising_mask(e: np.ndarray) -> np.ndarray:
    d = np.gradient(e)
    return d > 0


def build_reversible() -> pd.DataFrame:
    e = _triangular_sweep(cycles=2, positive_first=True)
    rising = _rising_mask(e)
    current = np.full_like(e, FLAT_BACKGROUND_A)
    current += _gaussian(e, EPA_TRUE, PEAK_AMPLITUDE_A, PEAK_SIGMA) * rising
    current -= _gaussian(e, EPC_TRUE, PEAK_AMPLITUDE_A, PEAK_SIGMA) * (~rising)
    return pd.DataFrame({"Potential/V": e, "Current/A": current})


def build_sloped_background() -> pd.DataFrame:
    e = _triangular_sweep(cycles=1, positive_first=True)
    rising = _rising_mask(e)
    rng = np.random.default_rng(NOISE_SEED)
    background = SLOPE_A_PER_V * (e - E_LOW)
    faradaic = _gaussian(e, EPA_TRUE, PEAK_AMPLITUDE_A, PEAK_SIGMA) * rising
    noise = rng.normal(0.0, BG_NOISE_A, size=e.shape)
    return pd.DataFrame({"Potential/V": e, "Current/A": background + faradaic + noise})


def write(directory: Path = _HERE) -> list[Path]:
    """Write both datasets into ``directory`` and return their paths."""
    paths = [directory / REVERSIBLE_FILE, directory / SLOPED_FILE]
    build_reversible().to_csv(paths[0], index=False, lineterminator="\n")
    build_sloped_background().to_csv(paths[1], index=False, lineterminator="\n")
    return paths


def main() -> None:
    for path in write():
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
