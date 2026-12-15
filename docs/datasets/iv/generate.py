# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic synthetic current-voltage (I–V) sweeps.

Run ``python docs/datasets/iv/generate.py`` to (re)write:

* ``iv_ohmic_resistor.csv``   -- I = V/R + I₀, swept 0 → +V → −V → 0 (mA)
* ``iv_nonohmic_device.csv``  -- I = G₀·V + k·V³, swept −V → +V (µA)

The resistor file contains both sweep directions, so a fit over all of it
combines forward and reverse sweeps. The non-ohmic device is linear only
near 0 V, where its conductance approaches G₀; a fit over the whole sweep
does not describe it.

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

RESISTOR_FILE = "iv_ohmic_resistor.csv"
DEVICE_FILE = "iv_nonohmic_device.csv"

# True values in SI units, for comparison with GNOVI's SI results.
resistance_ohm = _P["resistance"]
conductance_s = 1.0 / _P["resistance"]
offset_current_a = _P["resistor_offset_current"] * 1e-3
device_g0_s = _P["device_g0"]


def _ramp(start: float, stop: float, step: float) -> np.ndarray:
    n = round(abs(stop - start) / step)
    return np.linspace(start, stop, n + 1)


def resistor_voltage() -> np.ndarray:
    """0 → +Vmax → −Vmax → 0, adjacent legs sharing their end points."""
    v, step = _P["resistor_v_max"], _P["resistor_v_step"]
    legs = [_ramp(0.0, v, step), _ramp(v, -v, step)[1:], _ramp(-v, 0.0, step)[1:]]
    return np.round(np.concatenate(legs), 6)


def device_voltage() -> np.ndarray:
    v = _P["device_v_max"]
    return np.round(_ramp(-v, v, _P["device_v_step"]), 6)


def build() -> dict[str, tuple[list[str], np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(MANIFEST["seed"])
    v_r = resistor_voltage()
    i_r_ma = v_r / _P["resistance"] * 1e3 + _P["resistor_offset_current"]
    i_r_ma = i_r_ma + rng.normal(0.0, _P["resistor_noise"], size=v_r.shape)
    v_d = device_voltage()
    i_d_ua = (_P["device_g0"] * v_d + _P["device_k"] * v_d**3) * 1e6
    i_d_ua = i_d_ua + rng.normal(0.0, _P["device_noise"], size=v_d.shape)
    return {
        RESISTOR_FILE: (["Voltage (V)", "Current (mA)"], v_r, i_r_ma),
        DEVICE_FILE: (["Voltage (V)", "Current (µA)"], v_d, i_d_ua),
    }


def write(directory: Path = _HERE) -> list[Path]:
    """Write both sweeps into ``directory`` and return their paths."""
    paths = []
    for name, (header, v, i) in build().items():
        lines = [",".join(header)] + [f"{a:.4f},{b:.6g}" for a, b in zip(v, i)]
        path = directory / name
        path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        paths.append(path)
    return paths


def main() -> None:
    for path in write():
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
