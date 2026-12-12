"""GNOVI's native electrical analysis: linear-region I–V fitting, giving
conductance and two-terminal resistance with their uncertainties (Issue
#91) -- pure NumPy code, no Qt, no Matplotlib, no GUI.

Not part of this module yet: differential conductance (dI/dV), nonlinear
models (diode, Schottky, space-charge-limited, power law), conductivity or
resistivity (these need sample geometry), Arrhenius and dielectric
analysis.

A thin re-export of the public API; the implementation lives in the
submodules.
"""

from __future__ import annotations

from gnovi_plot.modules.electrical.iv import (
    CURRENT_UNITS,
    FIT_MODES,
    FIT_ORDINARY,
    FIT_THROUGH_ORIGIN,
    RESISTANCE_DETERMINED,
    RESISTANCE_UNRESOLVED,
    RESISTANCE_ZERO_SLOPE,
    UNRESOLVED_SIGMA_FACTOR,
    VOLTAGE_UNITS,
    IdenticalVoltageError,
    InsufficientIVDataError,
    IVAnalysisError,
    IVLinearFit,
    current_to_si,
    fit_iv_linear,
    voltage_to_si,
)
from gnovi_plot.modules.electrical.results import (
    OPERATION_IV_LINEAR_FIT,
    IVAnalysisResult,
    build_iv_analysis_result,
    format_quantity,
)

__all__ = [
    "CURRENT_UNITS",
    "FIT_MODES",
    "FIT_ORDINARY",
    "FIT_THROUGH_ORIGIN",
    "RESISTANCE_DETERMINED",
    "RESISTANCE_UNRESOLVED",
    "RESISTANCE_ZERO_SLOPE",
    "UNRESOLVED_SIGMA_FACTOR",
    "VOLTAGE_UNITS",
    "IdenticalVoltageError",
    "InsufficientIVDataError",
    "IVAnalysisError",
    "IVLinearFit",
    "current_to_si",
    "fit_iv_linear",
    "voltage_to_si",
    "OPERATION_IV_LINEAR_FIT",
    "IVAnalysisResult",
    "build_iv_analysis_result",
    "format_quantity",
]
