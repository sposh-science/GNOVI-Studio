"""The I–V linear-fit analysis result (Issue #91): an `AnalysisResult`
subclass holding one `IVLinearFit` plus the settings it was computed with,
so it can be shown in Results/History, saved in a project and recomputed
identically.

`AnalysisResult.parameters` records exactly what the fit ran with:
``{"fit_mode", "voltage_unit", "current_unit", "voltage_axis": "x" | "y",
"window": [low, high] (in voltage_unit) | None, "unresolved_sigma_factor"}``.
`voltage_axis` says which plotted column is the voltage, so `x_column`/
`y_column` (inherited) keep their usual meaning.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from gnovi_plot.analysis.results import ENGINE_GNOVI, AnalysisResult, ResidualData, register_result_kind
from gnovi_plot.core.app_info import __version__ as _APP_VERSION
from gnovi_plot.modules.electrical.iv import (
    CURRENT_UNITS,
    FIT_ORDINARY,
    RESISTANCE_DETERMINED,
    RESISTANCE_UNRESOLVED,
    RESISTANCE_ZERO_SLOPE,
    UNRESOLVED_SIGMA_FACTOR,
    VOLTAGE_UNITS,
    IVLinearFit,
    canonical_unit,
)

OPERATION_IV_LINEAR_FIT = "iv_linear_fit"

UNAVAILABLE = "unavailable"

_PREFIXES = {-12: "p", -9: "n", -6: "µ", -3: "m", 0: "", 3: "k", 6: "M", 9: "G", 12: "T"}

UNCERTAINTY_BASIS = (
    "Least-squares standard errors (exact voltages; independent, equal-variance "
    "current noise). σ_R = σ_G/G² is a first-order approximation."
)
RESISTANCE_TYPE = "Two-terminal: includes contact and lead resistance; not resistivity."


def format_quantity(value: float | None, unit: str, stderr: float | None = None, *, with_stderr: bool = True) -> str:
    """`value` (SI) with an engineering prefix, e.g. 1000.12 Ω with a
    standard error of 3.1 Ω is ``"1.00012 ± 0.0031 kΩ"`` -- value and
    standard error share one prefix. A missing value gives ``"—"``; a missing standard error is
    written out as ``"± unavailable"`` (when `with_stderr`), never omitted
    or shown as zero."""
    if value is None:
        return "—"
    reference = abs(value) if value != 0 else abs(stderr or 0.0)
    exponent = 0
    if reference > 0:
        exponent = int(math.floor(math.log10(reference) / 3) * 3)
        exponent = max(-12, min(12, exponent))
    scale = 10.0**exponent
    text = f"{value / scale:.6g}"
    if with_stderr:
        text += f" ± {stderr / scale:.2g}" if stderr is not None else f" ± {UNAVAILABLE}"
    return f"{text} {_PREFIXES[exponent]}{unit}"


def _format_window(window: list | tuple | None, unit: str) -> str:
    if window is None:
        return "Full range"
    low, high = window
    return f"{low:g} to {high:g} {unit}"


@register_result_kind
@dataclass
class IVAnalysisResult(AnalysisResult):
    """One linear I–V fit against a panel's data (see `modules.electrical.
    iv.fit_iv_linear`): conductance, offset current, resistance and their
    uncertainties, in SI units."""

    kind: ClassVar[str] = "iv_linear"

    fit: IVLinearFit

    # --- settings recorded in `parameters` --------------------------------

    @property
    def voltage_unit(self) -> str:
        return self.parameters.get("voltage_unit", "V")

    @property
    def current_unit(self) -> str:
        return self.parameters.get("current_unit", "A")

    @property
    def voltage_axis(self) -> str:
        return self.parameters.get("voltage_axis", "x")

    @property
    def window(self) -> tuple[float, float] | None:
        window = self.parameters.get("window")
        return (float(window[0]), float(window[1])) if window is not None else None

    # --- interpretation ---------------------------------------------------

    def notes(self) -> list[str]:
        """Plain-language cautions that apply to THIS fit -- shown in
        Results and included in the copied report."""
        fit = self.fit
        notes: list[str] = []
        if fit.sweep_directions_combined:
            notes.append(
                f"Forward and reverse sweep points are combined ({fit.n_rising} rising, "
                f"{fit.n_falling} falling); any hysteresis between them is averaged into one line."
            )
        if fit.resistance_status == RESISTANCE_UNRESOLVED:
            notes.append(
                f"The conductance is not resolved from zero (|G| < {UNRESOLVED_SIGMA_FACTOR:g}σ_G), "
                "so no resistance is reported."
            )
        elif fit.resistance_status == RESISTANCE_ZERO_SLOPE:
            notes.append("The slope is zero, so no resistance is reported.")
        if fit.degrees_of_freedom == 0:
            notes.append(
                "The line passes exactly through every point (no residual degrees of freedom), "
                "so its uncertainties are unavailable and whether G differs from zero cannot be judged."
            )
        if fit.conductance_s < 0:
            notes.append(
                "G and R are negative: current falls as voltage rises in this window. This can be "
                "negative differential resistance, but check the sign convention and the "
                "voltage/current column assignment first."
            )
        if fit.n_nonfinite_dropped:
            notes.append(f"{fit.n_nonfinite_dropped} point(s) with non-finite values were ignored.")
        return notes

    # --- display contract -------------------------------------------------

    def summary(self) -> str:
        if self.fit.resistance_status == RESISTANCE_DETERMINED:
            return f"I–V linear fit: R = {format_quantity(self.fit.resistance_ohm, 'Ω', with_stderr=False)}"
        return "I–V linear fit: R not determined"

    def details(self) -> list[tuple[str, str]]:
        fit = self.fit
        ordinary = fit.fit_mode == FIT_ORDINARY
        if fit.resistance_status == RESISTANCE_DETERMINED:
            resistance = format_quantity(fit.resistance_ohm, "Ω", fit.resistance_stderr_ohm)
        elif fit.resistance_status == RESISTANCE_UNRESOLVED:
            resistance = f"Not determined (G not resolved from zero at {UNRESOLVED_SIGMA_FACTOR:g}σ)"
        else:
            resistance = "Not determined (zero slope)"
        if fit.r_squared is None:
            r_squared = UNAVAILABLE.capitalize()
        else:
            r_squared = f"{fit.r_squared:.6f} ({fit.r_squared_kind})"
        sweep = (
            f"Combined: {fit.n_rising} rising, {fit.n_falling} falling"
            if fit.sweep_directions_combined
            else "Single direction"
        )
        rows = [
            ("Model", "I = G·V + I₀" if ordinary else "I = G·V (through origin)"),
            ("Voltage window", _format_window(self.parameters.get("window"), self.voltage_unit)),
            ("Points used", str(fit.n_points)),
            ("Units", f"{self.voltage_unit}, {self.current_unit} (computed in V, A)"),
            ("Conductance G", format_quantity(fit.conductance_s, "S", fit.conductance_stderr_s)),
            (
                "Offset current I₀",
                format_quantity(fit.offset_current_a, "A", fit.offset_current_stderr_a)
                if ordinary
                else "Fixed at 0",
            ),
            ("Resistance R", resistance),
            ("R²", r_squared),
            ("Residual std. dev.", format_quantity(fit.residual_std_a, "A", with_stderr=False)
             if fit.residual_std_a is not None else UNAVAILABLE.capitalize()),
            ("Degrees of freedom", str(fit.degrees_of_freedom)),
            ("Sweep direction", sweep),
            ("Uncertainty basis", UNCERTAINTY_BASIS),
            ("Resistance type", RESISTANCE_TYPE),
        ]
        rows.extend(("Note", note) for note in self.notes())
        return rows

    # --- residuals --------------------------------------------------------

    def supports_residuals(self) -> bool:
        return True

    def residual_window_subtitle(self) -> str:
        return "I–V linear fit"

    def residual_x_range(self) -> tuple[float, float] | None:
        if self.voltage_axis == "x" and self.window is not None:
            return min(self.window), max(self.window)
        return None

    def residual_axis_labels(self) -> tuple[str, str]:
        voltage_column, current_column = (
            (self.x_column, self.y_column) if self.voltage_axis == "x" else (self.y_column, self.x_column)
        )
        return voltage_column, f"Residual ({current_column})"

    def compute_residuals(self, x, y) -> ResidualData:
        """Observed minus fitted current, in the source current unit, for
        the points of `(x, y)` inside the recorded voltage window -- the
        points this fit actually describes -- against voltage, whichever
        axis the voltage was plotted on."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        voltage, current = (x, y) if self.voltage_axis == "x" else (y, x)
        keep = np.isfinite(voltage) & np.isfinite(current)
        if self.window is not None:
            low, high = min(self.window), max(self.window)
            keep &= (voltage >= low) & (voltage <= high)
        v_scale = VOLTAGE_UNITS[canonical_unit(self.voltage_unit, VOLTAGE_UNITS)]
        i_scale = CURRENT_UNITS[canonical_unit(self.current_unit, CURRENT_UNITS)]
        fitted = self.fit.predicted_current_a(voltage[keep] * v_scale) / i_scale
        observed = current[keep]
        return ResidualData(x=voltage[keep], observed=observed, fitted=fitted, residuals=observed - fitted)

    # --- persistence ------------------------------------------------------

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["fit"] = self.fit.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "IVAnalysisResult":
        row_range = data.get("row_range")
        return cls(
            source_dataset_id=data["source_dataset_id"],
            source_dataset_name=data.get("source_dataset_name"),
            source_series_id=data.get("source_series_id"),
            source_series_label=data.get("source_series_label"),
            x_column=data["x_column"],
            y_column=data["y_column"],
            row_range=tuple(row_range) if row_range is not None else None,
            source_panel_id=data.get("source_panel_id"),
            result_id=data.get("result_id") or uuid.uuid4().hex,
            engine=data.get("engine", ENGINE_GNOVI),
            engine_version=data.get("engine_version"),
            operation=data.get("operation", OPERATION_IV_LINEAR_FIT),
            parameters=dict(data.get("parameters", {})),
            fit=IVLinearFit.from_dict(data["fit"]),
        )


def build_iv_analysis_result(
    *,
    source_dataset_id: str,
    x_column: str,
    y_column: str,
    fit: IVLinearFit,
    voltage_unit: str,
    current_unit: str,
    voltage_axis: str = "x",
    window: tuple[float, float] | None = None,
    source_dataset_name: str | None = None,
    source_series_id: str | None = None,
    source_series_label: str | None = None,
    row_range: tuple[int, int] | None = None,
    source_panel_id: str | None = None,
) -> IVAnalysisResult:
    """A fresh `IVAnalysisResult` for an already-computed `fit`, recording
    the settings it ran with. `window` is stored in `voltage_unit`, as the
    researcher entered it (sorted low to high)."""
    if voltage_axis not in ("x", "y"):
        raise ValueError(f"voltage_axis must be 'x' or 'y', not {voltage_axis!r}")
    stored_window = None
    if window is not None:
        low, high = float(window[0]), float(window[1])
        stored_window = [min(low, high), max(low, high)]
    return IVAnalysisResult(
        source_dataset_id=source_dataset_id,
        source_dataset_name=source_dataset_name,
        source_series_id=source_series_id,
        source_series_label=source_series_label,
        x_column=x_column,
        y_column=y_column,
        row_range=row_range,
        source_panel_id=source_panel_id,
        result_id=uuid.uuid4().hex,
        engine=ENGINE_GNOVI,
        engine_version=_APP_VERSION,
        operation=OPERATION_IV_LINEAR_FIT,
        parameters={
            "fit_mode": fit.fit_mode,
            "voltage_unit": canonical_unit(voltage_unit, VOLTAGE_UNITS),
            "current_unit": canonical_unit(current_unit, CURRENT_UNITS),
            "voltage_axis": voltage_axis,
            "window": stored_window,
            "unresolved_sigma_factor": UNRESOLVED_SIGMA_FACTOR,
        },
        fit=fit,
    )
