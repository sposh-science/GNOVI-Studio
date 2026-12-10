"""Linear-region I–V analysis: a least-squares straight-line fit of current
against voltage inside a chosen voltage window, and the conductance and
resistance derived from its slope (Issue #91).

Two fit modes:

- ``"ordinary"``: I = G·V + I₀ (slope and offset current both fitted).
- ``"through_origin"``: I = G·V (the line is forced through zero; no I₀).

Everything is computed in SI units (V, A, S, Ω). Input values are given in
the source units the researcher chose (V, mV, µV; A, mA, µA, nA, pA) and
converted once, here.

Statistical model and its limits -- reported with every result, never
hidden:

- Ordinary least squares, assuming the voltages are exact and the current
  noise is independent with equal variance at every point. Standard errors
  come from the residual variance, s² = SSE / (n − p), with p = 2 fitted
  parameters (ordinary) or 1 (through origin).
- With no residual degrees of freedom (n = p: two points for an ordinary
  fit, one for a through-origin fit) the line is exact but its uncertainty
  is UNAVAILABLE -- reported as ``None``, never as zero.
- Resistance R = 1/G. Its standard error σ_R = σ_G / G² is a first-order
  (linearized) propagation, adequate only while σ_G is small compared with
  |G|; 1/G is skewed when it is not.
- The conductance counts as resolved from zero when |G| ≥ 2·σ_G
  (``UNRESOLVED_SIGMA_FACTOR``). An exactly zero, or an unresolved, slope
  gives no resistance: 1/G would be a huge, meaningless number.
- R² is centered, 1 − SSE / Σ(I − Ī)², for the ordinary fit, and
  uncentered, 1 − SSE / ΣI², for the through-origin fit (the conventional
  definition for a model without an intercept). The two are not
  comparable with each other.
- Negative G and R are kept with their sign.
- R is a two-terminal resistance: it includes contact and lead
  resistance, and it is not resistivity or conductivity (those need the
  sample geometry).

No Qt, no Matplotlib, no Dataset: plain arrays in, a plain dataclass out.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from gnovi_plot.analysis.cycles import carried_step_directions

FIT_ORDINARY = "ordinary"
FIT_THROUGH_ORIGIN = "through_origin"
FIT_MODES = (FIT_ORDINARY, FIT_THROUGH_ORIGIN)

# Source units -> factor to SI. The canonical micro prefix is MICRO SIGN
# (U+00B5); GREEK SMALL LETTER MU (U+03BC) and an ASCII "u" are accepted as
# aliases, since both turn up in instrument files and typed input.
VOLTAGE_UNITS: dict[str, float] = {"V": 1.0, "mV": 1e-3, "µV": 1e-6}
CURRENT_UNITS: dict[str, float] = {"A": 1.0, "mA": 1e-3, "µA": 1e-6, "nA": 1e-9, "pA": 1e-12}
_MICRO_ALIASES = ("μ", "u")

# |G| must be at least this many standard errors from zero for the
# conductance to count as resolved (and a resistance to be reported).
UNRESOLVED_SIGMA_FACTOR = 2.0

RESISTANCE_DETERMINED = "determined"
RESISTANCE_ZERO_SLOPE = "zero_slope"
RESISTANCE_UNRESOLVED = "unresolved"

R_SQUARED_CENTERED = "centered"
R_SQUARED_UNCENTERED = "uncentered"


class IVAnalysisError(ValueError):
    """The I–V data or settings cannot produce a fit; the message says why."""


class InsufficientIVDataError(IVAnalysisError):
    """Too few usable points (after dropping non-finite values and
    applying the voltage window) for the chosen fit mode."""


class IdenticalVoltageError(IVAnalysisError):
    """Every selected point has the same voltage (or, for a through-origin
    fit, every voltage is zero), so no slope can be determined."""


def canonical_unit(unit: str, units: dict[str, float]) -> str:
    """`unit` normalized to its canonical spelling in `units` (accepting the
    micro-prefix aliases); raises `IVAnalysisError` for an unknown unit."""
    candidate = unit.strip() if isinstance(unit, str) else unit
    if isinstance(candidate, str):
        for alias in _MICRO_ALIASES:
            if candidate.startswith(alias):
                candidate = "µ" + candidate[len(alias) :]
                break
    if candidate not in units:
        raise IVAnalysisError(f"Unknown unit {unit!r}; expected one of: {', '.join(units)}.")
    return candidate


def voltage_to_si(values, unit: str) -> np.ndarray:
    return np.asarray(values, dtype=float) * VOLTAGE_UNITS[canonical_unit(unit, VOLTAGE_UNITS)]


def current_to_si(values, unit: str) -> np.ndarray:
    return np.asarray(values, dtype=float) * CURRENT_UNITS[canonical_unit(unit, CURRENT_UNITS)]


@dataclass
class IVLinearFit:
    """The numbers one linear I–V fit produced, all in SI units. A value
    that could not be determined is ``None`` -- never zero, NaN or inf --
    so it survives JSON and can't be mistaken for a measurement. Which
    points were fitted is fully defined by the source data plus the
    recorded window, so they are not stored again here."""

    fit_mode: str
    n_points: int
    n_nonfinite_dropped: int
    degrees_of_freedom: int
    voltage_min_v: float
    voltage_max_v: float
    conductance_s: float
    conductance_stderr_s: float | None
    offset_current_a: float | None
    offset_current_stderr_a: float | None
    conductance_offset_covariance: float | None
    conductance_resolved: bool | None
    resistance_status: str
    resistance_ohm: float | None
    resistance_stderr_ohm: float | None
    r_squared: float | None
    r_squared_kind: str
    residual_std_a: float | None
    n_rising: int
    n_falling: int

    @property
    def sweep_directions_combined(self) -> bool:
        """True when the window holds points from both a rising and a
        falling voltage sweep, so forward and reverse branches (and any
        hysteresis between them) were fitted together."""
        return self.n_rising > 0 and self.n_falling > 0

    def predicted_current_a(self, voltage_v) -> np.ndarray:
        """The fitted line's current (A) at `voltage_v` (V)."""
        offset = self.offset_current_a if self.offset_current_a is not None else 0.0
        return self.conductance_s * np.asarray(voltage_v, dtype=float) + offset

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "IVLinearFit":
        return cls(**data)


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _sweep_direction_counts(voltage: np.ndarray, selected: np.ndarray) -> tuple[int, int]:
    """How many selected points were measured while the voltage was rising
    and how many while it was falling, judged from the whole finite sweep
    in acquisition order (so a turning point just outside the window still
    counts). A point's direction is that of the step leading into it; the
    first point takes the direction of the first step. Shares its noise
    handling with CV sweep segmentation (`carried_step_directions`)."""
    if voltage.size < 2:
        return 0, 0
    steps = carried_step_directions(voltage)
    point_direction = np.empty(voltage.size, dtype=int)
    point_direction[0] = steps[0]
    point_direction[1:] = steps
    chosen = point_direction[selected]
    return int(np.count_nonzero(chosen > 0)), int(np.count_nonzero(chosen < 0))


def fit_iv_linear(
    voltage: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
    *,
    voltage_unit: str = "V",
    current_unit: str = "A",
    window: tuple[float, float] | None = None,
    fit_mode: str = FIT_ORDINARY,
) -> IVLinearFit:
    """Fit current against voltage inside `window` and derive G and R.

    `voltage`/`current` are equal-length, in acquisition order, in
    `voltage_unit`/`current_unit`. Pairs where either value is non-finite
    (NaN, ±inf) are dropped and counted. `window` is ``(V₁, V₂)`` in
    `voltage_unit`, inclusive, in either order; ``None`` uses every point.
    Bounds and data are compared in the source units, as typed, so a
    bound typed exactly at a measured voltage includes that point.

    Raises `InsufficientIVDataError` / `IdenticalVoltageError` (both
    `IVAnalysisError`) with a message suitable for the researcher.
    """
    if fit_mode not in FIT_MODES:
        raise IVAnalysisError(f"Unknown fit mode {fit_mode!r}; expected one of: {', '.join(FIT_MODES)}.")
    voltage_scale = VOLTAGE_UNITS[canonical_unit(voltage_unit, VOLTAGE_UNITS)]
    current_scale = CURRENT_UNITS[canonical_unit(current_unit, CURRENT_UNITS)]
    try:
        v_src = np.asarray(voltage, dtype=float).ravel()
        i_src = np.asarray(current, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise IVAnalysisError("Voltage and current must be numeric.") from exc
    if v_src.shape != i_src.shape:
        raise IVAnalysisError(
            f"Voltage and current have different lengths ({v_src.size} and {i_src.size})."
        )

    finite = np.isfinite(v_src) & np.isfinite(i_src)
    n_nonfinite = int(np.count_nonzero(~finite))
    v_finite = v_src[finite]
    i_finite = i_src[finite]

    if window is None:
        in_window = np.ones(v_finite.size, dtype=bool)
    else:
        low, high = (float(window[0]), float(window[1]))
        if not (math.isfinite(low) and math.isfinite(high)):
            raise IVAnalysisError("The voltage window bounds must be finite numbers.")
        low, high = min(low, high), max(low, high)
        in_window = (v_finite >= low) & (v_finite <= high)

    v = v_finite[in_window] * voltage_scale
    i = i_finite[in_window] * current_scale
    n = int(v.size)
    n_params = 2 if fit_mode == FIT_ORDINARY else 1
    where = "in the voltage window" if window is not None else "with finite voltage and current"
    if n < n_params:
        raise InsufficientIVDataError(
            f"{n} point(s) {where}; a {'linear' if n_params == 2 else 'through-origin'} fit "
            f"needs at least {n_params}."
        )

    if fit_mode == FIT_ORDINARY:
        if np.all(v == v[0]):
            raise IdenticalVoltageError(
                "Every selected point has the same voltage, so no slope can be determined."
            )
        # Centered sums: numerically stable even for a large voltage offset
        # or very small currents (no ΣV² − n·V̄² cancellation).
        v_mean = float(v.mean())
        i_mean = float(i.mean())
        dv = v - v_mean
        di = i - i_mean
        s_vv = float(dv @ dv)
        if np.all(i == i[0]):
            # A constant current has an exactly zero slope; computing it
            # would leave rounding residue (~1e-17) that reads as a tiny,
            # "unresolved" conductance instead.
            conductance, offset, i_mean, di = 0.0, float(i[0]), float(i[0]), np.zeros_like(i)
        else:
            conductance = float(dv @ di) / s_vv
            offset = i_mean - conductance * v_mean
        residuals = i - (conductance * v + offset)
        total = float(di @ di)
        r_squared_kind = R_SQUARED_CENTERED
    else:
        s_vv = float(v @ v)
        if s_vv == 0.0:
            raise IdenticalVoltageError(
                "Every selected voltage is zero, so a line through the origin has no slope."
            )
        conductance = float(v @ i) / s_vv
        offset = None
        residuals = i - conductance * v
        total = float(i @ i)
        r_squared_kind = R_SQUARED_UNCENTERED

    sse = float(residuals @ residuals)
    dof = n - n_params
    if dof > 0:
        variance = sse / dof
        conductance_stderr = math.sqrt(variance / s_vv)
        residual_std = math.sqrt(variance)
        if fit_mode == FIT_ORDINARY:
            offset_stderr = math.sqrt(variance * (1.0 / n + v_mean**2 / s_vv))
            covariance = -v_mean * variance / s_vv
        else:
            offset_stderr = covariance = None
    else:
        conductance_stderr = offset_stderr = covariance = residual_std = None

    r_squared = 1.0 - sse / total if total > 0.0 else None

    if conductance_stderr is None:
        resolved = None
    else:
        resolved = abs(conductance) >= UNRESOLVED_SIGMA_FACTOR * conductance_stderr
    if conductance == 0.0:
        status, resistance, resistance_stderr = RESISTANCE_ZERO_SLOPE, None, None
    elif resolved is False:
        status, resistance, resistance_stderr = RESISTANCE_UNRESOLVED, None, None
    else:
        status = RESISTANCE_DETERMINED
        resistance = _finite_or_none(1.0 / conductance)
        resistance_stderr = (
            _finite_or_none(conductance_stderr / conductance**2) if conductance_stderr is not None else None
        )
        if resistance is None:  # 1/G overflowed: G is subnormal-small
            status, resistance_stderr = RESISTANCE_ZERO_SLOPE, None

    n_rising, n_falling = _sweep_direction_counts(v_finite, in_window)
    return IVLinearFit(
        fit_mode=fit_mode,
        n_points=n,
        n_nonfinite_dropped=n_nonfinite,
        degrees_of_freedom=dof,
        voltage_min_v=float(v.min()),
        voltage_max_v=float(v.max()),
        conductance_s=conductance,
        conductance_stderr_s=conductance_stderr,
        offset_current_a=offset,
        offset_current_stderr_a=offset_stderr,
        conductance_offset_covariance=covariance,
        conductance_resolved=resolved,
        resistance_status=status,
        resistance_ohm=resistance,
        resistance_stderr_ohm=resistance_stderr,
        r_squared=r_squared,
        r_squared_kind=r_squared_kind,
        residual_std_a=residual_std,
        n_rising=n_rising,
        n_falling=n_falling,
    )
