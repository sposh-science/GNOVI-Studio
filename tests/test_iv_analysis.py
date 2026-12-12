"""modules.electrical.iv.fit_iv_linear (Issue #91): numerical accuracy,
SI unit conversion, both fit modes, uncertainties, unresolved slopes,
invalid data and sweep-direction detection.

Every expected value comes from somewhere other than the code under test:
worked by hand, `scipy.stats.linregress`, `numpy.linalg.lstsq`, a known
resistor, or a Monte Carlo spread of repeated fits."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from gnovi_plot.modules.electrical.iv import (
    FIT_ORDINARY,
    FIT_THROUGH_ORIGIN,
    R_SQUARED_CENTERED,
    R_SQUARED_UNCENTERED,
    RESISTANCE_DETERMINED,
    RESISTANCE_UNRESOLVED,
    RESISTANCE_ZERO_SLOPE,
    IdenticalVoltageError,
    InsufficientIVDataError,
    IVAnalysisError,
    current_to_si,
    fit_iv_linear,
    voltage_to_si,
)

# --- Hand-worked examples ----------------------------------------------------


def test_ordinary_fit_matches_a_hand_worked_example():
    """V = 0,1,2,3 V; I = 1,3,2,5 A. By hand: V̄ = 1.5, Ī = 2.75, Sxx = 5,
    Sxy = 5.5 -> G = 1.1 S, I0 = 1.1 A; residuals -0.1, 0.8, -1.3, 0.6 ->
    SSE = 2.7, s² = 1.35, σ_G = √(1.35/5), σ_I0 = √(1.35(1/4 + 2.25/5));
    SST = 8.75 -> R² = 1 - 2.7/8.75."""
    fit = fit_iv_linear([0, 1, 2, 3], [1, 3, 2, 5])
    assert fit.fit_mode == FIT_ORDINARY
    assert fit.n_points == 4 and fit.degrees_of_freedom == 2
    assert fit.conductance_s == pytest.approx(1.1, rel=1e-14)
    assert fit.offset_current_a == pytest.approx(1.1, rel=1e-14)
    assert fit.conductance_stderr_s == pytest.approx(math.sqrt(1.35 / 5), rel=1e-14)
    assert fit.offset_current_stderr_a == pytest.approx(math.sqrt(1.35 * (0.25 + 2.25 / 5)), rel=1e-14)
    assert fit.conductance_offset_covariance == pytest.approx(-1.5 * 1.35 / 5, rel=1e-14)
    assert fit.residual_std_a == pytest.approx(math.sqrt(1.35), rel=1e-14)
    assert fit.r_squared == pytest.approx(1 - 2.7 / 8.75, rel=1e-14)
    assert fit.r_squared_kind == R_SQUARED_CENTERED
    assert fit.resistance_status == RESISTANCE_DETERMINED
    assert fit.resistance_ohm == pytest.approx(1 / 1.1, rel=1e-14)
    assert fit.resistance_stderr_ohm == pytest.approx(math.sqrt(1.35 / 5) / 1.1**2, rel=1e-14)


def test_through_origin_fit_matches_a_hand_worked_example():
    """V = 1,2,3 V; I = 2,4,7 A. ΣVI = 31, ΣV² = 14 -> G = 31/14;
    SSE = ΣI² - (ΣVI)²/ΣV² = 69 - 961/14 = 5/14; dof = 2;
    σ_G = √((5/14)/2/14); uncentered R² = 1 - (5/14)/69."""
    fit = fit_iv_linear([1, 2, 3], [2, 4, 7], fit_mode=FIT_THROUGH_ORIGIN)
    assert fit.degrees_of_freedom == 2
    assert fit.conductance_s == pytest.approx(31 / 14, rel=1e-14)
    assert fit.offset_current_a is None
    assert fit.offset_current_stderr_a is None
    assert fit.conductance_offset_covariance is None
    assert fit.conductance_stderr_s == pytest.approx(math.sqrt(5 / 14 / 2 / 14), rel=1e-12)
    assert fit.r_squared == pytest.approx(1 - (5 / 14) / 69, rel=1e-12)
    assert fit.r_squared_kind == R_SQUARED_UNCENTERED
    assert fit.predicted_current_a([2.0])[0] == pytest.approx(2 * 31 / 14)


# --- Independent numerical references -----------------------------------------


def test_ordinary_fit_agrees_with_scipy_linregress_on_noisy_data():
    rng = np.random.default_rng(91)
    v = np.linspace(-0.5, 0.8, 137)
    i = 2.2e-4 * v + 3.0e-6 + rng.normal(0, 2e-6, v.size)
    fit = fit_iv_linear(v, i)
    ref = stats.linregress(v, i)
    assert fit.conductance_s == pytest.approx(ref.slope, rel=1e-12)
    assert fit.offset_current_a == pytest.approx(ref.intercept, rel=1e-10, abs=1e-18)
    assert fit.conductance_stderr_s == pytest.approx(ref.stderr, rel=1e-10)
    assert fit.offset_current_stderr_a == pytest.approx(ref.intercept_stderr, rel=1e-10)
    assert fit.r_squared == pytest.approx(ref.rvalue**2, rel=1e-12)


def test_through_origin_fit_agrees_with_numpy_lstsq_and_its_covariance():
    rng = np.random.default_rng(7)
    v = np.linspace(0.05, 2.0, 60)
    i = 3.3e-3 * v + rng.normal(0, 4e-5, v.size)
    fit = fit_iv_linear(v, i, fit_mode=FIT_THROUGH_ORIGIN)
    design = v[:, None]
    coeffs, sse, _rank, _sv = np.linalg.lstsq(design, i, rcond=None)
    variance = float(sse[0]) / (v.size - 1)
    covariance = variance * np.linalg.inv(design.T @ design)
    assert fit.conductance_s == pytest.approx(coeffs[0], rel=1e-12)
    assert fit.conductance_stderr_s == pytest.approx(math.sqrt(covariance[0, 0]), rel=1e-10)
    assert fit.r_squared == pytest.approx(1 - float(sse[0]) / float(i @ i), rel=1e-10)


@pytest.mark.parametrize(
    ("resistance", "voltage_unit", "current_unit", "v_max"),
    [
        (10.0, "V", "mA", 0.5),  # 10 Ω, up to 50 mA
        (1.0e3, "V", "mA", 1.0),  # 1 kΩ
        (4.7e3, "mV", "µA", 100.0),  # 4.7 kΩ, 100 mV sweep
        (1.0e6, "V", "µA", 5.0),  # 1 MΩ
        (1.0e9, "mV", "pA", 500.0),  # 1 GΩ, 500 mV -> 500 pA
        (1.0e10, "V", "pA", 1.0),  # 10 GΩ, 100 pA
    ],
)
def test_known_resistors_are_recovered_from_ideal_data(resistance, voltage_unit, current_unit, v_max):
    v_src = np.linspace(-v_max, v_max, 41)
    v_si = voltage_to_si(v_src, voltage_unit)
    i_src = (v_si / resistance) / current_to_si(1.0, current_unit)
    fit = fit_iv_linear(v_src, i_src, voltage_unit=voltage_unit, current_unit=current_unit)
    assert fit.resistance_status == RESISTANCE_DETERMINED
    assert fit.resistance_ohm == pytest.approx(resistance, rel=1e-10)
    assert fit.conductance_s == pytest.approx(1 / resistance, rel=1e-10)
    assert abs(fit.offset_current_a) < 1e-12 / resistance
    assert fit.r_squared == pytest.approx(1.0, abs=1e-12)


def test_a_noisy_resistor_is_recovered_within_its_reported_uncertainty():
    rng = np.random.default_rng(2026)
    true_r = 4.7e3
    v = np.linspace(-1.0, 1.0, 201)
    i = v / true_r + rng.normal(0, 1e-6, v.size)
    fit = fit_iv_linear(v, i)
    assert abs(fit.resistance_ohm - true_r) < 3 * fit.resistance_stderr_ohm
    assert fit.resistance_stderr_ohm / fit.resistance_ohm < 0.01


def test_standard_errors_match_the_spread_of_repeated_measurements():
    """Monte Carlo: over many noisy repeats of the same 1 kΩ measurement,
    the scatter of G must match the σ_G the fit reports, and (σ_G ≪ |G|)
    the scatter of R must match the first-order σ_R = σ_G/G²."""
    rng = np.random.default_rng(12345)
    v = np.linspace(-1.0, 1.0, 25)
    g_true = 1e-3
    gs, rs, g_errs, r_errs = [], [], [], []
    for _ in range(4000):
        fit = fit_iv_linear(v, g_true * v + 1e-6 + rng.normal(0, 5e-6, v.size))
        gs.append(fit.conductance_s)
        rs.append(fit.resistance_ohm)
        g_errs.append(fit.conductance_stderr_s)
        r_errs.append(fit.resistance_stderr_ohm)
    assert np.std(gs, ddof=1) == pytest.approx(np.sqrt(np.mean(np.square(g_errs))), rel=0.04)
    assert np.std(rs, ddof=1) == pytest.approx(np.sqrt(np.mean(np.square(r_errs))), rel=0.05)
    assert np.mean(gs) == pytest.approx(g_true, rel=1e-3)


def test_a_large_voltage_offset_does_not_lose_precision():
    """Centered sums: a 1 kV bias with a ±1 mV sweep and pA-scale currents
    would lose most digits to ΣV² - n·V̄² cancellation."""
    v = 1000.0 + np.linspace(-1e-3, 1e-3, 51)
    resistance = 1e9
    i = (v - 1000.0) / resistance + 5e-12
    fit = fit_iv_linear(v, i)
    assert fit.conductance_s == pytest.approx(1 / resistance, rel=1e-6)
    assert fit.resistance_ohm == pytest.approx(resistance, rel=1e-6)


# --- Units ---------------------------------------------------------------------


def test_the_same_measurement_in_different_units_gives_identical_si_results():
    rng = np.random.default_rng(3)
    v_si = np.linspace(-0.2, 0.2, 31)
    i_si = v_si / 2.5e4 + rng.normal(0, 5e-8, v_si.size)
    reference = fit_iv_linear(v_si, i_si)
    for v_unit, v_factor in (("mV", 1e3), ("µV", 1e6)):
        for i_unit, i_factor in (("mA", 1e3), ("µA", 1e6), ("nA", 1e9), ("pA", 1e12)):
            fit = fit_iv_linear(v_si * v_factor, i_si * i_factor, voltage_unit=v_unit, current_unit=i_unit)
            assert fit.conductance_s == pytest.approx(reference.conductance_s, rel=1e-12)
            assert fit.conductance_stderr_s == pytest.approx(reference.conductance_stderr_s, rel=1e-10)
            assert fit.offset_current_a == pytest.approx(reference.offset_current_a, rel=1e-9)
            assert fit.resistance_ohm == pytest.approx(reference.resistance_ohm, rel=1e-12)
            assert fit.r_squared == pytest.approx(reference.r_squared, rel=1e-12)


def test_unit_factors_and_micro_aliases():
    assert voltage_to_si(1.0, "mV") == pytest.approx(1e-3)
    assert voltage_to_si(1.0, "µV") == pytest.approx(1e-6)
    assert current_to_si(1.0, "nA") == pytest.approx(1e-9)
    assert current_to_si(1.0, "pA") == pytest.approx(1e-12)
    for alias in ("uA", "μA", "µA"):  # ASCII u, Greek mu, micro sign
        assert current_to_si(2.0, alias) == pytest.approx(2e-6)
    with pytest.raises(IVAnalysisError, match="Unknown unit"):
        current_to_si(1.0, "kA")
    with pytest.raises(IVAnalysisError, match="Unknown unit"):
        fit_iv_linear([0, 1], [0, 1], voltage_unit="volts")


# --- Window ----------------------------------------------------------------------


def test_window_selects_points_inclusively_in_source_units_in_either_order():
    v_mv = np.arange(-300.0, 301.0, 10.0)
    i_ua = np.where(np.abs(v_mv) <= 100.0, v_mv / 10.0, 1e3)  # nonlinear outside ±100 mV
    for window in ((-100.0, 100.0), (100.0, -100.0)):
        fit = fit_iv_linear(v_mv, i_ua, voltage_unit="mV", current_unit="µA", window=window)
        assert fit.n_points == 21  # -100 ... 100 inclusive
        assert fit.voltage_min_v == pytest.approx(-0.1)
        assert fit.voltage_max_v == pytest.approx(0.1)
        assert fit.resistance_ohm == pytest.approx(1e4, rel=1e-12)  # 10 mV/µA = 10 kΩ


def test_a_bound_typed_at_a_measured_voltage_keeps_that_point():
    """Bounds are inclusive and compared in the units they were typed in."""
    v = [0.0, 0.05, 0.1, 0.15]
    fit = fit_iv_linear(v, [0.0, 1.0, 2.0, 3.0], voltage_unit="mV", window=(0.0, 0.1))
    assert fit.n_points == 3


def test_a_non_finite_window_bound_is_rejected():
    with pytest.raises(IVAnalysisError, match="finite"):
        fit_iv_linear([0, 1, 2], [0, 1, 2], window=(0.0, float("nan")))


# --- Invalid and insufficient data ------------------------------------------------


def test_non_finite_values_are_dropped_and_counted():
    v = [0.0, 1.0, np.nan, 2.0, 3.0, np.inf, 4.0]
    i = [0.0, 1.0, 5.0, 2.0, -np.inf, 7.0, 4.0]
    fit = fit_iv_linear(v, i)
    assert fit.n_nonfinite_dropped == 3
    assert fit.n_points == 4
    assert fit.conductance_s == pytest.approx(1.0)


def test_mismatched_lengths_and_non_numeric_values_are_rejected():
    with pytest.raises(IVAnalysisError, match="different lengths"):
        fit_iv_linear([0, 1, 2], [0, 1])
    with pytest.raises(IVAnalysisError, match="numeric"):
        fit_iv_linear(["a", "b"], [0, 1])


@pytest.mark.parametrize(
    ("fit_mode", "voltages", "currents"),
    [
        (FIT_ORDINARY, [], []),
        (FIT_ORDINARY, [1.0], [2.0]),
        (FIT_ORDINARY, [1.0, np.nan], [2.0, 3.0]),
        (FIT_THROUGH_ORIGIN, [np.nan], [1.0]),
    ],
)
def test_too_few_points_raise_a_clear_error(fit_mode, voltages, currents):
    with pytest.raises(InsufficientIVDataError, match="needs at least"):
        fit_iv_linear(voltages, currents, fit_mode=fit_mode)


def test_a_window_with_too_few_points_names_the_window():
    with pytest.raises(InsufficientIVDataError, match="in the voltage window"):
        fit_iv_linear([0, 1, 2, 3], [0, 1, 2, 3], window=(0.5, 1.5))


def test_identical_voltages_raise_instead_of_dividing_by_zero():
    with pytest.raises(IdenticalVoltageError, match="same voltage"):
        fit_iv_linear([0.5, 0.5, 0.5], [1.0, 2.0, 3.0])
    with pytest.raises(IdenticalVoltageError, match="zero"):
        fit_iv_linear([0.0, 0.0], [1.0, 2.0], fit_mode=FIT_THROUGH_ORIGIN)


def test_an_unknown_fit_mode_is_rejected():
    with pytest.raises(IVAnalysisError, match="fit mode"):
        fit_iv_linear([0, 1], [0, 1], fit_mode="weighted")


# --- Zero, unresolved and undetermined slopes --------------------------------------


def test_a_zero_slope_gives_no_resistance_and_an_unavailable_r_squared():
    fit = fit_iv_linear([0.0, 1.0, 2.0, 3.0], [2e-6, 2e-6, 2e-6, 2e-6])
    assert fit.conductance_s == 0.0
    assert fit.resistance_status == RESISTANCE_ZERO_SLOPE
    assert fit.resistance_ohm is None and fit.resistance_stderr_ohm is None
    assert fit.r_squared is None  # Σ(I - Ī)² = 0: centered R² is undefined


def test_a_slope_buried_in_noise_is_reported_as_unresolved():
    rng = np.random.default_rng(5)
    v = np.linspace(-1, 1, 30)
    i = 1e-9 * v + rng.normal(0, 1e-6, v.size)
    fit = fit_iv_linear(v, i)
    assert abs(fit.conductance_s) < 2 * fit.conductance_stderr_s
    assert fit.conductance_resolved is False
    assert fit.resistance_status == RESISTANCE_UNRESOLVED
    assert fit.resistance_ohm is None and fit.resistance_stderr_ohm is None
    # G itself, and its uncertainty, are still reported.
    assert fit.conductance_stderr_s > 0


def test_an_exactly_determined_fit_reports_unavailable_uncertainty_not_zero():
    ordinary = fit_iv_linear([0.0, 1.0], [0.0, 2e-3])
    origin = fit_iv_linear([1.0], [2e-3], fit_mode=FIT_THROUGH_ORIGIN)
    for fit in (ordinary, origin):
        assert fit.degrees_of_freedom == 0
        assert fit.conductance_s == pytest.approx(2e-3)
        assert fit.conductance_stderr_s is None
        assert fit.residual_std_a is None
        assert fit.conductance_resolved is None  # cannot be judged
        assert fit.resistance_status == RESISTANCE_DETERMINED
        assert fit.resistance_ohm == pytest.approx(500.0)
        assert fit.resistance_stderr_ohm is None
    assert ordinary.offset_current_stderr_a is None


def test_a_perfect_fit_with_spare_points_has_a_genuine_zero_uncertainty():
    fit = fit_iv_linear([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    assert fit.degrees_of_freedom == 1
    assert fit.conductance_stderr_s == 0.0
    assert fit.conductance_resolved is True


def test_negative_conductance_and_resistance_keep_their_sign():
    v = np.linspace(0.0, 1.0, 11)
    fit = fit_iv_linear(v, 1e-3 - 2e-4 * v)
    assert fit.conductance_s == pytest.approx(-2e-4)
    assert fit.resistance_ohm == pytest.approx(-5e3)
    assert fit.resistance_status == RESISTANCE_DETERMINED


def test_no_infinite_or_nan_value_ever_reaches_the_result():
    fit = fit_iv_linear([0.0, 1.0, 2.0], [1.0, 1.0 + 1e-320, 1.0 + 2e-320])
    for value in fit.to_dict().values():
        if isinstance(value, float):
            assert math.isfinite(value)


# --- Sweep direction ----------------------------------------------------------------


def test_a_single_direction_sweep_is_not_flagged():
    v = np.linspace(-1, 1, 41)
    fit = fit_iv_linear(v, v / 100.0)
    assert fit.n_rising == 41 and fit.n_falling == 0
    assert not fit.sweep_directions_combined


def test_forward_and_reverse_branches_in_the_window_are_flagged():
    up = np.linspace(-1.0, 1.0, 41)
    v = np.concatenate([up, up[::-1][1:]])  # -1 -> +1 -> -1
    i = v / 100.0
    fit = fit_iv_linear(v, i, window=(-0.21, 0.21))
    assert fit.sweep_directions_combined
    assert fit.n_rising == 9 and fit.n_falling == 9
    assert fit.n_points == 18


def test_a_window_holding_only_one_branch_is_not_flagged():
    """An up-sweep 0 -> 1 V, then a separate segment at -1 to -0.5 V: a
    window inside the up-sweep holds rising points only."""
    v = np.concatenate([np.linspace(0.0, 1.0, 21), np.linspace(-1.0, -0.5, 11)])
    fit = fit_iv_linear(v, v / 10.0, window=(0.2, 0.8))
    assert not fit.sweep_directions_combined
    assert fit.n_falling == 0


def test_noise_on_a_stepped_sweep_is_not_mistaken_for_a_reversal():
    rng = np.random.default_rng(11)
    v = np.linspace(-1, 1, 101) + rng.normal(0, 1e-5, 101)
    fit = fit_iv_linear(v, v / 50.0)
    assert not fit.sweep_directions_combined


def test_a_constant_current_in_any_unit_is_an_exact_zero_slope():
    """3 µA × 1e-6 is not exact in binary floating point; the slope must
    still be exactly zero, not a rounding residue read as 'unresolved'."""
    fit = fit_iv_linear(np.linspace(-100, 100, 30), np.full(30, 3.0), voltage_unit="mV", current_unit="µA")
    assert fit.conductance_s == 0.0
    assert fit.offset_current_a == pytest.approx(3e-6)
    assert fit.resistance_status == RESISTANCE_ZERO_SLOPE
