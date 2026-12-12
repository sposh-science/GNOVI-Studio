"""modules.electrical.results.IVAnalysisResult (Issue #91): recorded
settings, the Results display (units, unavailable uncertainties, R² kind,
interpretation notes), residuals, JSON round trip, registry dispatch and
reproducibility."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gnovi_plot.analysis.results import ENGINE_GNOVI, result_from_dict
from gnovi_plot.core.app_info import __version__ as APP_VERSION
from gnovi_plot.modules.electrical.iv import FIT_THROUGH_ORIGIN, fit_iv_linear
from gnovi_plot.modules.electrical.results import (
    OPERATION_IV_LINEAR_FIT,
    IVAnalysisResult,
    build_iv_analysis_result,
    format_quantity,
)

_V_MV = np.linspace(-100.0, 100.0, 21)
_I_UA = _V_MV / 4.7 + np.array([0.02, -0.01] * 10 + [0.0])  # ~4.7 kΩ


def _result(v=_V_MV, i=_I_UA, *, fit_mode="ordinary", window=(-50.0, 50.0), voltage_axis="x"):
    fit = fit_iv_linear(v, i, voltage_unit="mV", current_unit="µA", window=window, fit_mode=fit_mode)
    return build_iv_analysis_result(
        source_dataset_id="dataset-1",
        source_dataset_name="sample A",
        x_column="V (mV)" if voltage_axis == "x" else "I (uA)",
        y_column="I (uA)" if voltage_axis == "x" else "V (mV)",
        fit=fit,
        voltage_unit="mV",
        current_unit="uA",
        voltage_axis=voltage_axis,
        window=None if window is None else (window[1], window[0]),
        source_series_id="series-1",
        source_panel_id="panel-1",
    )


def _row(result, label):
    values = [value for name, value in result.details() if name == label]
    assert values, f"no {label!r} row"
    return values[0]


def test_build_records_the_settings_the_fit_ran_with():
    result = _result()
    assert result.kind == "iv_linear"
    assert result.engine == ENGINE_GNOVI
    assert result.engine_version == APP_VERSION
    assert result.operation == OPERATION_IV_LINEAR_FIT
    assert result.parameters == {
        "fit_mode": "ordinary",
        "voltage_unit": "mV",
        "current_unit": "µA",  # alias "uA" stored canonically
        "voltage_axis": "x",
        "window": [-50.0, 50.0],  # sorted low to high
        "unresolved_sigma_factor": 2.0,
    }


def test_build_rejects_an_unknown_voltage_axis():
    fit = fit_iv_linear([0, 1, 2], [0, 1, 2])
    with pytest.raises(ValueError, match="voltage_axis"):
        build_iv_analysis_result(
            source_dataset_id="d", x_column="a", y_column="b", fit=fit,
            voltage_unit="V", current_unit="A", voltage_axis="z",
        )


def test_format_quantity_uses_engineering_prefixes_and_never_hides_a_missing_uncertainty():
    assert format_quantity(4700.0, "Ω", 12.0) == "4.7 ± 0.012 kΩ"
    assert format_quantity(2.5e-10, "S", 3e-12) == "250 ± 3 pS"
    assert format_quantity(-5000.0, "Ω", None) == "-5 ± unavailable kΩ"
    assert format_quantity(1.0e-3, "A", with_stderr=False) == "1 mA"
    assert format_quantity(None, "Ω") == "—"
    assert format_quantity(0.0, "A", 2e-9) == "0 ± 2 nA"


def test_details_show_value_uncertainty_r_squared_kind_and_the_limitations():
    result = _result()
    assert result.summary().startswith("I–V linear fit: R = ")
    assert _row(result, "Model") == "I = G·V + I₀"
    assert _row(result, "Voltage window") == "-50 to 50 mV"
    assert _row(result, "Points used") == "11"
    assert _row(result, "Units") == "mV, µA (computed in V, A)"
    assert _row(result, "Resistance R").endswith("kΩ")
    assert " ± " in _row(result, "Resistance R")
    assert "(centered)" in _row(result, "R²")
    assert "first-order" in _row(result, "Uncertainty basis")
    assert "Two-terminal" in _row(result, "Resistance type")


def test_through_origin_details_say_so_and_label_r_squared_uncentered():
    result = _result(fit_mode=FIT_THROUGH_ORIGIN)
    assert _row(result, "Model") == "I = G·V (through origin)"
    assert _row(result, "Offset current I₀") == "Fixed at 0"
    assert "(uncentered)" in _row(result, "R²")


def test_unavailable_uncertainty_is_written_out_not_shown_as_zero():
    result = _result(v=[0.0, 10.0], i=[0.0, 2.0], window=None)
    assert result.fit.degrees_of_freedom == 0
    assert "± unavailable" in _row(result, "Conductance G")
    assert "± unavailable" in _row(result, "Resistance R")
    assert _row(result, "Residual std. dev.") == "Unavailable"
    assert any("uncertainties are unavailable" in n for n in result.notes())


def test_unresolved_and_zero_slopes_explain_why_there_is_no_resistance():
    rng = np.random.default_rng(1)
    v = np.linspace(-100, 100, 30)
    unresolved = _result(v=v, i=1e-6 * v + rng.normal(0, 1.0, v.size), window=None)
    assert unresolved.summary() == "I–V linear fit: R not determined"
    assert _row(unresolved, "Resistance R").startswith("Not determined (G not resolved")
    assert any("not resolved from zero" in n for n in unresolved.notes())

    zero = _result(v=v, i=np.full(v.size, 3.0), window=None)
    assert _row(zero, "Resistance R") == "Not determined (zero slope)"
    assert _row(zero, "R²") == "Unavailable"


def test_negative_values_come_with_interpretation_guidance():
    result = _result(v=_V_MV, i=-_I_UA)
    assert result.fit.resistance_ohm < 0
    assert _row(result, "Resistance R").startswith("-")
    assert any("negative differential resistance" in n for n in result.notes())


def test_combined_sweep_directions_are_warned_about():
    up = np.linspace(-100.0, 100.0, 21)
    v = np.concatenate([up, up[::-1][1:]])
    result = _result(v=v, i=v / 4.7)
    assert _row(result, "Sweep direction").startswith("Combined:")
    assert any("Forward and reverse sweep points are combined" in n for n in result.notes())
    assert _row(_result(), "Sweep direction") == "Single direction"


def test_dropped_non_finite_points_are_reported():
    v = np.append(_V_MV, np.nan)
    i = np.append(_I_UA, 1.0)
    assert any("non-finite" in n for n in _result(v=v, i=i).notes())


def test_residuals_are_in_source_current_units_and_limited_to_the_window():
    result = _result()
    res = result.compute_residuals(_V_MV, _I_UA)
    inside = (_V_MV >= -50) & (_V_MV <= 50)
    assert res.x.tolist() == _V_MV[inside].tolist()
    expected_fit = (result.fit.conductance_s * _V_MV[inside] * 1e-3 + result.fit.offset_current_a) * 1e6
    np.testing.assert_allclose(res.fitted, expected_fit, rtol=1e-12)
    np.testing.assert_allclose(res.residuals, _I_UA[inside] - expected_fit, rtol=1e-9, atol=1e-12)
    assert result.residual_x_range() == (-50.0, 50.0)


def test_residuals_work_with_voltage_on_the_y_axis():
    result = _result(voltage_axis="y")
    res = result.compute_residuals(_I_UA, _V_MV)  # x = current, y = voltage
    assert res.observed.size == 11
    assert result.residual_x_range() is None  # the x axis is current, not voltage
    inside = (_V_MV >= -50) & (_V_MV <= 50)
    assert res.x.tolist() == _V_MV[inside].tolist()  # residuals are plotted against voltage
    assert result.residual_axis_labels() == (result.y_column, f"Residual ({result.x_column})")
    assert np.max(np.abs(res.residuals)) < 0.05


def test_json_round_trip_restores_an_identical_result():
    for result in (_result(), _result(fit_mode=FIT_THROUGH_ORIGIN), _result(v=[0.0, 1.0], i=[0.0, 1.0], window=None)):
        restored = result_from_dict(json.loads(json.dumps(result.to_dict())))
        assert isinstance(restored, IVAnalysisResult)
        assert restored == result
        assert restored.details() == result.details()


def test_refitting_from_the_recorded_settings_reproduces_the_result():
    result = _result()
    p = result.parameters
    refit = fit_iv_linear(
        _V_MV, _I_UA, voltage_unit=p["voltage_unit"], current_unit=p["current_unit"],
        window=tuple(p["window"]), fit_mode=p["fit_mode"],
    )
    assert refit == result.fit
