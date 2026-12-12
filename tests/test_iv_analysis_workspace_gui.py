"""Issue #92: the I–V Analysis workspace -- the ELECTRICAL tool entry,
units and axis assignment, the voltage window by exact entry and by two
graph clicks, interaction with Pan/Zoom, the reference cursor and the
other tools' armed modes, Results/History, residuals, the derived fit
line, and project save/reopen.

The fit itself is validated in test_iv_analysis.py; here every number is
only checked against a direct `fit_iv_linear` call on the same data.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from PySide6.QtWidgets import QFormLayout

from gnovi_plot.core.project_io import load_project, save_project
from gnovi_plot.data.dataset import Dataset
from gnovi_plot.gui.main_window import MainWindow
from gnovi_plot.gui.widgets.iv_analysis_section import IVAnalysisSection, unit_from_column_label
from gnovi_plot.gui.widgets.plot_canvas import ReferenceCursorMode
from gnovi_plot.modules.electrical.iv import CURRENT_UNITS, FIT_THROUGH_ORIGIN, VOLTAGE_UNITS, fit_iv_linear
from gnovi_plot.modules.electrical.results import IVAnalysisResult
from gnovi_plot.plotting.series import PlotSeries

_TOOL_IV = "I–V Analysis"
_V_COL = "Voltage (mV)"
_I_COL = "Current (µA)"
_SECTION_MODULE = "gnovi_plot.gui.widgets.iv_analysis_section"


@pytest.fixture
def dialogs(monkeypatch):
    """Record the section's own message boxes instead of showing them (a
    real modal dialog would block forever offscreen)."""
    shown = []
    for name in ("critical", "warning", "information", "question"):
        monkeypatch.setattr(
            f"{_SECTION_MODULE}.QMessageBox.{name}",
            lambda *a, _name=name, **k: shown.append((_name, a[2] if len(a) > 2 else "")),
        )
    return shown


@pytest.fixture(autouse=True)
def _no_unexpected_dialogs(dialogs):
    yield
    unexpected = [d for d in dialogs if d[0] != "critical"]
    assert not unexpected, unexpected


def _iv_frame(n=41, resistance_kohm=4.7, offset_ua=0.0, noise_ua=0.05, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    v = np.linspace(-100.0, 100.0, n)  # mV
    i = v / resistance_kohm + offset_ua + rng.normal(0.0, noise_ua, n)  # mV / kΩ = µA
    return pd.DataFrame({_V_COL: v, _I_COL: i})


def _window_with_iv_series(frame: pd.DataFrame | None = None, *, voltage_on_y=False, name="Resistor"):
    window = MainWindow()
    dataset = Dataset(name=name, dataframe=_iv_frame() if frame is None else frame)
    window.dataset_manager.add(dataset)
    x, y = (_I_COL, _V_COL) if voltage_on_y else (_V_COL, _I_COL)
    series = PlotSeries.line(dataset, x, y, label=name)
    window.figure_model.active_panel.add_series(series)
    window._on_figure_content_changed()
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_IV)
    iv = window.analysis_panel.iv_section_widget
    if voltage_on_y:
        iv.axis_combo.setCurrentIndex(iv.axis_combo.findData("y"))
    return window, iv, dataset, series


def _close(window):
    window._set_dirty(False)
    window.close()


def _history(window):
    return window._project.active_workbench.analysis_results.all(window.figure_model.active_panel.id)


def _active_axes(window):
    return window.plot_canvas.axes_list[window.figure_model.active_panel_index]


class _Click:
    """A minimal stand-in for a Matplotlib button-press event."""

    def __init__(self, inaxes, xdata, ydata, button=1, dblclick=False):
        self.inaxes = inaxes
        self.xdata = xdata
        self.ydata = ydata
        self.button = button
        self.dblclick = dblclick


def _click(window, x, y):
    window._on_canvas_click(_Click(_active_axes(window), x, y))


def _overlay(window, kind):
    return [a for a in window.plot_canvas._analysis_overlay_artists if isinstance(a, kind)]


def _band_extent(window, axis="x"):
    """(low, high) of the single translucent window band on the canvas."""
    (band,) = [a for a in window.plot_canvas._analysis_overlay_artists if isinstance(a, (Polygon, Rectangle))]
    if isinstance(band, Rectangle):
        lo = band.get_x() if axis == "x" else band.get_y()
        size = band.get_width() if axis == "x" else band.get_height()
        return lo, lo + size
    xy = band.get_xy()
    coords = xy[:, 0] if axis == "x" else xy[:, 1]
    return float(coords.min()), float(coords.max())


def _results_rows(window) -> list[tuple[str, str]]:
    form = window.analysis_result_view._details_form
    rows = []
    for row in range(form.rowCount()):
        label = form.itemAt(row, QFormLayout.LabelRole).widget().text().rstrip(":")
        rows.append((label, form.itemAt(row, QFormLayout.FieldRole).widget().text()))
    return rows


def _direct_fit(frame, window=None, fit_mode="ordinary"):
    return fit_iv_linear(
        frame[_V_COL].to_numpy(), frame[_I_COL].to_numpy(),
        voltage_unit="mV", current_unit="µA", window=window, fit_mode=fit_mode,
    )


# --- tool entry, units and axes ------------------------------------------------


def test_iv_is_a_selectable_tool_under_a_new_electrical_heading(qapp):
    window = MainWindow()
    combo = window.analysis_panel.tool_combo
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert texts[-2:] == ["ELECTRICAL", _TOOL_IV]
    heading = combo.model().item(texts.index("ELECTRICAL"))
    assert not heading.isEnabled() and not heading.isSelectable()
    assert texts.index("Raman Peak Analysis") < texts.index("ELECTRICAL")
    combo.setCurrentText(_TOOL_IV)
    assert window.analysis_panel.iv_section.isVisibleTo(window.analysis_panel)
    assert isinstance(window.analysis_panel.active_section(), IVAnalysisSection)
    _close(window)


@pytest.mark.parametrize(
    "label, units, expected",
    [
        ("Voltage (mV)", VOLTAGE_UNITS, "mV"),
        ("V [uV]", VOLTAGE_UNITS, "µV"),
        ("Bias (V)", VOLTAGE_UNITS, "V"),
        ("Current (nA)", CURRENT_UNITS, "nA"),
        ("I [pA]", CURRENT_UNITS, "pA"),
        ("I (μA)", CURRENT_UNITS, "µA"),
        ("Current", CURRENT_UNITS, None),
        ("Current (kA)", CURRENT_UNITS, None),
        ("Sample (2) current (mA)", CURRENT_UNITS, "mA"),
    ],
)
def test_units_are_read_from_bracketed_column_names(label, units, expected):
    assert unit_from_column_label(label, units) == expected


def test_units_follow_the_column_names_and_the_axis_assignment(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    assert (iv.voltage_unit_combo.currentText(), iv.current_unit_combo.currentText()) == ("mV", "µA")
    assert "Voltage: Voltage (mV)" in iv.columns_label.text()
    assert iv.v1_spin.suffix() == " mV"
    iv.voltage_unit_combo.setCurrentText("V")
    assert iv.v1_spin.suffix() == " V"
    _close(window)

    window, iv, _ds, _series = _window_with_iv_series(voltage_on_y=True)
    assert "Voltage: Voltage (mV)" in iv.columns_label.text()
    assert "Current: Current (µA)" in iv.columns_label.text()
    assert (iv.voltage_unit_combo.currentText(), iv.current_unit_combo.currentText()) == ("mV", "µA")
    _close(window)


def test_controls_are_disabled_without_a_2d_source(qapp):
    window = MainWindow()
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_IV)
    iv = window.analysis_panel.iv_section_widget
    assert not iv.run_fit_button.isEnabled()
    assert not iv.pick_window_button.isEnabled()
    assert iv.status_label.isVisibleTo(iv)
    iv.pick_window_button.setChecked(True)
    assert not iv.is_manual_peak_mode()
    _close(window)


# --- running the fit -----------------------------------------------------------------


def test_run_fit_records_history_shows_results_and_leaves_raw_data_unchanged(qapp):
    window, iv, ds, series = _window_with_iv_series()
    original = ds.dataframe.copy(deep=True)
    iv.run_fit_button.click()

    results = _history(window)
    assert len(results) == 1
    result = results[0]
    assert isinstance(result, IVAnalysisResult)
    assert window.analysis_result_view.result is result
    assert result.source_series_id == series.id
    assert result.source_panel_id == window.figure_model.active_panel.id
    assert result.parameters["voltage_unit"] == "mV" and result.parameters["current_unit"] == "µA"
    assert result.window is None
    expected = _direct_fit(ds.dataframe)
    assert result.fit.conductance_s == pytest.approx(expected.conductance_s, rel=1e-12)
    assert result.fit.resistance_ohm == pytest.approx(4700.0, rel=0.01)

    rows = dict(_results_rows(window))
    assert rows["Model"] == "I = G·V + I₀"
    assert rows["Resistance R"].endswith("kΩ") and "±" in rows["Resistance R"]
    assert rows["R²"].endswith("(centered)")
    assert window._dirty is True
    pd.testing.assert_frame_equal(ds.dataframe, original)
    _close(window)


def test_each_run_is_a_new_history_entry_with_its_own_settings(qapp):
    window, iv, ds, _series = _window_with_iv_series()
    iv.run_fit_button.click()
    iv.fit_mode_combo.setCurrentIndex(iv.fit_mode_combo.findData(FIT_THROUGH_ORIGIN))
    iv.run_fit_button.click()

    first, second = _history(window)
    assert first.fit.fit_mode == "ordinary" and second.fit.fit_mode == FIT_THROUGH_ORIGIN
    assert dict(_results_rows(window))["Offset current I₀"] == "Fixed at 0"
    assert dict(_results_rows(window))["R²"].endswith("(uncentered)")
    assert second.fit.conductance_s == pytest.approx(
        _direct_fit(ds.dataframe, fit_mode=FIT_THROUGH_ORIGIN).conductance_s, rel=1e-12
    )
    _close(window)


def test_fit_errors_are_reported_without_a_history_entry(qapp, dialogs):
    window, iv, _ds, _series = _window_with_iv_series()
    iv.window_check.setChecked(True)
    iv.v1_spin.setValue(500.0)
    iv.v2_spin.setValue(600.0)  # no data in this window
    iv.run_fit_button.click()
    assert [d[0] for d in dialogs] == ["critical"]
    assert _history(window) == []
    _close(window)


def test_non_numeric_cells_are_counted_as_ignored_points(qapp):
    frame = _iv_frame().astype(object)
    frame.loc[3, _I_COL] = "overload"
    window, iv, _ds, _series = _window_with_iv_series(frame)
    iv.run_fit_button.click()
    result = _history(window)[0]
    assert result.fit.n_points == 40
    assert result.fit.n_nonfinite_dropped == 1
    assert any("ignored" in text for label, text in _results_rows(window) if label == "Note")
    _close(window)


def test_results_show_unavailable_uncertainty_sweep_and_sign_notes(qapp):
    # Two points: an exact line with no residual degrees of freedom.
    window, iv, _ds, _series = _window_with_iv_series(pd.DataFrame({_V_COL: [0.0, 10.0], _I_COL: [0.0, -2.0]}))
    iv.run_fit_button.click()
    rows = _results_rows(window)
    assert "± unavailable" in dict(rows)["Conductance G"]
    assert dict(rows)["Resistance R"].startswith("-")  # the sign is kept
    notes = " ".join(text for label, text in rows if label == "Note")
    assert "uncertainties are unavailable" in notes
    assert "negative" in notes
    _close(window)

    # A forward and reverse sweep fitted together.
    v = np.concatenate([np.linspace(-50, 50, 21), np.linspace(50, -50, 21)])
    window, iv, _ds, _series = _window_with_iv_series(pd.DataFrame({_V_COL: v, _I_COL: v / 4.7}))
    iv.run_fit_button.click()
    notes = " ".join(text for label, text in _results_rows(window) if label == "Note")
    assert "Forward and reverse sweep points are combined" in notes
    _close(window)


# --- the voltage window: exact entry -------------------------------------------------


def test_an_exact_window_limits_the_fit_and_is_drawn_as_a_band(qapp):
    window, iv, ds, _series = _window_with_iv_series()
    iv.window_check.setChecked(True)
    iv.v1_spin.setValue(50.0)
    iv.v2_spin.setValue(-25.0)  # either order
    assert _band_extent(window) == pytest.approx((-25.0, 50.0))
    assert "-25 to 50 mV" in iv.window_status_label.text()

    iv.run_fit_button.click()
    result = _history(window)[0]
    inside = ds.dataframe[_V_COL].between(-25.0, 50.0)
    assert result.fit.n_points == int(inside.sum())  # bounds included
    assert result.window == (-25.0, 50.0)
    expected = _direct_fit(ds.dataframe, window=(-25.0, 50.0))
    assert result.fit.conductance_s == pytest.approx(expected.conductance_s, rel=1e-12)
    assert dict(_results_rows(window))["Voltage window"] == "-25 to 50 mV"

    (line,) = _overlay(window, Line2D)  # the fitted line spans the fitted voltages
    assert line.get_xdata().min() == pytest.approx(-25.0)
    assert line.get_xdata().max() == pytest.approx(50.0)
    _close(window)


def test_unchecking_the_window_fits_every_point_and_removes_the_band(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    iv.window_check.setChecked(True)
    iv.v1_spin.setValue(-10.0)
    iv.window_check.setChecked(False)
    assert not iv.v1_spin.isEnabled()
    assert window.plot_canvas._analysis_overlay_artists == []
    iv.run_fit_button.click()
    assert _history(window)[0].fit.n_points == 41
    _close(window)


# --- the voltage window: graph clicks ---------------------------------------------------


def test_two_clicks_set_the_window_and_draw_a_marker_then_a_band(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    window._dirty = False
    iv.pick_window_button.setChecked(True)
    assert iv.is_manual_peak_mode()

    _click(window, 60.0, 5.0)
    assert iv.is_manual_peak_mode()  # still waiting for the second bound
    (marker,) = _overlay(window, Line2D)
    assert list(marker.get_xdata()) == [60.0, 60.0]
    assert "second" in iv.window_status_label.text()

    _click(window, -20.0, -3.0)
    assert not iv.is_manual_peak_mode()
    assert not iv.pick_window_button.isChecked()
    assert iv.window_check.isChecked()
    assert (iv.v1_spin.value(), iv.v2_spin.value()) == (-20.0, 60.0)
    assert _band_extent(window) == pytest.approx((-20.0, 60.0))
    assert _overlay(window, Line2D) == []
    assert _history(window) == []  # picking never runs the fit
    assert window._dirty is False

    iv.run_fit_button.click()
    assert _history(window)[0].window == (-20.0, 60.0)
    _close(window)


def test_with_voltage_on_y_the_click_reads_y_and_the_band_is_horizontal(qapp):
    window, iv, ds, _series = _window_with_iv_series(voltage_on_y=True)
    iv.pick_window_button.setChecked(True)
    _click(window, 4.0, -40.0)  # x is current, y is voltage
    (marker,) = _overlay(window, Line2D)
    assert list(marker.get_ydata()) == [-40.0, -40.0]
    _click(window, -9.0, 80.0)
    assert (iv.v1_spin.value(), iv.v2_spin.value()) == (-40.0, 80.0)
    assert _band_extent(window, axis="y") == pytest.approx((-40.0, 80.0))

    iv.run_fit_button.click()
    result = _history(window)[0]
    assert result.voltage_axis == "y"
    expected = _direct_fit(ds.dataframe, window=(-40.0, 80.0))
    assert result.fit.conductance_s == pytest.approx(expected.conductance_s, rel=1e-12)
    (line,) = _overlay(window, Line2D)
    assert line.get_ydata().min() == pytest.approx(-40.0)  # voltage along y
    _close(window)


def test_clicks_while_pan_or_zoom_is_active_are_left_to_navigation(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    iv.pick_window_button.setChecked(True)
    for toggle in (window._nav_toolbar.pan, window._nav_toolbar.zoom):
        toggle()
        assert window._nav_toolbar.mode
        _click(window, 30.0, 1.0)
        assert iv.is_manual_peak_mode()
        assert _overlay(window, Line2D) == []  # no bound recorded
        toggle()
        assert not window._nav_toolbar.mode

    _click(window, 30.0, 1.0)
    _click(window, 70.0, 1.0)
    assert (iv.v1_spin.value(), iv.v2_spin.value()) == (30.0, 70.0)
    _close(window)


def test_other_tools_armed_clicks_still_work_under_navigation(qapp):
    """Only I–V yields to Pan/Zoom; the XRD/CV/Raman Add Peak behaviour is
    unchanged."""
    window, _iv, _ds, _series = _window_with_iv_series()
    window.analysis_panel.tool_combo.setCurrentText("Raman Peak Analysis")
    raman = window.analysis_panel.raman_section_widget
    raman.add_peak_button.setChecked(True)
    window._nav_toolbar.pan()
    _click(window, 10.0, 2.0)
    window._nav_toolbar.pan()
    assert not raman.is_manual_peak_mode()
    assert len(raman.current_result().peaks) == 1
    _close(window)


def test_rejected_clicks_change_nothing(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    iv.pick_window_button.setChecked(True)
    window._on_canvas_click(_Click(object(), 10.0, 1.0))  # not one of the canvas' Axes
    window._on_canvas_click(_Click(_active_axes(window), float("nan"), 1.0))
    window._on_canvas_click(_Click(_active_axes(window), 10.0, 1.0, button=3))
    assert iv.is_manual_peak_mode()
    assert _overlay(window, Line2D) == []
    assert not iv.window_check.isChecked()
    _close(window)


def test_the_reference_cursor_never_disturbs_the_pick_or_the_band(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    window._on_cursor_mode_changed(ReferenceCursorMode.CROSSHAIR)
    iv.pick_window_button.setChecked(True)
    ax = _active_axes(window)
    window.plot_canvas.update_reference_cursor(ax, 0.0, 0.0)
    _click(window, -30.0, 0.0)
    window.plot_canvas.update_reference_cursor(ax, 10.0, 1.0)
    _click(window, 30.0, 0.0)
    window.plot_canvas.update_reference_cursor(ax, 20.0, 2.0)
    assert _band_extent(window) == pytest.approx((-30.0, 30.0))
    assert len(window.plot_canvas._cursor_artists) == 2
    window.plot_canvas.clear_reference_cursor()
    assert _band_extent(window) == pytest.approx((-30.0, 30.0))
    _close(window)


def test_the_pick_is_disarmed_by_tool_panel_source_and_workbench_changes(qapp):
    window, iv, ds, _series = _window_with_iv_series()
    window.dataset_manager.add(second := Dataset(name="Second", dataframe=_iv_frame(seed=3)))
    window.figure_model.active_panel.add_series(PlotSeries.line(second, _V_COL, _I_COL, label="Second"))
    window._on_figure_content_changed()

    iv.pick_window_button.setChecked(True)
    _click(window, 10.0, 0.0)  # a half-finished pick
    iv.source_combo.setCurrentIndex(1)
    assert not iv.is_manual_peak_mode()
    assert _overlay(window, Line2D) == []

    iv.pick_window_button.setChecked(True)
    window.analysis_panel.tool_combo.setCurrentText("XRD Peak Analysis")
    assert not iv.is_manual_peak_mode()

    window.analysis_panel.tool_combo.setCurrentText(_TOOL_IV)
    iv.pick_window_button.setChecked(True)
    iv.axis_combo.setCurrentIndex(1)
    assert not iv.is_manual_peak_mode()

    window.figure_size_panel.layout_combo.setCurrentIndex(3)  # "2 x 2"
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_IV)
    window.toolbar_panel_combo.setCurrentIndex(0)
    iv.pick_window_button.setChecked(True)
    assert iv.is_manual_peak_mode()
    window.toolbar_panel_combo.setCurrentIndex(1)
    assert not iv.is_manual_peak_mode()

    window.toolbar_panel_combo.setCurrentIndex(0)
    iv.pick_window_button.setChecked(True)
    window._on_new_workbench_requested()
    assert not iv.is_manual_peak_mode()
    _close(window)


def test_arming_the_pick_disarms_another_tools_add_peak(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    window.analysis_panel.tool_combo.setCurrentText("Raman Peak Analysis")
    raman = window.analysis_panel.raman_section_widget
    raman.add_peak_button.setChecked(True)
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_IV)
    assert not raman.is_manual_peak_mode()
    iv.pick_window_button.setChecked(True)
    _click(window, -5.0, 0.0)
    assert raman.current_result() is None  # the click went to I–V only
    _close(window)


# --- History, overlay ownership, residuals ------------------------------------------------


def test_history_selection_restores_each_fits_settings_without_refitting(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    iv.run_fit_button.click()
    iv.window_check.setChecked(True)
    iv.v1_spin.setValue(-40.0)
    iv.v2_spin.setValue(40.0)
    iv.voltage_unit_combo.setCurrentText("V")  # deliberately "wrong" for this run
    iv.fit_mode_combo.setCurrentIndex(1)
    iv.run_fit_button.click()
    full, windowed = _history(window)
    assert windowed.voltage_unit == "V"

    window.analysis_panel.tool_combo.setCurrentText("Curve Fitting")
    window.analysis_panel.history_list.setCurrentRow(0)
    assert window.analysis_panel.tool_combo.currentText() == _TOOL_IV
    assert iv.current_result() is full
    assert not iv.window_check.isChecked()
    assert iv.voltage_unit_combo.currentText() == "mV"
    assert iv.fit_mode_combo.currentIndex() == 0

    window.analysis_panel.history_list.setCurrentRow(1)
    assert iv.current_result() is windowed
    assert iv.window_check.isChecked()
    assert (iv.v1_spin.value(), iv.v2_spin.value()) == (-40.0, 40.0)
    assert iv.voltage_unit_combo.currentText() == "V"
    assert iv.fit_mode_combo.currentIndex() == 1
    assert len(_history(window)) == 2
    _close(window)


def test_the_iv_overlay_shows_only_while_iv_is_selected(qapp):
    window, iv, _ds, _series = _window_with_iv_series()
    iv.window_check.setChecked(True)
    iv.v1_spin.setValue(-50.0)
    iv.v2_spin.setValue(50.0)
    iv.run_fit_button.click()
    assert _overlay(window, Line2D) and _overlay(window, (Polygon, Rectangle))
    window.analysis_panel.tool_combo.setCurrentText("Curve Fitting")
    assert window.plot_canvas._analysis_overlay_artists == []
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_IV)
    assert _overlay(window, Line2D)
    window.plot_canvas.clear_gui_only_overlays()  # export/save boundary
    assert window.plot_canvas._analysis_overlay_artists == []
    _close(window)


def test_residuals_are_shown_against_voltage_inside_the_window(qapp):
    for voltage_on_y in (False, True):
        window, iv, ds, _series = _window_with_iv_series(voltage_on_y=voltage_on_y)
        iv.window_check.setChecked(True)
        iv.v1_spin.setValue(-50.0)
        iv.v2_spin.setValue(50.0)
        iv.run_fit_button.click()
        view = window.analysis_result_view
        assert view._view_residuals_button.isVisibleTo(view)
        view._view_residuals_button.click()
        ax = view._residual_window._plot._axes
        assert ax.get_xlabel() == _V_COL
        assert ax.get_ylabel() == f"Residual ({_I_COL})"
        inside = ds.dataframe[_V_COL].between(-50.0, 50.0)
        xs = ax.collections[0].get_offsets()[:, 0]
        np.testing.assert_allclose(np.sort(xs), np.sort(ds.dataframe.loc[inside, _V_COL].to_numpy()))
        view._residual_window.close()
        _close(window)


# --- derived fit line ---------------------------------------------------------------------


def test_the_fit_line_is_added_and_removed_as_a_derived_series(qapp):
    window, iv, ds, _series = _window_with_iv_series()
    original = ds.dataframe.copy(deep=True)
    assert not iv.add_fit_line_button.isEnabled()
    iv.run_fit_button.click()
    result = iv.current_result()
    assert iv.add_fit_line_button.isEnabled() and not iv.remove_fit_line_button.isEnabled()

    n_series = len(window.figure_model.active_panel.series)
    iv.add_fit_line_button.click()
    panel_series = window.figure_model.active_panel.series
    assert len(panel_series) == n_series + 1
    line_series = panel_series[-1]
    assert line_series.dataset.metadata["result_id"] == result.result_id
    assert (line_series.x_column, line_series.y_column) == (_V_COL, _I_COL)
    frame = line_series.dataset.dataframe
    expected = result.fit.predicted_current_a(frame[_V_COL].to_numpy() * 1e-3) * 1e6
    np.testing.assert_allclose(frame[_I_COL].to_numpy(), expected, rtol=1e-12)
    assert not iv.add_fit_line_button.isEnabled() and iv.remove_fit_line_button.isEnabled()
    assert iv.current_result() is result  # adding never makes a new result

    iv.remove_fit_line_button.click()
    assert len(window.figure_model.active_panel.series) == n_series
    assert iv.add_fit_line_button.isEnabled()
    assert len(_history(window)) == 1
    pd.testing.assert_frame_equal(ds.dataframe, original)
    _close(window)


def test_the_fit_line_series_is_never_offered_as_its_own_source_by_accident(qapp):
    """The derived line is an ordinary series -- it can be selected as a
    source, but the current source selection is kept when it appears."""
    window, iv, _ds, series = _window_with_iv_series()
    iv.run_fit_button.click()
    iv.add_fit_line_button.click()
    assert iv.source_combo.currentData() == series.id
    assert iv.source_combo.count() == 2
    _close(window)


# --- persistence ------------------------------------------------------------------------------


def _window_with_saved_iv_project(tmp_path):
    window, iv, ds, _series = _window_with_iv_series(voltage_on_y=True)
    iv.window_check.setChecked(True)
    iv.v1_spin.setValue(-60.0)
    iv.v2_spin.setValue(80.0)
    iv.run_fit_button.click()
    iv.add_fit_line_button.click()
    result = iv.current_result()
    path = save_project(window._project, tmp_path / "iv.gnovi")
    return window, ds, result, path


def test_reopening_a_project_restores_the_result_settings_overlay_and_fit_line(qapp, tmp_path):
    window, ds, result, path = _window_with_saved_iv_project(tmp_path)
    expected_fit = result.fit.to_dict()
    original = ds.dataframe.copy(deep=True)

    window._load_project_into_window(load_project(path))
    iv = window.analysis_panel.iv_section_widget
    panel_id = window.figure_model.active_panel.id
    restored = window._project.active_workbench.analysis_results.current(panel_id)
    assert isinstance(restored, IVAnalysisResult)
    assert restored.result_id == result.result_id
    assert restored.fit.to_dict() == expected_fit
    assert restored.parameters == result.parameters
    assert window.analysis_panel.tool_combo.currentText() == _TOOL_IV
    assert iv.current_result() is restored
    assert window.analysis_result_view.result is restored
    assert iv.axis_combo.currentData() == "y"
    assert (iv.v1_spin.value(), iv.v2_spin.value()) == (-60.0, 80.0)
    assert _band_extent(window, axis="y") == pytest.approx((-60.0, 80.0))
    assert not iv.add_fit_line_button.isEnabled() and iv.remove_fit_line_button.isEnabled()
    assert window._dirty is False
    reloaded = window.dataset_manager.get(ds.id)
    pd.testing.assert_frame_equal(reloaded.dataframe.reset_index(drop=True), original.reset_index(drop=True))
    _close(window)


_FRESH_PROCESS_SCRIPT = """
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, {settings_dir!r})
app = QApplication([])
from gnovi_plot.core.project_io import load_project
from gnovi_plot.gui.main_window import MainWindow
window = MainWindow()
window._load_project_into_window(load_project({path!r}))
panel_id = window.figure_model.active_panel.id
restored = window._project.active_workbench.analysis_results.current(panel_id)
assert type(restored).__name__ == "IVAnalysisResult", type(restored).__name__
assert restored.result_id == {result_id!r}
assert repr(restored.fit.conductance_s) == {conductance!r}
assert window.analysis_panel.tool_combo.currentText() == "I–V Analysis"
assert window.analysis_panel.iv_section_widget.current_result() is restored
assert window.analysis_result_view.result is restored
print("OK")
window._set_dirty(False)
window.close()
app.processEvents()
"""


def test_a_saved_iv_project_reopens_in_a_fresh_application_process(qapp, tmp_path):
    window, _ds, result, path = _window_with_saved_iv_project(tmp_path)
    _close(window)
    script = _FRESH_PROCESS_SCRIPT.format(
        settings_dir=str(tmp_path / "settings"),
        path=str(path),
        result_id=result.result_id,
        conductance=repr(result.fit.conductance_s),
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
