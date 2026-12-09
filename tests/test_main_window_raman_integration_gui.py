"""Issue #75: Raman Peak Analysis integrated into the Analysis workspace --
the SPECTROSCOPY tool-selector entry, MainWindow dispatch (manual canvas
clicks, in-place edits, Results-tab row selection), the shared peak-marker/
preview canvas overlay (which Raman shares with XRD), Results and Analysis
History, derived corrected/smoothed curves, active-panel/tool/Workbench
switching, and project save/reopen including a fresh application process.

`RamanAnalysisSection`'s own controls are covered by
test_raman_analysis_workspace_gui.py; this file exercises it only through
`AnalysisPanel`/`MainWindow`. Every path here uses the Polynomial baseline
(no optional dependency), so it runs unchanged on the Debian system stack
without `pybaselines`.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from PySide6.QtWidgets import QFormLayout, QMessageBox

from gnovi_plot.analysis.fitting import LINEAR
from gnovi_plot.core.project_io import load_project, save_project
from gnovi_plot.data.dataset import Dataset
from gnovi_plot.data.dataset_manager import DatasetManager
from gnovi_plot.gui.main_window import MainWindow
from gnovi_plot.gui.widgets.analysis_panel import AnalysisPanel
from gnovi_plot.gui.widgets.raman_analysis_section import RamanAnalysisSection
from gnovi_plot.modules.raman.peaks import ORIGIN_MANUAL
from gnovi_plot.modules.raman.results import RamanAnalysisResult
from gnovi_plot.modules.xrd.results import XRDAnalysisResult
from gnovi_plot.plotting.figure import GnoviFigure
from gnovi_plot.plotting.series import PlotSeries

_TOOL_RAMAN = "Raman Peak Analysis"
_RAMAN_PEAKS = (1350.0, 1580.0, 2700.0)
_SECTION_MODULE = "gnovi_plot.gui.widgets.raman_analysis_section"


@pytest.fixture(autouse=True)
def _fail_on_unexpected_modal_dialog(monkeypatch, _auto_discard_unsaved_project):
    """Same guard as test_raman_analysis_workspace_gui.py: a real modal
    `QMessageBox` would block forever under the offscreen platform (see
    that file's fixture docstring, and the Debian CI hang fixed in #77).
    Record any such call and fail the test instead.

    `QMessageBox` is one shared class, so patching it here also replaces
    conftest's `_auto_discard_unsaved_project` answer for MainWindow's own
    unsaved-changes prompt on `close()` -- that one `warning` call (parent
    is not the Raman section) is delegated to conftest's Discard answer,
    which this fixture depends on so it is installed first."""
    unexpected = []

    def recorder(name, original):
        def record(*a, **k):
            if name == "warning" and not isinstance(a[0] if a else None, RamanAnalysisSection):
                return original(*a, **k)
            unexpected.append((name, a[2] if len(a) > 2 else ""))

        return record

    for name in ("critical", "warning", "information", "question"):
        original = getattr(QMessageBox, name)
        monkeypatch.setattr(f"{_SECTION_MODULE}.QMessageBox.{name}", recorder(name, original))
    yield
    if unexpected:
        pytest.fail(f"unexpected modal QMessageBox dialog(s): {unexpected}")


def _gaussian(x, center, amp, sigma):
    return amp * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def _raman_dataset(name="Raman spectrum", seed=1) -> Dataset:
    rng = np.random.default_rng(seed)
    raman_shift = np.linspace(100.0, 3200.0, 2000)
    intensity = 20.0 + 0.01 * raman_shift
    for center, amp in zip(_RAMAN_PEAKS, (500.0, 300.0, 150.0)):
        intensity = intensity + _gaussian(raman_shift, center, amp, 4.0)
    intensity = intensity + rng.normal(0, 2.0, size=raman_shift.shape)
    return Dataset(name=name, dataframe=pd.DataFrame({"raman_shift": raman_shift, "intensity": intensity}))


def _xrd_dataset() -> Dataset:
    two_theta = np.linspace(10.0, 80.0, 1400)
    intensity = 30.0 + _gaussian(two_theta, 26.6, 600.0, 0.1) + _gaussian(two_theta, 50.1, 300.0, 0.1)
    return Dataset(name="xrd pattern", dataframe=pd.DataFrame({"2theta": two_theta, "intensity": intensity}))


def _window_with_raman_series(dataset: Dataset | None = None):
    window = MainWindow()
    dataset = dataset or _raman_dataset()
    window.dataset_manager.add(dataset)
    series = PlotSeries.line(dataset, "raman_shift", "intensity", label=dataset.name)
    window.figure_model.active_panel.add_series(series)
    window._on_figure_content_changed()
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    return window, window.analysis_panel.raman_section_widget, dataset, series


def _history(window):
    return window._project.active_workbench.analysis_results


def _active_panel_id(window):
    return window.figure_model.active_panel.id


def _overlay_marker_xs(window) -> list[float]:
    """x positions of the peak markers currently drawn on the shared
    analysis overlay (empty when none)."""
    for artist in window.plot_canvas._analysis_overlay_artists:
        if isinstance(artist, PathCollection):
            return sorted(float(x) for x in artist.get_offsets()[:, 0])
    return []


def _overlay_lines(window):
    return [a for a in window.plot_canvas._analysis_overlay_artists if a.__class__.__name__ == "Line2D"]


def _results_details(window) -> dict[str, str]:
    form = window.analysis_result_view._details_form
    rows = {}
    for row in range(form.rowCount()):
        label = form.itemAt(row, QFormLayout.LabelRole).widget().text().rstrip(":")
        rows[label] = form.itemAt(row, QFormLayout.FieldRole).widget().text()
    return rows


class _Click:
    """A minimal stand-in for a Matplotlib button-press event."""

    def __init__(self, inaxes, xdata, ydata, button=1, dblclick=False):
        self.inaxes = inaxes
        self.xdata = xdata
        self.ydata = ydata
        self.button = button
        self.dblclick = dblclick


def _active_axes(window):
    return window.plot_canvas.axes_list[window.figure_model.active_panel_index]


def _assert_close_to_raman_peaks(xs):
    assert len(xs) == len(_RAMAN_PEAKS)
    for x, expected in zip(xs, _RAMAN_PEAKS):
        assert x == pytest.approx(expected, abs=5.0)


# --- navigator entry / registry ------------------------------------------------


def test_raman_is_a_selectable_spectroscopy_tool_after_electrochemistry(qapp):
    panel = AnalysisPanel(GnoviFigure(), DatasetManager())
    combo = panel.tool_combo
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert texts.index("SPECTROSCOPY") == texts.index("Cyclic Voltammetry") + 1
    assert texts[texts.index("SPECTROSCOPY") + 1] == _TOOL_RAMAN
    assert combo.currentText() == "Curve Fitting"  # still the default tool

    combo.setCurrentText(_TOOL_RAMAN)
    assert panel.active_section() is panel.raman_section_widget
    assert panel.raman_section.isVisibleTo(panel)
    for other in (panel.fit_section, panel.xrd_section, panel.cv_section):
        assert not other.isVisibleTo(panel)


# --- Results and Analysis History ------------------------------------------------


def test_find_peaks_records_history_shows_results_and_leaves_raw_data_unchanged(qapp):
    window, raman, ds, _series = _window_with_raman_series()
    original = ds.dataframe.copy(deep=True)
    window._dirty = False

    raman.background_method_combo.setCurrentText("Polynomial")
    raman.baseline_points_edit.setText("0-30, 1970-1999")
    raman.preview_background_button.click()
    raman.detection_input_combo.setCurrentIndex(raman.detection_input_combo.findData("background_corrected"))
    raman.find_peaks_button.click()

    history = _history(window)
    results = history.all(_active_panel_id(window))
    assert len(results) == 1
    result = history.current(_active_panel_id(window))
    assert isinstance(result, RamanAnalysisResult)
    assert window.analysis_result_view.result is result
    assert window._dirty is True
    assert window.analysis_panel.history_list.count() == 1
    assert window.analysis_panel.history_list.item(0).text() == result.summary()

    details = _results_details(window)
    assert details["Background"].startswith("Polynomial (degree ")
    assert details["Smoothing"] == "Off"
    assert details["Detection input"] == "Background-corrected"

    pd.testing.assert_frame_equal(ds.dataframe, original)  # raw data never mutated
    window.close()


def test_selecting_history_entries_switches_between_raman_and_other_tools(qapp):
    window, raman, ds, series = _window_with_raman_series()
    window.analysis_panel.tool_combo.setCurrentText("Curve Fitting")
    window.analysis_panel.source_combo.setCurrentIndex(window.analysis_panel.source_combo.findData(series.id))
    window.analysis_panel.model_combo.setCurrentIndex(window.analysis_panel.model_combo.findData(LINEAR))
    window.analysis_panel.run_fit_button.click()
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    raman.find_peaks_button.click()
    raman_result = raman.current_result()
    assert window.analysis_panel.history_list.count() == 2

    window.analysis_panel.history_list.setCurrentRow(0)  # the linear fit
    assert window.analysis_panel.tool_combo.currentText() == "Curve Fitting"
    assert raman.current_result() is None
    assert _overlay_marker_xs(window) == []  # no stray Raman markers under Curve Fitting

    window.analysis_panel.history_list.setCurrentRow(1)  # back to the Raman result
    assert window.analysis_panel.tool_combo.currentText() == _TOOL_RAMAN
    assert raman.current_result() is raman_result
    assert window.analysis_result_view.result is raman_result
    _assert_close_to_raman_peaks(_overlay_marker_xs(window))
    window.close()


# --- overlays --------------------------------------------------------------------


def test_raman_peak_markers_and_preview_are_drawn_only_while_raman_is_selected(qapp):
    window, raman, _ds, series = _window_with_raman_series()
    n_series = len(window.figure_model.active_panel.series)

    raman.find_peaks_button.click()
    _assert_close_to_raman_peaks(_overlay_marker_xs(window))

    raman.background_method_combo.setCurrentText("Polynomial")
    raman.baseline_points_edit.setText("0-30, 1970-1999")
    raman.preview_background_button.click()
    preview = _overlay_lines(window)
    assert len(preview) == 1
    assert np.array_equal(preview[0].get_xdata(), series.dataset.dataframe["raman_shift"].to_numpy())
    assert len(window.figure_model.active_panel.series) == n_series  # preview is never a PlotSeries

    for tool in ("XRD Peak Analysis", "Cyclic Voltammetry", "Curve Fitting"):
        window.analysis_panel.tool_combo.setCurrentText(tool)
        assert _overlay_marker_xs(window) == [], tool
        assert _overlay_lines(window) == [], tool

    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    _assert_close_to_raman_peaks(_overlay_marker_xs(window))
    assert len(_overlay_lines(window)) == 1

    window._rerender()  # a full re-render redraws the same overlay
    _assert_close_to_raman_peaks(_overlay_marker_xs(window))

    window.plot_canvas.clear_gui_only_overlays()  # export/save boundary
    assert window.plot_canvas._analysis_overlay_artists == []
    window.close()


def test_xrd_overlay_is_unchanged_whenever_raman_is_not_the_selected_tool(qapp):
    window = MainWindow()
    xrd_ds = _xrd_dataset()
    window.dataset_manager.add(xrd_ds)
    window.figure_model.active_panel.add_series(PlotSeries.line(xrd_ds, "2theta", "intensity"))
    window._on_figure_content_changed()
    window.analysis_panel.tool_combo.setCurrentText("XRD Peak Analysis")
    xrd = window.analysis_panel.xrd_section_widget
    xrd.radiation_combo.setCurrentIndex(xrd.radiation_combo.findData("cu_ka1"))
    xrd.find_peaks_button.click()
    assert isinstance(xrd.current_result(), XRDAnalysisResult)
    xrd_xs = sorted(p[0] for p in xrd.overlay_points())
    assert xrd_xs

    assert _overlay_marker_xs(window) == pytest.approx(xrd_xs)
    window.analysis_panel.tool_combo.setCurrentText("Cyclic Voltammetry")
    assert _overlay_marker_xs(window) == pytest.approx(xrd_xs)  # pre-existing XRD behaviour kept

    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    assert _overlay_marker_xs(window) == []  # Raman owns the shared overlay while selected

    window.analysis_panel.tool_combo.setCurrentText("XRD Peak Analysis")
    assert _overlay_marker_xs(window) == pytest.approx(xrd_xs)
    window.close()


# --- manual peak interaction -----------------------------------------------------


def test_manual_click_adds_a_seed_in_place_and_marks_dirty(qapp):
    window, raman, ds, _series = _window_with_raman_series()
    original = ds.dataframe.copy(deep=True)
    raman.find_peaks_button.click()
    result = raman.current_result()
    n_peaks = len(result.peaks)
    window._dirty = False

    raman.add_peak_button.setChecked(True)
    assert window.analysis_panel.active_section().is_manual_peak_mode()
    window._on_canvas_click(_Click(_active_axes(window), 2000.0, 60.0))

    assert raman.current_result() is result
    assert len(result.peaks) == n_peaks + 1
    assert result.peaks[-1].origin == ORIGIN_MANUAL
    assert result.peaks[-1].raman_shift == pytest.approx(2000.0)
    assert len(_history(window).all(_active_panel_id(window))) == 1  # in place, no new entry
    assert window._dirty is True
    assert not raman.is_manual_peak_mode()  # one click consumed
    assert 2000.0 in _overlay_marker_xs(window)
    pd.testing.assert_frame_equal(ds.dataframe, original)
    window.close()


def test_first_manual_click_without_a_result_starts_one_history_entry(qapp):
    window, raman, _ds, series = _window_with_raman_series()
    raman.add_peak_button.setChecked(True)
    window._on_canvas_click(_Click(_active_axes(window), 1350.0, 520.0))

    results = _history(window).all(_active_panel_id(window))
    assert len(results) == 1
    assert isinstance(results[0], RamanAnalysisResult)
    assert results[0].source_series_id == series.id
    assert [p.origin for p in results[0].peaks] == [ORIGIN_MANUAL]
    window.close()


def test_rejected_manual_clicks_change_nothing(qapp):
    window, raman, _ds, _series = _window_with_raman_series()
    raman.find_peaks_button.click()
    n_peaks = len(raman.current_result().peaks)
    window._dirty = False

    raman.add_peak_button.setChecked(True)
    window._on_canvas_click(_Click(object(), 2000.0, 60.0))  # not one of the canvas' Axes
    window._on_canvas_click(_Click(_active_axes(window), float("nan"), 60.0))
    window._on_canvas_click(_Click(_active_axes(window), 2000.0, 60.0, button=3))  # right button

    assert len(raman.current_result().peaks) == n_peaks
    assert window._dirty is False
    window.close()


def test_manual_click_after_a_source_switch_never_edits_the_other_series_result(qapp):
    window = MainWindow()
    ds_a, ds_b = _raman_dataset("A", seed=1), _raman_dataset("B", seed=2)
    for ds in (ds_a, ds_b):
        window.dataset_manager.add(ds)
        window.figure_model.active_panel.add_series(PlotSeries.line(ds, "raman_shift", "intensity", label=ds.name))
    window._on_figure_content_changed()
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    raman = window.analysis_panel.raman_section_widget
    series_a, series_b = window.figure_model.active_panel.series
    raman.source_combo.setCurrentIndex(raman.source_combo.findData(series_a.id))
    raman.find_peaks_button.click()
    result_a = raman.current_result()
    peaks_a = [p.id for p in result_a.peaks]

    raman.source_combo.setCurrentIndex(raman.source_combo.findData(series_b.id))
    raman.add_peak_button.setChecked(True)
    window._on_canvas_click(_Click(_active_axes(window), 2000.0, 60.0))

    assert [p.id for p in result_a.peaks] == peaks_a  # A's result untouched
    result_b = raman.current_result()
    assert result_b is not result_a
    assert result_b.source_series_id == series_b.id
    assert [p.origin for p in result_b.peaks] == [ORIGIN_MANUAL]
    assert len(_history(window).all(_active_panel_id(window))) == 2
    window.close()


def test_add_peak_is_disarmed_by_panel_tool_and_workbench_switches(qapp):
    window, raman, _ds, _series = _window_with_raman_series()
    window.figure_size_panel.layout_combo.setCurrentIndex(3)  # "2 x 2"
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)

    raman.add_peak_button.setChecked(True)
    window.toolbar_panel_combo.setCurrentIndex(1)
    assert not raman.is_manual_peak_mode()
    assert not raman.add_peak_button.isChecked()

    window.toolbar_panel_combo.setCurrentIndex(0)
    raman.add_peak_button.setChecked(True)
    window.analysis_panel.tool_combo.setCurrentText("XRD Peak Analysis")
    assert not raman.is_manual_peak_mode()

    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    raman.add_peak_button.setChecked(True)
    window._on_new_workbench_requested()
    assert not raman.is_manual_peak_mode()
    window.close()


def test_each_panel_restores_its_own_raman_result(qapp):
    window = MainWindow()
    window.figure_size_panel.layout_combo.setCurrentIndex(3)  # "2 x 2"
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    raman = window.analysis_panel.raman_section_widget
    window._on_add_to_plot([PlotSeries.line(_raman_dataset("P1"), "raman_shift", "intensity", label="P1")])
    raman.find_peaks_button.click()
    result_1 = raman.current_result()

    window.toolbar_panel_combo.setCurrentIndex(1)
    assert raman.current_result() is None  # Panel 2 has no Raman result yet
    assert _overlay_marker_xs(window) == []
    window._on_add_to_plot([PlotSeries.line(_raman_dataset("P2", seed=3), "raman_shift", "intensity", label="P2")])
    window.analysis_panel.tool_combo.setCurrentText(_TOOL_RAMAN)
    raman.find_peaks_button.click()
    result_2 = raman.current_result()
    assert result_2.source_panel_id != result_1.source_panel_id

    window.toolbar_panel_combo.setCurrentIndex(0)
    assert raman.current_result() is result_1
    assert window.analysis_result_view.result is result_1
    _assert_close_to_raman_peaks(_overlay_marker_xs(window))
    window.close()


# --- Results-tab row selection -----------------------------------------------------


def test_results_table_selection_drives_remove_and_enable_disable(qapp):
    window, raman, _ds, _series = _window_with_raman_series()
    raman.find_peaks_button.click()
    result = raman.current_result()
    n_peaks = len(result.peaks)
    first_shift = result.peaks[0].raman_shift

    window.analysis_result_view.detail_selection_changed.emit([1])
    window._dirty = False
    raman.toggle_enabled_button.click()
    assert result.peaks[1].enabled is False
    assert window._dirty is True
    assert len(_overlay_marker_xs(window)) == n_peaks - 1  # disabled peaks are not drawn

    window.analysis_result_view.detail_selection_changed.emit([0])
    raman.remove_peak_button.click()
    assert len(result.peaks) == n_peaks - 1
    assert first_shift not in [p.raman_shift for p in result.peaks]
    assert len(_history(window).all(_active_panel_id(window))) == 1
    window.close()


# --- derived corrected / smoothed curves --------------------------------------------


def test_add_corrected_and_smoothed_curves_join_the_plot_without_touching_raw_data(qapp):
    window, raman, ds, series = _window_with_raman_series()
    original = ds.dataframe.copy(deep=True)
    n_datasets = len(window.dataset_manager.datasets)

    raman.background_method_combo.setCurrentText("Polynomial")
    raman.baseline_points_edit.setText("0-30, 1970-1999")
    raman.preview_background_button.click()
    raman.add_corrected_button.click()
    raman.smoothing_enabled_check.setChecked(True)
    raman.preview_smoothed_button.click()
    raman.add_smoothed_button.click()

    labels = [s.label for s in window.figure_model.active_panel.series]
    assert labels == [
        series.label,
        f"Raman background-corrected: {ds.name}",
        f"Raman smoothed: {ds.name}",
    ]
    derived = window.dataset_manager.datasets[n_datasets:]
    assert [d.metadata["operation"] for d in derived] == ["raman_background_correction", "raman_smoothing"]
    assert all(d.metadata["source_dataset_id"] == ds.id for d in derived)
    assert derived[0].metadata["parameters"]["method"] == "polynomial"
    assert window._dirty is True
    pd.testing.assert_frame_equal(ds.dataframe, original)
    window.close()


# --- project save / reopen ----------------------------------------------------------


def _window_with_saved_raman_project(tmp_path):
    window, raman, ds, _series = _window_with_raman_series()
    raman.background_method_combo.setCurrentText("Polynomial")
    raman.baseline_points_edit.setText("0-30, 1970-1999")
    raman.preview_background_button.click()
    raman.add_corrected_button.click()
    raman.detection_input_combo.setCurrentIndex(raman.detection_input_combo.findData("background_corrected"))
    raman.find_peaks_button.click()
    result = raman.current_result()
    window.analysis_result_view.detail_selection_changed.emit([1])
    raman.toggle_enabled_button.click()
    raman.add_peak_button.setChecked(True)
    window._on_canvas_click(_Click(_active_axes(window), 2000.0, 60.0))
    path = save_project(window._project, tmp_path / "raman.gnovi")
    return window, raman, ds, result, path


def test_reopening_a_project_restores_raman_history_results_and_overlay(qapp, tmp_path):
    window, raman, ds, result, path = _window_with_saved_raman_project(tmp_path)
    expected_peaks = [(p.raman_shift, p.origin, p.enabled) for p in result.peaks]
    expected_parameters = result.parameters
    expected_enabled_xs = sorted(p.raman_shift for p in result.peaks if p.enabled)
    original = ds.dataframe.copy(deep=True)

    window._load_project_into_window(load_project(path))
    raman = window.analysis_panel.raman_section_widget

    panel_id = _active_panel_id(window)
    restored = _history(window).current(panel_id)
    assert isinstance(restored, RamanAnalysisResult)
    assert restored.result_id == result.result_id
    assert [(p.raman_shift, p.origin, p.enabled) for p in restored.peaks] == expected_peaks
    assert restored.parameters == expected_parameters
    assert window.analysis_panel.tool_combo.currentText() == _TOOL_RAMAN
    assert raman.current_result() is restored
    assert window.analysis_result_view.result is restored
    assert _results_details(window)["Detection input"] == "Background-corrected"
    assert _overlay_marker_xs(window) == pytest.approx(expected_enabled_xs)
    assert _overlay_lines(window) == []  # previews are transient, never regenerated on load
    assert window._dirty is False

    reloaded_ds = window.dataset_manager.get(ds.id)
    pd.testing.assert_frame_equal(reloaded_ds.dataframe.reset_index(drop=True), original.reset_index(drop=True))
    corrected = [d for d in window.dataset_manager.datasets if d.metadata.get("operation") == "raman_background_correction"]
    assert len(corrected) == 1
    assert corrected[0].metadata["source_dataset_id"] == ds.id
    window.close()


_FRESH_PROCESS_SCRIPT = """
import os, sys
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
assert type(restored).__name__ == "RamanAnalysisResult", type(restored).__name__
assert restored.result_id == {result_id!r}
assert window.analysis_panel.tool_combo.currentText() == "Raman Peak Analysis"
assert window.analysis_panel.raman_section_widget.current_result() is restored
assert window.analysis_result_view.result is restored
markers = [a for a in window.plot_canvas._analysis_overlay_artists if a.__class__.__name__ == "PathCollection"]
assert markers and len(markers[0].get_offsets()) == {n_enabled}, markers
print("OK")
window._set_dirty(False)
window.close()
app.processEvents()
"""


def test_a_saved_raman_project_reopens_in_a_fresh_application_process(qapp, tmp_path):
    window, _raman, _ds, result, path = _window_with_saved_raman_project(tmp_path)
    n_enabled = sum(1 for p in result.peaks if p.enabled)
    window.close()

    script = _FRESH_PROCESS_SCRIPT.format(
        settings_dir=str(tmp_path / "settings"),
        path=str(path),
        result_id=result.result_id,
        n_enabled=n_enabled,
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
