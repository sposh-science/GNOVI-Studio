"""I–V Analysis (Issue #92): the Analysis-page workspace for the linear
I–V fit from `gnovi_plot.modules.electrical` (Issue #91).

The researcher picks a plotted series, says which axis is the voltage and
what units the two columns are in, optionally limits the fit to a voltage
window, and runs the fit. Every Run Fit is a new Analysis History entry,
like Curve Fitting and XRD's Fit Peak; the fit itself, its uncertainties,
notes and residuals are shown through the shared Results view.

The voltage window can be typed exactly (V₁, V₂) or picked with two
clicks on the graph. Picking uses the same armed-click route as the XRD,
CV and Raman "Add Peak" buttons (`is_manual_peak_mode`/`add_manual_peak`
on `AnalysisSection`), so it is disarmed by the same context changes and
only one tool can be armed at a time. Unlike those buttons it also yields
to Matplotlib's Pan/Zoom (see `yields_to_navigation`).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from gnovi_plot.analysis.results import AnalysisResult
from gnovi_plot.data.dataset import Dataset
from gnovi_plot.data.dataset_manager import DatasetManager
from gnovi_plot.gui.widgets.analysis_section import AnalysisSection, eligible_analysis_series
from gnovi_plot.gui.widgets.scroll_safe_controls import ScrollSafeComboBox, ScrollSafeDoubleSpinBox
from gnovi_plot.modules.electrical.iv import (
    CURRENT_UNITS,
    FIT_ORDINARY,
    FIT_THROUGH_ORIGIN,
    VOLTAGE_UNITS,
    IVAnalysisError,
    canonical_unit,
    fit_iv_linear,
)
from gnovi_plot.modules.electrical.results import IVAnalysisResult, build_iv_analysis_result
from gnovi_plot.plotting.figure import GnoviFigure, Panel3D
from gnovi_plot.plotting.series import PlotSeries

_TITLE = "I–V Analysis"
_NO_SOURCE_TEXT = (
    "No plotted line/scatter series in the active panel yet -- add one "
    "from the 2D page first."
)
_PANEL3D_TEXT = "I–V Analysis works on a 2D Panel's plotted series -- switch to (or add) a 2D panel first."

_AXIS_OPTIONS = [
    ("Voltage on X, current on Y", "x"),
    ("Voltage on Y, current on X", "y"),
]
_FIT_MODE_OPTIONS = [
    ("Ordinary: I = G·V + I₀", FIT_ORDINARY),
    ("Through origin: I = G·V", FIT_THROUGH_ORIGIN),
]
_WINDOW_LIMIT = 1e9
_WINDOW_DECIMALS = 6
# Points along the derived fit line. A straight line needs two; a few more
# keep it straight-looking if the researcher later switches an axis to log.
_FIT_LINE_SAMPLES = 101

_PICK_FIRST_TEXT = "Click the graph at the first window bound."
_PICK_SECOND_TEXT = "Click the graph at the second window bound."


def unit_from_column_label(label: str, units: dict[str, float]) -> str | None:
    """The unit written in brackets in a column name -- ``"Current (mA)"``
    or ``"I [µA]"`` give ``"mA"`` / ``"µA"`` -- if it is one of `units`;
    otherwise None. Only a starting guess for the unit selector."""
    for match in re.findall(r"[(\[]\s*([^()\[\]]+?)\s*[)\]]", str(label)):
        try:
            return canonical_unit(match, units)
        except ValueError:
            continue
    return None


class IVAnalysisSection(AnalysisSection):
    """The I–V Analysis tool's controls (see the module docstring)."""

    # Derived-curve signals are declared per section (see `AnalysisSection`'s
    # module docstring); I–V adds and removes its fit line like XRD's
    # fitted peak curve.
    add_to_plot_requested = Signal(list)  # list[PlotSeries]
    remove_fit_curve_requested = Signal(list)  # list[str] PlotSeries ids

    #: A canvas click while the window pick is armed is ignored whenever
    #: Matplotlib's Pan or Zoom is active, so navigating never moves a bound.
    yields_to_navigation = True

    def __init__(self, figure: GnoviFigure, dataset_manager: DatasetManager, parent=None):
        super().__init__(figure, dataset_manager, parent)
        self._current_result: IVAnalysisResult | None = None
        self._matched_fit_line_ids: list[str] = []
        # First bound of an in-progress two-click pick, in the voltage unit.
        self._pending_bound: float | None = None

        # --- Source -----------------------------------------------------
        self.source_combo = ScrollSafeComboBox()
        self.source_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.source_combo.setMinimumContentsLength(20)
        self.status_label = QLabel(_NO_SOURCE_TEXT)
        self.status_label.setWordWrap(True)

        self.axis_combo = ScrollSafeComboBox()
        for text, key in _AXIS_OPTIONS:
            self.axis_combo.addItem(text, key)
        self.voltage_unit_combo = ScrollSafeComboBox()
        self.voltage_unit_combo.addItems(list(VOLTAGE_UNITS))
        self.current_unit_combo = ScrollSafeComboBox()
        self.current_unit_combo.addItems(list(CURRENT_UNITS))
        self.voltage_unit_combo.setToolTip("The unit of the voltage column's values.")
        self.current_unit_combo.setToolTip("The unit of the current column's values.")
        self.columns_label = QLabel("")
        self.columns_label.setWordWrap(True)

        data_group = QGroupBox("Data")
        data_layout = QVBoxLayout(data_group)
        data_layout.addWidget(QLabel("Source series"))
        data_layout.addWidget(self.source_combo)
        data_layout.addWidget(self.status_label)
        data_layout.addWidget(QLabel("Axes"))
        data_layout.addWidget(self.axis_combo)
        data_layout.addWidget(self.columns_label)
        units_grid = QGridLayout()
        units_grid.addWidget(QLabel("Voltage unit"), 0, 0)
        units_grid.addWidget(self.voltage_unit_combo, 0, 1)
        units_grid.addWidget(QLabel("Current unit"), 1, 0)
        units_grid.addWidget(self.current_unit_combo, 1, 1)
        data_layout.addLayout(units_grid)

        # --- Voltage window ----------------------------------------------
        self.window_check = QCheckBox("Limit the fit to a voltage window")
        self.v1_spin = ScrollSafeDoubleSpinBox()
        self.v2_spin = ScrollSafeDoubleSpinBox()
        for spin in (self.v1_spin, self.v2_spin):
            spin.setDecimals(_WINDOW_DECIMALS)
            spin.setRange(-_WINDOW_LIMIT, _WINDOW_LIMIT)
            spin.setSingleStep(0.1)
            spin.setKeyboardTracking(False)
        self.pick_window_button = QPushButton("Pick Window on Graph")
        self.pick_window_button.setCheckable(True)
        self.pick_window_button.setToolTip(
            "Click the graph twice to set V₁ and V₂. Turn off Pan/Zoom first; "
            "switching tool, panel or series cancels the pick."
        )
        self.window_status_label = QLabel("")
        self.window_status_label.setWordWrap(True)

        window_group = QGroupBox("Voltage Window")
        window_layout = QVBoxLayout(window_group)
        window_layout.addWidget(self.window_check)
        bounds_grid = QGridLayout()
        bounds_grid.addWidget(QLabel("V₁"), 0, 0)
        bounds_grid.addWidget(self.v1_spin, 0, 1)
        bounds_grid.addWidget(QLabel("V₂"), 1, 0)
        bounds_grid.addWidget(self.v2_spin, 1, 1)
        window_layout.addLayout(bounds_grid)
        window_layout.addWidget(self.pick_window_button)
        window_layout.addWidget(self.window_status_label)

        # --- Fit ---------------------------------------------------------
        self.fit_mode_combo = ScrollSafeComboBox()
        for text, key in _FIT_MODE_OPTIONS:
            self.fit_mode_combo.addItem(text, key)
        self.fit_mode_combo.setToolTip(
            "Ordinary fits a line with an offset current I₀. Through origin forces "
            "I = 0 at V = 0; use it only when that is known to hold."
        )
        self.run_fit_button = QPushButton("Run Fit")
        self.run_fit_button.setProperty("primary", True)
        self.fit_status_label = QLabel("")
        self.fit_status_label.setWordWrap(True)
        self.add_fit_line_button = QPushButton("Add Fit Line to Plot")
        self.add_fit_line_button.setEnabled(False)
        self.remove_fit_line_button = QPushButton("Remove Fit Line from Plot")
        self.remove_fit_line_button.setEnabled(False)

        fit_group = QGroupBox("Linear Fit")
        fit_layout = QVBoxLayout(fit_group)
        fit_layout.addWidget(QLabel("Model"))
        fit_layout.addWidget(self.fit_mode_combo)
        fit_layout.addWidget(self.run_fit_button)
        fit_layout.addWidget(self.fit_status_label)
        fit_layout.addWidget(self.add_fit_line_button)
        fit_layout.addWidget(self.remove_fit_line_button)

        layout = QVBoxLayout(self)
        layout.addWidget(data_group)
        layout.addWidget(window_group)
        layout.addWidget(fit_group)
        layout.addStretch(1)

        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.axis_combo.currentIndexChanged.connect(self._on_axis_changed)
        self.voltage_unit_combo.currentIndexChanged.connect(self._on_window_inputs_changed)
        self.window_check.toggled.connect(self._on_window_inputs_changed)
        self.v1_spin.valueChanged.connect(self._on_window_inputs_changed)
        self.v2_spin.valueChanged.connect(self._on_window_inputs_changed)
        self.pick_window_button.toggled.connect(self._set_manual_peak_mode)
        self.run_fit_button.clicked.connect(self._on_run_fit_clicked)
        self.add_fit_line_button.clicked.connect(self._on_add_fit_line_clicked)
        self.remove_fit_line_button.clicked.connect(self._on_remove_fit_line_clicked)

        self.refresh()
        self._guess_units_from_columns()
        self._refresh_window_controls()

    # --- wiring from AnalysisPanel ------------------------------------------

    def set_figure(self, figure: GnoviFigure) -> None:
        self._figure = figure
        self._current_result = None
        self._set_manual_peak_mode(False)
        self.fit_status_label.clear()
        self.refresh()

    def refresh(self) -> None:
        is_panel3d = isinstance(self._figure.active_panel, Panel3D)
        eligible = eligible_analysis_series(self._figure)

        previous_id = self.source_combo.currentData()
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        target_index = -1
        for i, series in enumerate(eligible):
            self.source_combo.addItem(series.label, series.id)
            if series.id == previous_id:
                target_index = i
        self.source_combo.blockSignals(False)
        if target_index >= 0:
            self.source_combo.setCurrentIndex(target_index)
        elif eligible:
            self.source_combo.setCurrentIndex(0)
        # `setCurrentIndex` with signals restored does not fire for a
        # first population or a same-index change of series (see
        # `XRDAnalysisSection.refresh`) -- compare the resolved id instead.
        if self.source_combo.currentData() != previous_id:
            self._on_source_changed()

        enabled = bool(eligible) and not is_panel3d
        for widget in (
            self.source_combo,
            self.axis_combo,
            self.voltage_unit_combo,
            self.current_unit_combo,
            self.window_check,
            self.fit_mode_combo,
            self.run_fit_button,
        ):
            widget.setEnabled(enabled)
        if is_panel3d:
            self.status_label.setText(_PANEL3D_TEXT)
        elif not eligible:
            self.status_label.setText(_NO_SOURCE_TEXT)
        self.status_label.setVisible(not enabled)
        if not enabled:
            self._set_manual_peak_mode(False)
        self._refresh_columns_label()
        self._refresh_window_controls()
        self._refresh_fit_line_buttons()

    def load_result(self, result: AnalysisResult | None) -> None:
        """Show `result` (if it is an `IVAnalysisResult`) and put the
        settings it ran with back in the controls, without refitting."""
        self._current_result = result if isinstance(result, IVAnalysisResult) else None
        self._set_manual_peak_mode(False)
        result = self._current_result
        if result is not None:
            source_index = self.source_combo.findData(result.source_series_id)
            if source_index >= 0:
                self.source_combo.setCurrentIndex(source_index)
            self._restore_settings(result)
        self.fit_status_label.clear()
        self._refresh_fit_line_buttons()
        self.overlay_changed.emit()

    def _restore_settings(self, result: IVAnalysisResult) -> None:
        controls = (
            self.axis_combo,
            self.voltage_unit_combo,
            self.current_unit_combo,
            self.fit_mode_combo,
            self.window_check,
            self.v1_spin,
            self.v2_spin,
        )
        for control in controls:
            control.blockSignals(True)
        try:
            self.axis_combo.setCurrentIndex(max(0, self.axis_combo.findData(result.voltage_axis)))
            self.voltage_unit_combo.setCurrentText(result.voltage_unit)
            self.current_unit_combo.setCurrentText(result.current_unit)
            self.fit_mode_combo.setCurrentIndex(max(0, self.fit_mode_combo.findData(result.fit.fit_mode)))
            window = result.window
            self.window_check.setChecked(window is not None)
            if window is not None:
                self.v1_spin.setValue(window[0])
                self.v2_spin.setValue(window[1])
        finally:
            for control in controls:
                control.blockSignals(False)
        self._refresh_columns_label()
        self._refresh_window_controls()

    def current_result(self) -> IVAnalysisResult | None:
        return self._current_result

    # --- source, axes and units ------------------------------------------------

    def _current_source_series(self) -> PlotSeries | None:
        series_id = self.source_combo.currentData()
        if series_id is None:
            return None
        return self._figure.get_series(series_id)

    def _voltage_axis(self) -> str:
        return self.axis_combo.currentData() or "x"

    def _voltage_current_columns(self, series: PlotSeries) -> tuple[str, str]:
        if self._voltage_axis() == "x":
            return series.x_column, series.y_column
        return series.y_column, series.x_column

    def _on_source_changed(self, *_args) -> None:
        self.disarm_manual_peak_mode()
        self._guess_units_from_columns()
        self._refresh_columns_label()
        self._refresh_fit_line_buttons()
        self.overlay_changed.emit()

    def _on_axis_changed(self, *_args) -> None:
        self.disarm_manual_peak_mode()
        self._guess_units_from_columns()
        self._refresh_columns_label()
        self.overlay_changed.emit()

    def _guess_units_from_columns(self) -> None:
        """Preselect the units written in the column names, when there are
        any; otherwise leave the selectors as they are."""
        series = self._current_source_series()
        if series is None:
            return
        voltage_column, current_column = self._voltage_current_columns(series)
        voltage_unit = unit_from_column_label(voltage_column, VOLTAGE_UNITS)
        current_unit = unit_from_column_label(current_column, CURRENT_UNITS)
        if voltage_unit is not None:
            self.voltage_unit_combo.setCurrentText(voltage_unit)
        if current_unit is not None:
            self.current_unit_combo.setCurrentText(current_unit)

    def _refresh_columns_label(self) -> None:
        series = self._current_source_series()
        if series is None:
            self.columns_label.clear()
            self.columns_label.setVisible(False)
            return
        voltage_column, current_column = self._voltage_current_columns(series)
        self.columns_label.setText(f"Voltage: {voltage_column}\nCurrent: {current_column}")
        self.columns_label.setVisible(True)

    # --- voltage window --------------------------------------------------------

    def _window(self) -> tuple[float, float] | None:
        """The window typed in V₁/V₂ (in the voltage unit), or None for
        the full range."""
        if not self.window_check.isChecked():
            return None
        return self.v1_spin.value(), self.v2_spin.value()

    def _on_window_inputs_changed(self, *_args) -> None:
        self._refresh_window_controls()
        self.overlay_changed.emit()

    def _refresh_window_controls(self) -> None:
        unit = self.voltage_unit_combo.currentText()
        for spin in (self.v1_spin, self.v2_spin):
            spin.setSuffix(f" {unit}")
        has_source = self._current_source_series() is not None and not isinstance(
            self._figure.active_panel, Panel3D
        )
        windowed = self.window_check.isChecked()
        self.v1_spin.setEnabled(has_source and windowed)
        self.v2_spin.setEnabled(has_source and windowed)
        self.pick_window_button.setEnabled(has_source)
        if self._manual_peak_mode:
            text = _PICK_SECOND_TEXT if self._pending_bound is not None else _PICK_FIRST_TEXT
        elif windowed and self.v1_spin.value() == self.v2_spin.value():
            text = "V₁ and V₂ are equal -- the window contains at most one voltage."
        elif windowed:
            low, high = sorted((self.v1_spin.value(), self.v2_spin.value()))
            text = f"Fitting {low:g} to {high:g} {unit} (bounds included)."
        else:
            text = "Fitting every point."
        self.window_status_label.setText(text)

    def _set_manual_peak_mode(self, active: bool) -> None:
        """Arm or disarm the two-click window pick (this tool's use of the
        shared armed-click route; see the module docstring)."""
        active = bool(active) and self._current_source_series() is not None
        self._pending_bound = None
        changed = active != self._manual_peak_mode
        self._manual_peak_mode = active
        self.pick_window_button.blockSignals(True)
        self.pick_window_button.setChecked(active)
        self.pick_window_button.blockSignals(False)
        self._refresh_window_controls()
        if changed:
            self.manual_peak_mode_changed.emit(active)
            self.overlay_changed.emit()

    def add_manual_peak(self, x: float, y: float) -> None:
        """One click of the window pick, in the plotted data coordinates.
        The voltage is whichever coordinate the axis setting says; the
        first click is held as a marker, the second sets V₁ and V₂ and
        turns the window on."""
        if not self._manual_peak_mode:
            return
        voltage = float(x if self._voltage_axis() == "x" else y)
        if not np.isfinite(voltage):
            return
        voltage = round(voltage, _WINDOW_DECIMALS)
        if self._pending_bound is None:
            self._pending_bound = voltage
            self._refresh_window_controls()
            self.overlay_changed.emit()
            return
        first = self._pending_bound
        for spin in (self.v1_spin, self.v2_spin, self.window_check):
            spin.blockSignals(True)
        try:
            self.v1_spin.setValue(min(first, voltage))
            self.v2_spin.setValue(max(first, voltage))
            self.window_check.setChecked(True)
        finally:
            for spin in (self.v1_spin, self.v2_spin, self.window_check):
                spin.blockSignals(False)
        self._set_manual_peak_mode(False)
        self.overlay_changed.emit()
        self.status_message.emit("Voltage window set -- press Run Fit to fit it.")

    # --- overlay -----------------------------------------------------------------

    def overlay(self) -> dict | None:
        """What `PlotCanvas.set_analysis_overlay` should draw for this tool
        on the active panel: the window band (from V₁/V₂), the first bound
        of an in-progress pick, and the current result's fitted line. None
        when nothing applies. All of it is a transient aid, never part of
        the figure or an export."""
        if isinstance(self._figure.active_panel, Panel3D):
            return None
        series = self._current_source_series()
        if series is None:  # the source list only ever holds active-panel series
            return None
        axis = self._voltage_axis()
        window = self._window()
        if window is not None:
            window = tuple(sorted(window))
        marker = self._pending_bound if self._manual_peak_mode else None
        line = None
        result = self._current_result
        if (
            result is not None
            and result.source_panel_id == self._figure.active_panel.id
            and result.source_series_id == series.id
            and result.voltage_axis == axis
        ):
            line = self._fit_line_xy(result)
        if window is None and marker is None and line is None:
            return None
        return {"window": window, "window_axis": axis, "marker": marker, "line": line}

    @staticmethod
    def _fit_line_xy(result: IVAnalysisResult) -> tuple[np.ndarray, np.ndarray]:
        """The fitted line over the voltages it was fitted to, as plotted
        (x, y) arrays in the result's source units."""
        fit = result.fit
        v_scale = VOLTAGE_UNITS[canonical_unit(result.voltage_unit, VOLTAGE_UNITS)]
        i_scale = CURRENT_UNITS[canonical_unit(result.current_unit, CURRENT_UNITS)]
        voltage_v = np.linspace(fit.voltage_min_v, fit.voltage_max_v, _FIT_LINE_SAMPLES)
        current = fit.predicted_current_a(voltage_v) / i_scale
        voltage = voltage_v / v_scale
        if result.voltage_axis == "x":
            return voltage, current
        return current, voltage

    # --- fit -------------------------------------------------------------------------

    def _on_run_fit_clicked(self) -> None:
        self._set_manual_peak_mode(False)
        series = self._current_source_series()
        if series is None:
            QMessageBox.warning(self, _TITLE, "Select a plotted 2D series first.")
            return
        voltage_column, current_column = self._voltage_current_columns(series)
        frame = series.dataframe
        try:
            # Non-numeric cells become NaN and are counted by the fit as
            # dropped points, rather than silently disappearing here.
            voltage = pd.to_numeric(frame[voltage_column], errors="coerce").to_numpy(dtype=float)
            current = pd.to_numeric(frame[current_column], errors="coerce").to_numpy(dtype=float)
        except KeyError as exc:
            QMessageBox.critical(self, _TITLE, f"Column not found: {exc}")
            return
        voltage_unit = self.voltage_unit_combo.currentText()
        current_unit = self.current_unit_combo.currentText()
        window = self._window()
        try:
            fit = fit_iv_linear(
                voltage,
                current,
                voltage_unit=voltage_unit,
                current_unit=current_unit,
                window=window,
                fit_mode=self.fit_mode_combo.currentData(),
            )
        except IVAnalysisError as exc:
            QMessageBox.critical(self, _TITLE, str(exc))
            return

        result = build_iv_analysis_result(
            source_dataset_id=series.dataset.id,
            x_column=series.x_column,
            y_column=series.y_column,
            fit=fit,
            voltage_unit=voltage_unit,
            current_unit=current_unit,
            voltage_axis=self._voltage_axis(),
            window=window,
            source_dataset_name=series.dataset.name,
            source_series_id=series.id,
            source_series_label=series.label,
            row_range=series.row_range,
            source_panel_id=self._figure.active_panel.id,
        )
        self._current_result = result
        notes = len(result.notes())
        self.fit_status_label.setText(
            f"Fit complete -- {notes} note{'s' if notes != 1 else ''} (see Results)." if notes else "Fit complete."
        )
        self._refresh_fit_line_buttons()
        self.overlay_changed.emit()
        self.analysis_result_ready.emit(result)

    # --- derived fit line ----------------------------------------------------------

    def _matching_fit_lines(self, result: IVAnalysisResult) -> list[PlotSeries]:
        """Series in the active panel drawn from `result`'s fit line,
        matched by the `result_id` stored in the derived dataset."""
        return [s for s in self._figure.active_panel.series if s.dataset.metadata.get("result_id") == result.result_id]

    def _refresh_fit_line_buttons(self) -> None:
        result = self._current_result
        on_active_panel = (
            result is not None
            and not isinstance(self._figure.active_panel, Panel3D)
            and result.source_panel_id == self._figure.active_panel.id
        )
        matches = self._matching_fit_lines(result) if on_active_panel else []
        self._matched_fit_line_ids = [s.id for s in matches]
        self.add_fit_line_button.setEnabled(on_active_panel and not matches)
        self.remove_fit_line_button.setEnabled(bool(matches))

    def _on_add_fit_line_clicked(self) -> None:
        result = self._current_result
        if result is None or self._matching_fit_lines(result):
            return
        x, y = self._fit_line_xy(result)
        metadata = result.to_dict()
        metadata["num_points"] = len(x)
        name = f"I–V fit: {result.source_series_label or result.y_column}"
        dataset = Dataset(
            name=name,
            dataframe=pd.DataFrame({result.x_column: x, result.y_column: y}),
            metadata=metadata,
        )
        self._manager.add(dataset)
        series = PlotSeries.line(dataset, result.x_column, result.y_column, label=name)
        self.add_to_plot_requested.emit([series])
        self.status_message.emit(f"Added to plot: {series.label}")
        self._refresh_fit_line_buttons()

    def _on_remove_fit_line_clicked(self) -> None:
        if not self._matched_fit_line_ids:
            return
        self.remove_fit_curve_requested.emit(list(self._matched_fit_line_ids))
        self._refresh_fit_line_buttons()
