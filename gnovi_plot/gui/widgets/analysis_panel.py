from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGroupBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gnovi_plot.analysis.fitting import (
    DEFAULT_CURVE_SAMPLES,
    EXPONENTIAL,
    GAUSSIAN,
    LINEAR,
    POLYNOMIAL,
    FitError,
    FitResult,
    fit_curve,
    sample_fit_curve,
)
from gnovi_plot.analysis.results import AnalysisResult
from gnovi_plot.data.dataset import Dataset
from gnovi_plot.data.dataset_manager import DatasetManager
from gnovi_plot.data.numeric import InsufficientNumericDataError, numeric_xy
from gnovi_plot.gui.widgets.active_panel_label import ActivePanelLabel
from gnovi_plot.gui.widgets.analysis_result_view import resolve_live_xy
from gnovi_plot.gui.widgets.analysis_section import AnalysisSection, eligible_analysis_series
from gnovi_plot.gui.widgets.collapsible_section import CollapsibleSection
from gnovi_plot.gui.widgets.cv_analysis_section import CVAnalysisSection
from gnovi_plot.gui.widgets.iv_analysis_section import IVAnalysisSection
from gnovi_plot.gui.widgets.raman_analysis_section import RamanAnalysisSection
from gnovi_plot.gui.widgets.scroll_safe_controls import ScrollSafeComboBox, ScrollSafeSpinBox
from gnovi_plot.gui.widgets.xrd_analysis_section import XRDAnalysisSection
from gnovi_plot.modules.electrical.results import IVAnalysisResult
from gnovi_plot.modules.electrochemistry.results import CVCycleAnalysisResult
from gnovi_plot.modules.raman.results import RamanAnalysisResult
from gnovi_plot.modules.xrd.fitting import XRDPeakFitResult
from gnovi_plot.modules.xrd.results import XRDAnalysisResult
from gnovi_plot.plotting.figure import GnoviFigure
from gnovi_plot.plotting.series import PlotSeries

_TOOL_CURVE_FITTING = "Curve Fitting"
_TOOL_XRD = "XRD Peak Analysis"
_TOOL_CV = "Cyclic Voltammetry"
_TOOL_RAMAN = "Raman Peak Analysis"
_TOOL_IV = "I–V Analysis"


@dataclass(frozen=True)
class _ToolEntry:
    """One row of `AnalysisPanel`'s tool registry -- see Issue #63. The
    smallest data-driven mapping from a user-facing tool label to its
    scientific category (the selector's group heading), its
    `CollapsibleSection` (shown/hidden by `_update_tool_visibility`),
    and its `AnalysisSection` (`None` for Curve Fitting, which has none
    -- see Issue #61's own scope note on why it wasn't extracted; it's
    still a registry entry so combo population/visibility toggling
    don't need to special-case it). Deliberately not a plugin
    framework: adding a future domain (Raman, I-V, ...) is one more
    entry, nothing else in this module changes shape."""

    label: str
    category: str
    section: CollapsibleSection
    analysis_section: AnalysisSection | None


# Compact history-list label for an `XRDPeakFitResult` (parallel to the
# `"<Model> fit — <y column>"` label a generic `FitResult` gets).
_XRD_FIT_MODEL_LABELS = {
    "gaussian": "Gaussian",
    "lorentzian": "Lorentzian",
    "pseudo_voigt": "Pseudo-Voigt",
}

_HISTORY_EMPTY_TEXT = "No completed analysis results for this panel yet."

_MODEL_OPTIONS = [
    ("Linear", LINEAR),
    ("Polynomial", POLYNOMIAL),
    ("Exponential", EXPONENTIAL),
    ("Gaussian", GAUSSIAN),
]

_NO_SOURCE_TEXT = (
    "No plotted line/scatter series in the active panel yet -- add one "
    "from the 2D page first."
)


class AnalysisPanel(QWidget):
    """The general Analysis drawer page: one `CollapsibleSection` per
    analysis tool, run against the *active panel's* plotted series.

    This milestone has exactly one section -- Curve Fitting. Adding a later
    tool (statistics, peak analysis, FFT, smoothing, a domain-specific
    module) means adding another `CollapsibleSection` to this same page,
    not a new top-level drawer page and not a new Results-tab mechanism:
    every tool reports through the same `analysis_result_ready` signal,
    which carries the generic `AnalysisResult` base type -- this panel
    never imports or checks for a specific subclass, so `MainWindow`'s
    wiring to `AnalysisResultView` doesn't change either when a second
    tool is added.

    Mirrors `PlotSeriesPanel`'s `set_figure`/`refresh` pattern: no
    push-based signal from `GnoviFigure` itself, the owner (`MainWindow`)
    calls `refresh()` after anything that could change the active panel's
    plotted series (add/remove/edit, panel switch, Workbench switch).

    `dataset_manager` is used for exactly one thing: registering the
    derived Dataset a successful fit's "Add Fit Curve to Plot" creates --
    mirrors `DatasetPanel`'s own `_manager`/`set_manager()` pattern, since
    (like datasets generally) it's project-scoped, not figure-scoped, and
    needs its own repoint on Open/New Project (see `set_manager`).

    The Analysis History section lists the active panel's full result
    history (see `core.workbench.Workbench.analysis_results`), oldest
    first, pushed in by `MainWindow` via `sync_history()`. Selecting an
    entry there makes it `_current_result` -- the one Results/Add/Remove
    Fit Curve all act on -- without rerunning anything; see
    `_on_history_row_changed`.

    Invariant: one `FitResult.result_id` maps to at most one generated
    fit `PlotSeries` in its source panel -- "Add Fit Curve to Plot" and
    "Remove Fit Curve from Plot" are a strict toggle on `_current_result`
    (see `_refresh_fit_curve_buttons`), never a duplication mechanism. A
    deliberate second styled copy is a job for a future "Duplicate
    Series" command on the Series page, not repeated clicking here.
    """

    analysis_result_ready = Signal(AnalysisResult)
    # Same name/shape as DatasetPanel.add_to_plot_requested -- MainWindow
    # wires both to the same existing handler (undo checkpoint, dirty,
    # re-render), so a fit curve joins the plot through the identical path
    # any other new series does.
    add_to_plot_requested = Signal(list)  # list[PlotSeries]
    # `list[str]` of PlotSeries ids to remove -- same shape/spirit as
    # `add_to_plot_requested`; MainWindow routes both through the figure's
    # normal series-removal path (undo checkpoint, dirty, re-render).
    remove_fit_curve_requested = Signal(list)
    # The scientist picked a different entry in the Analysis History list
    # -- MainWindow records this as the active panel's new selection (see
    # `core.workbench.Workbench.analysis_results.set_current`) and pushes
    # it to `AnalysisResultView`. Never emitted for a programmatic
    # `sync_history()` rebuild (panel/Workbench switch, undo/redo, project
    # load) -- only for an actual click, via `_on_history_row_changed`.
    history_result_selected = Signal(AnalysisResult)
    # XRD-only: an in-place edit to the current XRDAnalysisResult (manual
    # peak add/remove/enable, radiation change) -- dirty + redisplay,
    # never a new Analysis History entry (see XRDAnalysisSection's own
    # docstring for why this is a separate signal from
    # `analysis_result_ready`, which always means "brand new result").
    xrd_result_updated = Signal(AnalysisResult)
    # XRD-only: the peak-marker/label overlay for the active panel may
    # have changed (new/edited peaks, a label-mode change, a preview
    # curve change) -- MainWindow re-pulls `xrd_overlay_points()`/
    # `xrd_preview_curve()` and redraws; never carries the data itself,
    # since MainWindow always wants the CURRENT state at redraw time, not
    # a stale snapshot from when the signal fired.
    xrd_overlay_changed = Signal()
    # XRD-only: True right after "Add Peak" is toggled on -- the next
    # canvas click inside the active panel should add a manual peak seed
    # instead of activating/focusing a panel (see MainWindow._on_canvas_
    # click). False when toggled off or after a click is consumed.
    xrd_manual_peak_mode_changed = Signal(bool)
    # XRD-only: a short researcher-facing status string (e.g. "Added to
    # plot: ...") -- MainWindow may show it on the status bar; purely
    # informational, no state change.
    xrd_status_message = Signal(str)

    # CV-only -- exact siblings of the xrd_* signals above (see
    # `gui.widgets.cv_analysis_section.CVAnalysisSection`): an in-place edit
    # to the current CVCycleAnalysisResult (manual peak add/remove/enable,
    # process reassignment, sign-convention change) -> dirty + redisplay,
    # never a new history entry; the CV overlay (selected-cycle/sweep tint,
    # switching-potential line, candidate/enabled markers) may have changed;
    # the next canvas click should add a manual candidate; a status string.
    cv_result_updated = Signal(AnalysisResult)
    cv_overlay_changed = Signal()
    cv_manual_peak_mode_changed = Signal(bool)
    cv_status_message = Signal(str)

    # Raman-only -- exact siblings of the cv_* signals above (see
    # `gui.widgets.raman_analysis_section.RamanAnalysisSection`): an in-
    # place edit to the current RamanAnalysisResult (manual peak add/
    # remove/enable) -> dirty + redisplay, never a new history entry; the
    # Raman peak-marker/preview overlay may have changed; the next canvas
    # click should add a manual peak seed; a status string.
    raman_result_updated = Signal(AnalysisResult)
    raman_overlay_changed = Signal()
    raman_manual_peak_mode_changed = Signal(bool)
    raman_status_message = Signal(str)

    # I–V: the window band / pick marker / fit line overlay may have
    # changed; a status string. I–V never edits a result in place (every
    # Run Fit is a new History entry), so there is no iv_result_updated.
    iv_overlay_changed = Signal()
    iv_status_message = Signal(str)

    def __init__(self, figure: GnoviFigure, dataset_manager: DatasetManager, parent=None):
        super().__init__(parent)
        self._figure = figure
        self._manager = dataset_manager

        # The last successful fit, kept only until the source/model
        # selection changes -- used solely for the ephemeral "Ready to
        # add: ..." label right after "Run Fit" (see `_on_run_fit_clicked`/
        # `_invalidate_pending_fit`). Add/Remove Fit Curve themselves act
        # on `_current_result`, not this -- a freshly run fit becomes
        # `_current_result` too, synchronously, via the
        # `analysis_result_ready` -> `sync_history` round trip.
        self._pending_fit: FitResult | None = None

        # Whichever result is selected -- Results/History-list-highlight/
        # Add-Remove Fit Curve all act on this one. Pushed in by
        # MainWindow via `sync_history()` on every panel/Workbench switch,
        # undo/redo, figure-content change, and project load; updated
        # locally the instant the scientist clicks a different History
        # row (see `_on_history_row_changed`), which also tells
        # MainWindow via `history_result_selected` so the selection is
        # recorded and persisted.
        self._current_result: FitResult | None = None
        self._matched_fit_curve_series_ids: list[str] = []

        # The active panel's full result history, oldest first, as last
        # pushed by `sync_history()` -- looked up by row when the History
        # list's selection changes.
        self._history_results: list[AnalysisResult] = []

        self.active_panel_label = ActivePanelLabel(figure)

        # One Analysis destination, multiple analysis workflows (see this
        # class's own docstring) -- a tool selector switches which
        # CollapsibleSection group is visible; Analysis History below is
        # shared by every tool, never duplicated per tool.
        self.tool_label = QLabel("Analysis Tool")
        self.tool_combo = ScrollSafeComboBox()
        # Populated from self._tool_registry once every CollapsibleSection/
        # AnalysisSection it references exists -- see the registry's own
        # construction further down.

        self.xrd_section_widget = XRDAnalysisSection(figure, dataset_manager)
        self.xrd_section = CollapsibleSection("XRD Peak Analysis", self.xrd_section_widget)

        self.cv_section_widget = CVAnalysisSection(figure, dataset_manager)
        self.cv_section = CollapsibleSection("Cyclic Voltammetry", self.cv_section_widget)

        self.raman_section_widget = RamanAnalysisSection(figure, dataset_manager)
        self.raman_section = CollapsibleSection("Raman Peak Analysis", self.raman_section_widget)

        self.iv_section_widget = IVAnalysisSection(figure, dataset_manager)
        self.iv_section = CollapsibleSection(_TOOL_IV, self.iv_section_widget)

        self.source_label = QLabel("Source series")
        self.source_combo = ScrollSafeComboBox()
        self.source_combo.setMinimumWidth(90)
        # Populated from arbitrary dataset/series labels (see refresh()) --
        # left at Qt's default AdjustToContentsOnFirstShow, a long imported
        # name would force this combo wider than the drawer, and -- because
        # that policy only measures once, the first time the combo becomes
        # visible -- Curve Fitting happens to dodge this today only because
        # it's shown (while still empty) before XRD/CV ever are, not
        # because it's actually safe. Bounded the same way XRD/CV's source
        # combos are: 20 characters shows a meaningfully differentiating
        # prefix of a real dataset name while keeping this comfortably
        # under the workflow viewport; Qt elides the displayed text,
        # currentData()/currentText() still return the full label/id.
        self.source_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.source_combo.setMinimumContentsLength(20)

        self.status_label = QLabel(_NO_SOURCE_TEXT)
        self.status_label.setWordWrap(True)

        self.model_label = QLabel("Model")
        self.model_combo = ScrollSafeComboBox()
        for text, model in _MODEL_OPTIONS:
            self.model_combo.addItem(text, model)
        self.model_combo.setMinimumWidth(90)

        self.degree_label = QLabel("Polynomial order")
        self.degree_spin = ScrollSafeSpinBox()
        self.degree_spin.setRange(1, 10)
        self.degree_spin.setValue(2)

        self.run_fit_button = QPushButton("Run Fit")
        self.run_fit_button.setProperty("primary", True)

        self.pending_fit_label = QLabel("")
        self.pending_fit_label.setWordWrap(True)
        self.pending_fit_label.setVisible(False)

        self.add_fit_curve_button = QPushButton("Add Fit Curve to Plot")
        self.add_fit_curve_button.setEnabled(False)

        self.remove_fit_curve_button = QPushButton("Remove Fit Curve from Plot")
        self.remove_fit_curve_button.setEnabled(False)

        self.added_feedback_label = QLabel("")
        self.added_feedback_label.setWordWrap(True)
        self.added_feedback_label.setVisible(False)

        fit_group = QGroupBox("Curve Fitting")
        fit_layout = QVBoxLayout(fit_group)
        fit_layout.addWidget(self.active_panel_label)
        fit_layout.addWidget(self.source_label)
        fit_layout.addWidget(self.source_combo)
        fit_layout.addWidget(self.status_label)
        fit_layout.addWidget(self.model_label)
        fit_layout.addWidget(self.model_combo)
        fit_layout.addWidget(self.degree_label)
        fit_layout.addWidget(self.degree_spin)
        fit_layout.addWidget(self.run_fit_button)
        fit_layout.addWidget(self.pending_fit_label)
        fit_layout.addWidget(self.add_fit_curve_button)
        fit_layout.addWidget(self.remove_fit_curve_button)
        fit_layout.addWidget(self.added_feedback_label)

        self.fit_section = CollapsibleSection("Curve Fitting", fit_group)

        # Current entries only -- GENERAL/DIFFRACTION/ELECTROCHEMISTRY/
        # SPECTROSCOPY/ELECTRICAL. Each new category is appended so every
        # earlier entry keeps its position (see Issues #75 and #92).
        self._tool_registry: list[_ToolEntry] = [
            _ToolEntry(_TOOL_CURVE_FITTING, "GENERAL", self.fit_section, None),
            _ToolEntry(_TOOL_XRD, "DIFFRACTION", self.xrd_section, self.xrd_section_widget),
            _ToolEntry(_TOOL_CV, "ELECTROCHEMISTRY", self.cv_section, self.cv_section_widget),
            _ToolEntry(_TOOL_RAMAN, "SPECTROSCOPY", self.raman_section, self.raman_section_widget),
            _ToolEntry(_TOOL_IV, "ELECTRICAL", self.iv_section, self.iv_section_widget),
        ]
        self._populate_tool_combo()

        self.history_list = QListWidget()
        self.history_status_label = QLabel(_HISTORY_EMPTY_TEXT)
        self.history_status_label.setWordWrap(True)

        history_group = QGroupBox("Analysis History")
        history_layout = QVBoxLayout(history_group)
        history_layout.addWidget(self.history_status_label)
        history_layout.addWidget(self.history_list)

        self.history_section = CollapsibleSection("Analysis History", history_group)

        # The tool selector stays fixed above a scrolling region holding
        # the selected workflow's own controls (Curve Fitting or XRD Peak
        # Analysis, whichever `_update_tool_visibility` currently shows)
        # plus Analysis History -- XRD's own control set (radiation,
        # background, smoothing, peak detection, the peak table) is long
        # enough on an ordinary laptop-height display that without this,
        # the tool selector itself would scroll out of view along with
        # everything else, and switching tools would require re-finding
        # it. This whole panel used to be handed to `MainWindow`'s own
        # `_wrap_scrollable` as one opaque block (see that call site's own
        # comment) -- now it manages its own internal scrolling instead,
        # specifically so the selector can stay put; `MainWindow` no
        # longer wraps this panel a second time.
        workflow_container = QWidget()
        workflow_layout = QVBoxLayout(workflow_container)
        workflow_layout.setContentsMargins(0, 0, 0, 0)
        workflow_layout.addWidget(self.fit_section)
        workflow_layout.addWidget(self.xrd_section)
        workflow_layout.addWidget(self.cv_section)
        workflow_layout.addWidget(self.raman_section)
        workflow_layout.addWidget(self.iv_section)
        workflow_layout.addWidget(self.history_section)
        workflow_layout.addStretch(1)

        workflow_scroll = QScrollArea()
        workflow_scroll.setWidgetResizable(True)
        workflow_scroll.setFrameShape(QFrame.NoFrame)
        workflow_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        workflow_scroll.setWidget(workflow_container)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tool_label)
        layout.addWidget(self.tool_combo)
        layout.addWidget(workflow_scroll, 1)

        self.model_combo.currentIndexChanged.connect(self._update_model_controls)
        self.model_combo.currentIndexChanged.connect(self._invalidate_pending_fit)
        self.source_combo.currentIndexChanged.connect(self._invalidate_pending_fit)
        self.run_fit_button.clicked.connect(self._on_run_fit_clicked)
        self.add_fit_curve_button.clicked.connect(self._on_add_fit_curve_clicked)
        self.remove_fit_curve_button.clicked.connect(self._on_remove_fit_curve_clicked)
        self.history_list.currentRowChanged.connect(self._on_history_row_changed)
        self.tool_combo.currentIndexChanged.connect(self._update_tool_visibility)

        self.xrd_section_widget.analysis_result_ready.connect(self.analysis_result_ready.emit)
        self.xrd_section_widget.add_to_plot_requested.connect(self.add_to_plot_requested.emit)
        self.xrd_section_widget.remove_fit_curve_requested.connect(self.remove_fit_curve_requested.emit)
        self.xrd_section_widget.result_updated.connect(self._on_xrd_result_updated)
        self.xrd_section_widget.overlay_changed.connect(self.xrd_overlay_changed.emit)
        self.xrd_section_widget.manual_peak_mode_changed.connect(self.xrd_manual_peak_mode_changed.emit)
        self.xrd_section_widget.status_message.connect(self.xrd_status_message.emit)

        self.cv_section_widget.analysis_result_ready.connect(self.analysis_result_ready.emit)
        self.cv_section_widget.add_to_plot_requested.connect(self.add_to_plot_requested.emit)
        self.cv_section_widget.result_updated.connect(self._on_cv_result_updated)
        self.cv_section_widget.overlay_changed.connect(self.cv_overlay_changed.emit)
        self.cv_section_widget.manual_peak_mode_changed.connect(self.cv_manual_peak_mode_changed.emit)
        self.cv_section_widget.status_message.connect(self.cv_status_message.emit)

        self.raman_section_widget.analysis_result_ready.connect(self.analysis_result_ready.emit)
        self.raman_section_widget.add_to_plot_requested.connect(self.add_to_plot_requested.emit)
        self.raman_section_widget.result_updated.connect(self.raman_result_updated.emit)
        self.raman_section_widget.overlay_changed.connect(self.raman_overlay_changed.emit)
        self.raman_section_widget.manual_peak_mode_changed.connect(self.raman_manual_peak_mode_changed.emit)
        self.raman_section_widget.status_message.connect(self.raman_status_message.emit)

        self.iv_section_widget.analysis_result_ready.connect(self.analysis_result_ready.emit)
        self.iv_section_widget.add_to_plot_requested.connect(self.add_to_plot_requested.emit)
        self.iv_section_widget.remove_fit_curve_requested.connect(self.remove_fit_curve_requested.emit)
        self.iv_section_widget.overlay_changed.connect(self.iv_overlay_changed.emit)
        self.iv_section_widget.status_message.connect(self.iv_status_message.emit)

        self._update_model_controls()
        self._update_tool_visibility()
        self.refresh()

    def _populate_tool_combo(self) -> None:
        """Build `tool_combo` from `self._tool_registry`, inserting a
        disabled, non-selectable category heading (`Qt.ItemIsEnabled`/
        `Qt.ItemIsSelectable` cleared on the combo's own default item
        model -- no `ScrollSafeComboBox` change needed) whenever an
        entry's category differs from the previous one's. Verified
        directly against `ScrollSafeComboBox` during Issue #63's own
        audit that these flags alone are enough to keep a heading from
        ever becoming the active tool via mouse, keyboard, or wheel --
        this is Qt's own standard mechanism for a non-selectable combo
        row, not a new one invented here."""
        previous_category = None
        for entry in self._tool_registry:
            if entry.category != previous_category:
                heading_row = self.tool_combo.count()
                self.tool_combo.addItem(entry.category)
                heading_item = self.tool_combo.model().item(heading_row)
                heading_item.setFlags(heading_item.flags() & ~Qt.ItemIsEnabled & ~Qt.ItemIsSelectable)
                previous_category = entry.category
            self.tool_combo.addItem(entry.label)
        # Qt auto-selects row 0 as items are added to a previously-empty
        # combo regardless of the enabled/selectable flags above (that
        # skip only applies to keyboard/wheel navigation FROM an already-
        # valid row, not this initial default) -- row 0 is now always a
        # disabled category heading, so the first REAL tool must be
        # selected explicitly or nothing would be visible/selectable at
        # all. The first registry entry is always the intended default
        # (Curve Fitting today).
        self.tool_combo.setCurrentText(self._tool_registry[0].label)

    def _update_tool_visibility(self) -> None:
        tool = self.tool_combo.currentText()
        for entry in self._tool_registry:
            entry.section.setVisible(entry.label == tool)
        is_xrd = tool == _TOOL_XRD
        is_cv = tool == _TOOL_CV
        is_raman = tool == _TOOL_RAMAN
        is_iv = tool == _TOOL_IV
        # Switching away from a tool while its "Add Peak" was armed must not
        # leave it armed with its own controls now hidden -- a subsequent
        # canvas click would otherwise still be consumed as a manual-peak
        # add for a tool the scientist can no longer see. See each section's
        # `disarm_manual_peak_mode` docstring.
        if not is_xrd:
            self.xrd_section_widget.disarm_manual_peak_mode()
        if not is_cv:
            self.cv_section_widget.disarm_manual_peak_mode()
        if not is_raman:
            self.raman_section_widget.disarm_manual_peak_mode()
        if not is_iv:
            self.iv_section_widget.disarm_manual_peak_mode()
        # The CV cycle/sweep overlay, the XRD fit overlay and the Raman
        # peak/preview overlay are only shown while their own tool is
        # current (see `cv_overlay_payload` / `xrd_fit_overlay` /
        # `raman_overlay_active`) -- ask MainWindow to redraw so they
        # appear/clear immediately on a tool switch, not just on the next
        # figure re-render. Raman shares the XRD canvas overlay slot, so
        # `xrd_overlay_changed` covers both.
        self.cv_overlay_changed.emit()
        self.xrd_overlay_changed.emit()

    def active_section(self) -> AnalysisSection | None:
        """Whichever `AnalysisSection` the tool selector currently shows --
        `None` for Curve Fitting, which has no dedicated `AnalysisSection`
        (it stays inline in this panel; see Issue #61's own scope note on
        why it wasn't extracted). Resolved through `self._tool_registry`
        (see Issue #63), so this can never disagree with what's actually
        visible, and a future domain needs no change here -- only a new
        registry entry. Lets `MainWindow` route interaction (manual canvas
        clicks, ...) generically against whichever section is active,
        instead of asking "is this XRD or CV?" itself -- see Issue #62."""
        tool = self.tool_combo.currentText()
        for entry in self._tool_registry:
            if entry.label == tool:
                return entry.analysis_section
        return None

    def disarm_xrd_manual_peak_mode(self) -> None:
        """Called by `MainWindow` on an active-panel switch (see `_on_
        panel_switched`) -- "Add Peak" armed for one panel's XRD analysis
        must not silently apply to whichever panel becomes active next;
        see `XRDAnalysisSection.disarm_manual_peak_mode`'s own
        docstring."""
        self.xrd_section_widget.disarm_manual_peak_mode()

    def disarm_cv_manual_peak_mode(self) -> None:
        """The CV sibling of `disarm_xrd_manual_peak_mode` -- an active-
        panel switch must not carry a CV "Add Peak" arm to the next panel."""
        self.cv_section_widget.disarm_manual_peak_mode()

    def disarm_raman_manual_peak_mode(self) -> None:
        """The Raman sibling of `disarm_xrd_manual_peak_mode` -- an
        active-panel switch must not carry a Raman "Add Peak" arm to the
        next panel."""
        self.raman_section_widget.disarm_manual_peak_mode()

    def _on_cv_result_updated(self, result: AnalysisResult) -> None:
        """An in-place edit to the current CVCycleAnalysisResult -- same
        object already in history; MainWindow re-displays it and marks the
        project dirty, never a new history entry (the XRD contract)."""
        self.cv_result_updated.emit(result)

    # --- CV proxies for MainWindow (mirror the xrd_* proxies) ----------

    def cv_overlay_payload(self):
        """The CV cycle/sweep/candidate overlay -- only while Cyclic
        Voltammetry is the selected Analysis Tool, so a Curve Fitting or
        XRD result never shows a stray CV cycle tint just because a CV
        series happens to be plotted."""
        if self.tool_combo.currentText() != _TOOL_CV:
            return None
        return self.cv_section_widget.overlay_payload()

    def cv_is_manual_peak_mode(self) -> bool:
        return self.cv_section_widget.is_manual_peak_mode()

    def cv_add_manual_peak(self, potential_v: float, current_a: float) -> None:
        self.cv_section_widget.add_manual_peak(potential_v, current_a)

    def cv_set_selected_peak_rows(self, rows: list[int]) -> None:
        self.cv_section_widget.set_selected_peak_rows(rows)

    # --- Raman proxies for MainWindow (mirror the xrd_*/cv_* proxies) ----

    def raman_overlay_active(self) -> bool:
        """True while Raman Peak Analysis is the selected Analysis Tool.
        Raman draws through the same peak-marker/preview canvas overlay as
        XRD (`PlotCanvas.set_analysis_overlay`), which holds one overlay at
        a time -- MainWindow draws Raman's overlay instead of XRD's exactly
        while this is True, and XRD's (unchanged) otherwise, so neither
        tool's markers ever overwrite or linger under the other."""
        return self.tool_combo.currentText() == _TOOL_RAMAN

    def raman_overlay_points(self):
        """Raman peak markers -- only while Raman is the selected tool, so
        a Raman result never leaves stray markers under another tool."""
        if not self.raman_overlay_active():
            return None
        return self.raman_section_widget.overlay_points()

    def raman_preview_curve(self):
        """The transient Raman background/smoothing preview -- only while
        Raman is the selected tool (see `raman_overlay_points`)."""
        if not self.raman_overlay_active():
            return None
        return self.raman_section_widget.preview_curve()

    # --- I–V proxies for MainWindow -----------------------------------------

    def iv_overlay_active(self) -> bool:
        """True while I–V Analysis is the selected tool -- MainWindow then
        draws the I–V overlay in the shared slot instead of XRD's or
        Raman's (see `raman_overlay_active`)."""
        return self.tool_combo.currentText() == _TOOL_IV

    def iv_overlay(self) -> dict | None:
        """The I–V window band, pick marker and fit line -- only while I–V
        Analysis is the selected tool."""
        if not self.iv_overlay_active():
            return None
        return self.iv_section_widget.overlay()

    def disarm_iv_manual_peak_mode(self) -> None:
        """An active-panel switch must not carry an armed I–V window pick
        to the next panel."""
        self.iv_section_widget.disarm_manual_peak_mode()

    # No raman_is_manual_peak_mode/raman_add_manual_peak proxies: manual
    # canvas clicks reach the Raman section through MainWindow's generic
    # `active_section()` dispatch (see Issue #62).

    def raman_set_selected_peak_rows(self, rows: list[int]) -> None:
        self.raman_section_widget.set_selected_peak_rows(rows)

    def _on_xrd_result_updated(self, result: AnalysisResult) -> None:
        """An in-place edit to the current XRDAnalysisResult (manual peak
        add/remove/enable, radiation change) -- same object already in
        history (see XRDAnalysisSection's own docstring), so this never
        touches `_history_results`/re-syncs the History list itself;
        MainWindow re-displays it and marks the project dirty."""
        self.xrd_result_updated.emit(result)

    def xrd_overlay_points(self):
        return self.xrd_section_widget.overlay_points()

    def xrd_preview_curve(self):
        return self.xrd_section_widget.preview_curve()

    def xrd_fit_overlay(self):
        """`(fit_window, fit_curves)` for the transient peak-fit overlay --
        only while XRD Peak Analysis is the current tool, so a Curve
        Fitting or CV result never leaves a stray fit span behind."""
        if self.tool_combo.currentText() != _TOOL_XRD:
            return None, None
        return self.xrd_section_widget.fit_overlay()

    def xrd_is_manual_peak_mode(self) -> bool:
        return self.xrd_section_widget.is_manual_peak_mode()

    def xrd_add_manual_peak(self, two_theta: float, intensity: float) -> None:
        self.xrd_section_widget.add_manual_peak(two_theta, intensity)

    def xrd_set_selected_peak_rows(self, rows: list[int]) -> None:
        """Forward the bottom Results-tab detail-table row selection to the
        XRD section, so its Remove Selected / Enable-Disable act on exactly
        what the researcher selected there (the detailed peak table moved
        out of this narrow drawer into the Results tab)."""
        self.xrd_section_widget.set_selected_peak_rows(rows)

    def set_figure(self, figure: GnoviFigure) -> None:
        """Repoint this panel at a different `GnoviFigure` (e.g. a
        Workbench switch) and reload from it. Also clears any pending fit,
        the History list, and the Add/Remove Fit Curve target -- all
        meaningless once `figure` no longer matches the panel they were
        computed against; `MainWindow` supplies the new figure's own
        history right after, via `sync_history`."""
        self._figure = figure
        self._current_result = None
        self._history_results = []
        self.history_list.blockSignals(True)
        self.history_list.clear()
        self.history_list.blockSignals(False)
        self.history_status_label.setVisible(True)
        self._invalidate_pending_fit()  # also refreshes Add/Remove button state
        self.xrd_section_widget.set_figure(figure)
        self.cv_section_widget.set_figure(figure)
        self.raman_section_widget.set_figure(figure)
        self.iv_section_widget.set_figure(figure)
        self.refresh()

    def set_manager(self, dataset_manager: DatasetManager) -> None:
        """Repoint this panel at a different `DatasetManager` (Open/New
        Project only -- datasets are project-scoped, not figure-scoped;
        see the class docstring)."""
        self._manager = dataset_manager
        self.xrd_section_widget.set_manager(dataset_manager)
        self.cv_section_widget.set_manager(dataset_manager)
        self.raman_section_widget.set_manager(dataset_manager)
        self.iv_section_widget.set_manager(dataset_manager)

    def refresh(self) -> None:
        """Rebuild the source-series list from the active panel's current
        series, preserving the current selection by id where it still
        exists. Call after anything that can change which series are
        plotted in the active panel, or which panel is active."""
        self.active_panel_label.refresh(self._figure)
        self.xrd_section_widget.refresh()
        self.cv_section_widget.refresh()
        self.raman_section_widget.refresh()
        self.iv_section_widget.refresh()

        previous_id = self.source_combo.currentData()
        eligible = eligible_analysis_series(self._figure)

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

        has_eligible = bool(eligible)
        self.source_combo.setEnabled(has_eligible)
        self.run_fit_button.setEnabled(has_eligible)
        self.status_label.setVisible(not has_eligible)

    def _current_source_series(self) -> PlotSeries | None:
        series_id = self.source_combo.currentData()
        if series_id is None:
            return None
        return self._figure.get_series(series_id)

    def _update_model_controls(self) -> None:
        is_polynomial = self.model_combo.currentData() == POLYNOMIAL
        self.degree_label.setVisible(is_polynomial)
        self.degree_spin.setVisible(is_polynomial)

    def _invalidate_pending_fit(self) -> None:
        """Clear a pending fit result -- called whenever the source series
        or model selection changes, so a fit for one series/model can
        never be added to the plot under a different one's name. A degree
        change or a re-run that fails does *not* invalidate an
        already-successful pending fit -- it's still a genuine,
        self-consistent result for the series/model it was run against.

        Note this clears the fit even if it was already successfully
        added to the plot once -- that's correct: the *pending* fit
        (what a fresh "Run Fit" would report as "Ready to add") is tied
        to the current source/model selection, independent of whether a
        copy of it is already on the canvas. Never touches
        `_current_result`/the History selection -- those describe which
        *result* Add/Remove Fit Curve act on, unrelated to what the
        source/model controls are set up to run next."""
        self._pending_fit = None
        self.pending_fit_label.clear()
        self.pending_fit_label.setVisible(False)
        self.added_feedback_label.clear()
        self.added_feedback_label.setVisible(False)
        self._refresh_fit_curve_buttons()

    def _on_run_fit_clicked(self) -> None:
        series = self._current_source_series()
        if series is None:
            QMessageBox.warning(self, "Curve Fitting", "Select a source series to fit.")
            return

        try:
            x, y = numeric_xy(series.dataframe, series.x_column, series.y_column)
        except (KeyError, InsufficientNumericDataError) as exc:
            QMessageBox.critical(self, "Curve Fitting", str(exc))
            return

        model = self.model_combo.currentData()
        try:
            result = fit_curve(
                x.to_numpy(),
                y.to_numpy(),
                model,
                source_dataset_id=series.dataset.id,
                source_dataset_name=series.dataset.name,
                source_series_id=series.id,
                source_series_label=series.label,
                x_column=series.x_column,
                y_column=series.y_column,
                row_range=series.row_range,
                source_panel_id=self._figure.active_panel.id,
                degree=self.degree_spin.value(),
            )
        except FitError as exc:
            QMessageBox.critical(self, "Curve Fitting", str(exc))
            return

        self._pending_fit = result
        self.pending_fit_label.setText(f"Ready to add: {result.summary()}")
        self.pending_fit_label.setVisible(True)
        # A fresh fit hasn't been added yet -- any "Added to plot: ..."
        # feedback from a previous fit no longer describes this one. A
        # brand new FitResult always has a brand new result_id, so it can
        # never already have a matching curve -- Add enabled, Remove not.
        self.added_feedback_label.clear()
        self.added_feedback_label.setVisible(False)
        self._refresh_fit_curve_buttons()

        self.analysis_result_ready.emit(result)

    def _resolve_curve_range(self, result: FitResult) -> tuple[float, float, int] | None:
        """The `(x_min, x_max, num_points)` to resample `result`'s fit
        curve across, for "Add Fit Curve to Plot" -- prefers `result`'s
        own stored `curve_x_min`/`curve_x_max`/`curve_num_points` (see
        that field's docstring: exactly what was fitted, captured at fit
        time), so regenerating a curve for a historical result -- one
        whose derived `PlotSeries` was removed, possibly after a project
        reload -- reproduces what was actually plotted, not whatever the
        source data's range happens to be *now*. Only a `FitResult`
        persisted before that field existed lacks it; for that case only,
        falls back to the source's current live data range via
        `resolve_live_xy`. Returns `None` if neither is available (source
        dataset/series no longer exists) -- the caller must fail
        gracefully, never fabricate a range."""
        if result.curve_x_min is not None and result.curve_x_max is not None and result.curve_num_points is not None:
            return result.curve_x_min, result.curve_x_max, result.curve_num_points
        xy = resolve_live_xy(self._figure, self._manager, result)
        if xy is None:
            return None
        x, _y = xy
        return float(x.min()), float(x.max()), DEFAULT_CURVE_SAMPLES

    def _add_target(self) -> FitResult | None:
        """The result "Add Fit Curve to Plot" would act on right now:
        `_current_result` (an explicit History selection, or whatever a
        just-run fit synchronously became current as, once wired to
        MainWindow's `analysis_result_ready` -> `sync_history` round
        trip) if set, else `_pending_fit` -- the session-local, not-yet-
        selected-anywhere fit a bare `AnalysisPanel` (no MainWindow
        wiring at all, e.g. in isolation tests) can still add on its own.
        Never the reverse preference: an explicit History selection must
        always win over a stale pending fit for a *different* result."""
        return self._current_result if self._current_result is not None else self._pending_fit

    def _on_add_fit_curve_clicked(self) -> None:
        result = self._add_target()
        if result is None:
            return  # button is disabled in this state; defensive no-op only
        if self._matching_series(result):
            return  # defensive -- button should already be disabled (one curve per result_id)

        curve_range = self._resolve_curve_range(result)
        if curve_range is None:
            QMessageBox.warning(
                self,
                "Curve Fitting",
                "Can't regenerate this fit curve: its source dataset/series no longer exists "
                "and this result has no stored fit-time range to fall back on.",
            )
            return
        x_min, x_max, num_points = curve_range
        x_smooth, y_smooth = sample_fit_curve(result, x_min, x_max, num_points=num_points)

        metadata = result.to_dict()
        metadata["x_min"] = x_min
        metadata["x_max"] = x_max
        metadata["num_points"] = len(x_smooth)

        fit_dataset = Dataset(
            name=f"Fit: {result.model}",
            dataframe=pd.DataFrame({result.x_column: x_smooth, result.y_column: y_smooth}),
            metadata=metadata,
        )
        self._manager.add(fit_dataset)

        series = PlotSeries.line(fit_dataset, result.x_column, result.y_column)
        self.added_feedback_label.setText(f"Added to plot: {series.label}")
        self.added_feedback_label.setVisible(True)
        self.add_to_plot_requested.emit([series])
        # `emit()` synchronously runs the connected handler (MainWindow adds
        # the series to this same live `self._figure`), so re-checking here
        # already sees it -- Add becomes disabled, Remove enabled. Relied on
        # again, redundantly but harmlessly, via MainWindow's own
        # `_on_figure_content_changed` -> `sync_history` chain.
        self._refresh_fit_curve_buttons()

    def _on_remove_fit_curve_clicked(self) -> None:
        if not self._matched_fit_curve_series_ids:
            return  # button is disabled in this state; defensive no-op only
        self.remove_fit_curve_requested.emit(list(self._matched_fit_curve_series_ids))
        self._refresh_fit_curve_buttons()  # see _on_add_fit_curve_clicked's own note

    @staticmethod
    def _history_item_labels(results: list[AnalysisResult]) -> list[str]:
        """One compact, human-readable label per entry in `results`
        (oldest first, same order as `PanelResultHistory.all()`) --
        `"<Model> fit — <y column>"` for a `FitResult`, `summary()` for
        any other future `AnalysisResult` subclass. Never a raw
        `result_id`/UUID.

        Repeated fits of the same model against the same column would
        otherwise render as visually identical rows -- disambiguated with
        a stable `" · #N"` ordinal (2nd, 3rd, ... occurrence of that same
        label; the 1st is left unsuffixed), counted by position in this
        same oldest-first order so it never changes as long as nothing is
        deleted. No timestamp: `AnalysisResult` doesn't record one, and
        this is purely a display disambiguator -- it changes no
        provenance field."""

        def base_label(result: AnalysisResult) -> str:
            if isinstance(result, FitResult):
                return f"{result.model.capitalize()} fit — {result.y_column}"
            if isinstance(result, XRDPeakFitResult):
                model = _XRD_FIT_MODEL_LABELS.get(result.model, result.model)
                return f"{model} fit — {result.center_2theta:.2f}°"
            return result.summary()

        seen: dict[str, int] = {}
        labels = []
        for result in results:
            label = base_label(result)
            seen[label] = seen.get(label, 0) + 1
            labels.append(f"{label} · #{seen[label]}" if seen[label] > 1 else label)
        return labels

    def sync_history(self, results: list[AnalysisResult], current: AnalysisResult | None) -> None:
        """Called by `MainWindow` whenever the active panel's analysis
        history changes -- a fresh fit, a panel/Workbench switch,
        undo/redo, or a project load -- to repopulate the Analysis
        History list and repoint Add/Remove Fit Curve at whichever result
        is current (`results` is `core.workbench.Workbench.
        analysis_results.all()`; `current` is whatever `AnalysisResultView`
        is showing right now -- always the *same object* MainWindow just
        passed to `show_result()`, never re-derived here).

        `current` sets `_current_result` directly -- it is deliberately
        NOT required to be a member of `results`. A `FitResult` with
        `source_panel_id=None` is never added to any panel's history (see
        `PanelResultHistory`/`Workbench.analysis_results`), so it can
        never appear in `results`, yet it can still be `current` (Results
        is showing it) -- Add/Remove Fit Curve must still target that
        exact result, never silently fall back to a stale, unrelated
        `_pending_fit` just because history has nothing recorded for it.
        Precedence is unconditional: an explicit `current` always wins;
        `_pending_fit` is only ever consulted by `_add_target()` when
        `current` is `None` (see that method's own docstring).

        Rebuilds the list with signals blocked so this programmatic
        repopulation never re-emits `history_result_selected` (that
        signal is for an actual click only; see `_on_history_row_changed`)."""
        self._history_results = list(results)
        current_result_id = current.result_id if current is not None else None

        self.history_list.blockSignals(True)
        self.history_list.clear()
        target_row = -1
        for i, (result, label) in enumerate(zip(results, self._history_item_labels(results))):
            item = QListWidgetItem(label)
            self.history_list.addItem(item)
            if result.result_id == current_result_id:
                target_row = i
        self.history_list.setCurrentRow(target_row)
        self.history_list.blockSignals(False)

        self.history_status_label.setVisible(not results)
        self.history_list.setVisible(bool(results))

        self._apply_current_result(current)

    def _apply_current_result(self, current: AnalysisResult | None) -> None:
        """Every current-result-dependent piece of this panel, synced from
        exactly one place -- shared by `sync_history` (a programmatic
        rebuild) and `_on_history_row_changed` (an actual click), so the
        scientist can never see one result selected in the History list
        while the XRD table/overlay/Curve-Fitting controls still show a
        DIFFERENT, stale result: Curve Fitting's own `_current_result`/
        Add-Remove-Fit-Curve state, the XRD section's loaded result
        (table/radiation/detection settings/overlay -- see `XRDAnalysis
        Section.load_result`'s own docstring), and which tool is visible,
        so "restore/display its result table and peak overlays" (an XRD
        result) or the Curve Fitting controls (a FitResult) is always
        what's actually on screen."""
        is_xrd_fit = isinstance(current, XRDPeakFitResult)
        self._current_result = current if isinstance(current, FitResult) else None
        self._refresh_fit_curve_buttons()
        # For an XRDPeakFitResult, keep whatever detection result is
        # loaded (the fitting subsection needs its peak list) and restore
        # the fit itself; otherwise load/clear the detection result as
        # before and clear any loaded fit.
        if not is_xrd_fit:
            self.xrd_section_widget.load_result(
                current if isinstance(current, XRDAnalysisResult) else None
            )
        self.xrd_section_widget.load_fit_result(current if is_xrd_fit else None)
        self.cv_section_widget.load_result(current if isinstance(current, CVCycleAnalysisResult) else None)
        self.raman_section_widget.load_result(current if isinstance(current, RamanAnalysisResult) else None)
        self.iv_section_widget.load_result(current if isinstance(current, IVAnalysisResult) else None)
        if isinstance(current, (XRDAnalysisResult, XRDPeakFitResult)):
            self.tool_combo.setCurrentText(_TOOL_XRD)
        elif isinstance(current, CVCycleAnalysisResult):
            self.tool_combo.setCurrentText(_TOOL_CV)
        elif isinstance(current, RamanAnalysisResult):
            self.tool_combo.setCurrentText(_TOOL_RAMAN)
        elif isinstance(current, IVAnalysisResult):
            self.tool_combo.setCurrentText(_TOOL_IV)
        elif isinstance(current, FitResult):
            self.tool_combo.setCurrentText(_TOOL_CURVE_FITTING)

    def _on_history_row_changed(self, row: int) -> None:
        """The scientist selected a different Analysis History entry --
        never fired for `sync_history`'s own programmatic rebuild (see
        its `blockSignals` guard). `row == -1` (nothing selected, e.g. an
        empty history) is a no-op: there's nothing to select or emit."""
        if row < 0 or row >= len(self._history_results):
            return
        result = self._history_results[row]
        self._apply_current_result(result)
        # Reselecting a different result makes any "Ready to add: ..."/
        # "Added to plot: ..." label from a still-pending fresh fit stale
        # -- it described *that* fit, not whatever's selected now.
        self.pending_fit_label.clear()
        self.pending_fit_label.setVisible(False)
        self.added_feedback_label.clear()
        self.added_feedback_label.setVisible(False)
        self.history_result_selected.emit(result)

    def _matching_series(self, result: FitResult) -> list[PlotSeries]:
        """Every `PlotSeries` in the *active* panel whose derived Dataset
        traces back to `result` -- matched by the stable `result_id`
        stored in `Dataset.metadata` (see `_on_add_fit_curve_clicked`),
        never by label (editable, non-unique) or any other heuristic."""
        return [
            s
            for s in self._figure.active_panel.series
            if s.dataset.metadata.get("result_id") == result.result_id
        ]

    def _refresh_fit_curve_buttons(self) -> None:
        """Recompute Add/Remove Fit Curve enable state from scratch --
        idempotent, safe to call as often as needed. 'Remove' always acts
        on `_current_result` specifically (an explicit History selection,
        or whatever MainWindow's `sync_history` last reported) -- it's
        meaningless for a merely-pending, not-yet-selected-anywhere fit,
        since nothing has told this panel it's the one to remove yet
        (mirrors the pre-History "must be told externally" contract).
        'Add' acts on `_add_target()` (falls back to `_pending_fit` when
        there's no History selection at all, e.g. a bare `AnalysisPanel`
        with no MainWindow wired up). Invariant: one `FitResult.result_id`
        maps to at most one generated `PlotSeries` in its panel, so
        whichever single result is being considered is always exactly one
        of Add/Remove enabled, the other not (see the class docstring)."""
        current_matches = self._matching_series(self._current_result) if self._current_result else []
        self._matched_fit_curve_series_ids = [s.id for s in current_matches]
        self.remove_fit_curve_button.setEnabled(bool(current_matches))

        add_target = self._add_target()
        add_matches = self._matching_series(add_target) if add_target else []
        self.add_fit_curve_button.setEnabled(add_target is not None and not add_matches)
