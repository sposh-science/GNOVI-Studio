from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gnovi_plot.gui.styles import STALE_COLOR, WARNING_COLOR
from gnovi_plot.gui.widgets.active_panel_label import ActivePanelLabel
from gnovi_plot.gui.widgets.collapsible_section import CollapsibleSection
from gnovi_plot.gui.widgets.scroll_safe_controls import (
    ScrollSafeComboBox,
    ScrollSafeDoubleSpinBox,
    ScrollSafeSpinBox,
)
from gnovi_plot.plotting.backends.matplotlib_backend import is_low_contrast
from gnovi_plot.plotting.figure import GnoviFigure, Panel, Panel3D, theme_color_cycle
from gnovi_plot.plotting.graph_library import GraphLibrary
from gnovi_plot.plotting.series import PlotSeries, PlotType
from gnovi_plot.plotting.series3d import Plot3DType, Series3D
from gnovi_plot.plotting.stacking import auto_stack_offsets, reset_offsets

_LINE_STYLE_OPTIONS = [
    ("Solid", "-"),
    ("Dashed", "--"),
    ("Dotted", ":"),
    ("Dash-dot", "-."),
]

_MARKER_OPTIONS = [
    ("None", ""),
    ("Circle", "o"),
    ("Square", "s"),
    ("Triangle", "^"),
    ("Diamond", "D"),
    ("Plus", "+"),
    ("Cross", "x"),
    ("Star", "*"),
]

# Same codes as `_MARKER_OPTIONS` minus "None" -- a 3D scatter point with no
# marker at all would render nothing, unlike a 2D line plot (where
# marker="" just means "no marker dots on the line", the line itself still
# visible). Mirrors the set `gui.dialogs.add_3d_scatter_dialog` used to
# offer (see this milestone's own architecture inspection on that dialog's
# retirement).
_MARKER_OPTIONS_3D = [opt for opt in _MARKER_OPTIONS if opt[1]]

_PLOT3D_TYPE_OPTIONS = [
    ("Scatter", Plot3DType.SCATTER),
    ("Line", Plot3DType.LINE),
    ("Line + Markers", Plot3DType.LINE_MARKER),
]

_HIST_MODE_OPTIONS = [
    ("Frequency", "frequency"),
    ("Percentage", "percentage"),
    ("Cumulative", "cumulative"),
]

_DEFAULT_COLOR = "#1f77b4"
_OFFSET_RANGE = 1e9


class PlotSeriesPanel(QWidget):
    """Lists every series on the currently active Panel and edits the
    selected one, plus (2D only) panel-wide stacked/offset controls.

    Editing a series mutates only that series instance; nothing else on the
    figure is touched. `changed` is emitted after every mutation so the
    owner can re-render the plot. Since `figure.series`/`add_series`/etc.
    delegate to `figure.active_panel`, this panel automatically follows
    whichever panel is active -- call `refresh()` again after switching
    panels to reload the list for the new one.

    Internally a `QStackedWidget` of two pages, switched on
    `isinstance(figure.active_panel, Panel3D)` in `refresh()` -- the 2D
    page (`PlotSeries`: line width/style, marker fill, histogram bins/mode,
    stacking offsets) and the 3D page (`Series3D`: a deliberately smaller
    field set, see that class's own docstring). Every EXISTING widget
    attribute this class exposed before 3D support (`series_list`,
    `remove_button`, `label_edit`, etc.) stays a direct attribute of this
    outer object, unmoved -- only which container widget currently PARENTS
    it changed (now one QStackedWidget page instead of this widget's own
    top-level layout directly), so no caller reaching into
    `panel.series_list`/`panel.label_edit`/etc. needed to change.
    """

    changed = Signal()

    def __init__(
        self,
        figure: GnoviFigure,
        get_graph_library: Callable[[], GraphLibrary] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._figure = figure
        self._updating = False
        self._low_contrast_series: list[PlotSeries] = []
        self._dark_mode = False

        self.active_panel_label = ActivePanelLabel(figure, get_graph_library)

        self._stack = QStackedWidget()
        self._page_2d = self._build_2d_page()
        self._page_3d = self._build_3d_page()
        self._stack.addWidget(self._page_2d)
        self._stack.addWidget(self._page_3d)

        layout = QVBoxLayout(self)
        layout.addWidget(self.active_panel_label)
        layout.addWidget(self._stack)
        layout.addStretch(1)

        self.refresh()

    # --- 2D page (PlotSeries) -----------------------------------------------

    def _build_2d_page(self) -> QWidget:
        self.series_list = QListWidget()
        self.move_up_button = QPushButton("Move Up")
        self.move_down_button = QPushButton("Move Down")
        # Issue #66: reordering and stacking are deliberately separate, so a
        # manually set Y offset is never overwritten by a move. The tooltips
        # say so, and point to Auto-Stack for re-stacking in the new order.
        _move_tip = (
            "Changes this series' position in the list and the legend. "
            "Y offsets are kept; click Auto-Stack Offsets to re-stack the "
            "curves in the new order."
        )
        self.move_up_button.setToolTip(_move_tip)
        self.move_down_button.setToolTip(_move_tip)
        self.remove_button = QPushButton("Remove Series")
        self.clear_button = QPushButton("Clear All")

        # Non-modal low-contrast warning for manually-colored series (see
        # `update_contrast_warnings`) -- never blocks anything, just surfaces
        # the option to fix it. Automatic (non-manual) colors are already
        # picked from a theme-appropriate cycle at assignment time (see
        # `plotting.figure.theme_color_cycle`) so they never trigger this.
        self.contrast_warning_label = QLabel("")
        self.contrast_warning_label.setWordWrap(True)
        self.contrast_warning_label.setStyleSheet(f"color: {WARNING_COLOR}; font-weight: 600;")
        self.contrast_warning_label.setVisible(False)
        self.optimize_colors_button = QPushButton("Optimize Colors for Theme")
        self.optimize_colors_button.setVisible(False)

        self.label_edit = QLineEdit()
        self.color_button = QPushButton()
        self.color_button.setFixedWidth(48)
        self.visible_check = QCheckBox("Visible")

        self.width_spin = ScrollSafeDoubleSpinBox()
        self.width_spin.setRange(0.5, 10.0)
        self.width_spin.setSingleStep(0.5)

        self.style_combo = ScrollSafeComboBox()
        for text, code in _LINE_STYLE_OPTIONS:
            self.style_combo.addItem(text, code)

        self.marker_combo = ScrollSafeComboBox()
        for text, code in _MARKER_OPTIONS:
            self.marker_combo.addItem(text, code)

        self.marker_size_spin = ScrollSafeDoubleSpinBox()
        self.marker_size_spin.setRange(1.0, 30.0)

        self.marker_filled_check = QCheckBox("Filled marker")
        self.marker_edge_width_spin = ScrollSafeDoubleSpinBox()
        self.marker_edge_width_spin.setRange(0.1, 10.0)
        self.marker_edge_width_spin.setSingleStep(0.1)

        self.alpha_spin = ScrollSafeDoubleSpinBox()
        self.alpha_spin.setRange(0.05, 1.0)
        self.alpha_spin.setSingleStep(0.05)

        self.zorder_spin = ScrollSafeDoubleSpinBox()
        self.zorder_spin.setRange(-100.0, 100.0)

        self.offset_label = QLabel("Y offset")
        self.offset_spin = ScrollSafeDoubleSpinBox()
        self.offset_spin.setRange(-_OFFSET_RANGE, _OFFSET_RANGE)
        self.offset_spin.setDecimals(4)
        # Qt's own automatic minimumSizeHint scales with the widest value
        # `_OFFSET_RANGE` (1e9) at 4 decimals could show, even though real
        # offsets are almost always short -- see the matching note on
        # `_make_limit_spin` in figure_properties_panel.py. A typed value
        # far past this width still scrolls within the field normally.
        self.offset_spin.setMinimumWidth(80)

        self.normalize_check = QCheckBox("Normalize to max")

        self.bins_label = QLabel("Bins")
        self.bins_spin = ScrollSafeSpinBox()
        self.bins_spin.setRange(0, 1000)
        self.bins_spin.setSpecialValueText("Auto")
        self.hist_mode_label = QLabel("Histogram mode")
        self.hist_mode_combo = ScrollSafeComboBox()
        for text, code in _HIST_MODE_OPTIONS:
            self.hist_mode_combo.addItem(text, code)
        # "Frequency" (the longest configured option) was driving this
        # combo's own natural minimumSizeHint -- see the matching note on
        # `figure_size_panel.font_family_combo` for the same pattern.
        self.hist_mode_combo.setMinimumWidth(80)

        list_group = QGroupBox("2D Series")
        list_layout = QVBoxLayout(list_group)
        list_layout.addWidget(self.series_list)
        # Move Up/Down on their own row, above Remove/Clear -- keeps the
        # drawer's minimum-content-width contribution from this panel the
        # same as before these two buttons existed (see
        # `main_window._side_drawer_min_width`, which sizes the left
        # drawer off each page's `minimumSizeHint().width()`): four
        # buttons across one row measurably widens that hint on Windows'
        # native button/font metrics versus Linux's offscreen-platform
        # metrics for the same labels, enough to tip the FORMAT drawer's
        # startup auto-collapse decision on Windows only. Two rows of two
        # keeps the row width (and therefore this panel's contribution to
        # that shared decision) unchanged; only the panel's height grows,
        # which `_side_drawer_min_width` never measures.
        move_buttons = QHBoxLayout()
        move_buttons.addWidget(self.move_up_button)
        move_buttons.addWidget(self.move_down_button)
        list_layout.addLayout(move_buttons)
        buttons = QHBoxLayout()
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.clear_button)
        list_layout.addLayout(buttons)
        list_layout.addWidget(self.contrast_warning_label)
        list_layout.addWidget(self.optimize_colors_button)

        props_group = QGroupBox("Series Properties")
        form = QFormLayout(props_group)
        form.addRow("Label", self.label_edit)
        form.addRow("Color", self.color_button)
        form.addRow("Line width", self.width_spin)
        form.addRow("Line style", self.style_combo)
        form.addRow("Marker", self.marker_combo)
        form.addRow("Marker size", self.marker_size_spin)
        form.addRow(self.marker_filled_check)
        form.addRow("Marker edge width", self.marker_edge_width_spin)
        form.addRow("Transparency", self.alpha_spin)
        form.addRow("Z-order", self.zorder_spin)
        form.addRow(self.offset_label, self.offset_spin)
        form.addRow(self.normalize_check)
        form.addRow(self.bins_label, self.bins_spin)
        form.addRow(self.hist_mode_label, self.hist_mode_combo)
        form.addRow(self.visible_check)

        self.offset_step_spin = ScrollSafeDoubleSpinBox()
        self.offset_step_spin.setRange(0.0, _OFFSET_RANGE)
        self.offset_step_spin.setDecimals(4)
        self.offset_step_spin.setSpecialValueText("Auto")
        self.offset_step_spin.setMinimumWidth(80)  # see the matching note on `offset_spin` above
        self.auto_stack_button = QPushButton("Auto-Stack Offsets")
        self.reset_offsets_button = QPushButton("Reset Offsets")
        self.auto_stack_button.setToolTip(
            "Sets the Y offset of every line and scatter series from its "
            "position in the series list: the first series stays at 0 "
            "(bottom), and each later one is one offset step higher. "
            "Replaces any offsets set by hand."
        )
        self.reset_offsets_button.setToolTip("Sets the Y offset of every line and scatter series back to 0.")

        stack_group = QGroupBox("Stacked / Offset Curves")
        stack_form = QFormLayout(stack_group)
        # "(0 = auto)" dropped -- redundant with `setSpecialValueText
        # ("Auto")` above, which already shows "Auto" directly in the field
        # itself at 0.
        stack_form.addRow("Offset step", self.offset_step_spin)
        stack_buttons = QHBoxLayout()
        stack_buttons.addWidget(self.auto_stack_button)
        stack_buttons.addWidget(self.reset_offsets_button)
        stack_form.addRow(stack_buttons)

        self.list_section = CollapsibleSection("2D Series", list_group)
        self.props_section = CollapsibleSection("Series Properties", props_group)
        self.stack_section = CollapsibleSection("Stacked / Offset Curves", stack_group)

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(self.list_section)
        page_layout.addWidget(self.props_section)
        page_layout.addWidget(self.stack_section)
        page_layout.addStretch(1)

        self.series_list.currentRowChanged.connect(self._on_selection_changed)
        self.move_up_button.clicked.connect(self._on_move_up_clicked)
        self.move_down_button.clicked.connect(self._on_move_down_clicked)
        self.remove_button.clicked.connect(self._on_remove_clicked)
        self.clear_button.clicked.connect(self._on_clear_clicked)
        self.label_edit.editingFinished.connect(self._apply_label)
        self.color_button.clicked.connect(self._pick_color)
        self.visible_check.toggled.connect(self._apply_visible)
        self.width_spin.valueChanged.connect(self._apply_width)
        self.style_combo.currentIndexChanged.connect(self._apply_style)
        self.marker_combo.currentIndexChanged.connect(self._apply_marker)
        self.marker_size_spin.valueChanged.connect(self._apply_marker_size)
        self.marker_filled_check.toggled.connect(self._apply_marker_filled)
        self.marker_edge_width_spin.valueChanged.connect(self._apply_marker_edge_width)
        self.alpha_spin.valueChanged.connect(self._apply_alpha)
        self.zorder_spin.valueChanged.connect(self._apply_zorder)
        self.offset_spin.valueChanged.connect(self._apply_offset)
        self.normalize_check.toggled.connect(self._apply_normalize)
        self.bins_spin.valueChanged.connect(self._apply_bins)
        self.hist_mode_combo.currentIndexChanged.connect(self._apply_hist_mode)

        self.auto_stack_button.clicked.connect(self._on_auto_stack)
        self.reset_offsets_button.clicked.connect(self._on_reset_offsets)
        self.optimize_colors_button.clicked.connect(self._on_optimize_colors)

        return page

    # --- 3D page (Series3D) --------------------------------------------------

    def _build_3d_page(self) -> QWidget:
        """`Series3D`'s field set (see that class's own docstring): label/
        plot type/color/marker/marker size/line style/line width/
        transparency/visible -- no marker fill, histogram, z-order, offset,
        or stacking, none of which `Series3D` has. Marker controls are
        shown for Scatter/Line + Markers and hidden for pure Line; line
        style/width are shown for Line/Line + Markers and hidden for pure
        Scatter (neither is ever meaningful there) -- see
        `_sync_3d_plot_type_visibility`."""
        self.series3d_list = QListWidget()
        self.remove_3d_button = QPushButton("Remove Series")
        self.clear_3d_button = QPushButton("Clear All")

        self.d3_label_edit = QLineEdit()
        self.d3_color_button = QPushButton()
        self.d3_color_button.setFixedWidth(48)
        self.d3_visible_check = QCheckBox("Visible")

        self.d3_plot_type_combo = ScrollSafeComboBox()
        for text, plot_type in _PLOT3D_TYPE_OPTIONS:
            self.d3_plot_type_combo.addItem(text, plot_type)

        self.d3_marker_label = QLabel("Marker")
        self.d3_marker_combo = ScrollSafeComboBox()
        for text, code in _MARKER_OPTIONS_3D:
            self.d3_marker_combo.addItem(text, code)

        self.d3_marker_size_label = QLabel("Marker size")
        self.d3_marker_size_spin = ScrollSafeDoubleSpinBox()
        self.d3_marker_size_spin.setRange(1.0, 30.0)

        self.d3_line_style_label = QLabel("Line style")
        self.d3_line_style_combo = ScrollSafeComboBox()
        for text, code in _LINE_STYLE_OPTIONS:
            self.d3_line_style_combo.addItem(text, code)

        self.d3_line_width_label = QLabel("Line width")
        self.d3_line_width_spin = ScrollSafeDoubleSpinBox()
        self.d3_line_width_spin.setRange(0.5, 10.0)
        self.d3_line_width_spin.setSingleStep(0.5)

        self.d3_alpha_spin = ScrollSafeDoubleSpinBox()
        self.d3_alpha_spin.setRange(0.05, 1.0)
        self.d3_alpha_spin.setSingleStep(0.05)

        # Non-modal low-contrast warning for manually-colored 3D series --
        # same mechanism/widgets as the 2D page's own `contrast_warning_
        # label`/`optimize_colors_button` (see `update_contrast_warnings`),
        # just a separate pair of widgets since the 3D page is a distinct
        # `QWidget` from the 2D page in this adaptive stack.
        self.d3_contrast_warning_label = QLabel("")
        self.d3_contrast_warning_label.setWordWrap(True)
        self.d3_contrast_warning_label.setStyleSheet(f"color: {WARNING_COLOR}; font-weight: 600;")
        self.d3_contrast_warning_label.setVisible(False)
        self.d3_optimize_colors_button = QPushButton("Optimize Colors for Theme")
        self.d3_optimize_colors_button.setVisible(False)

        list_group = QGroupBox("3D Series")
        list_layout = QVBoxLayout(list_group)
        list_layout.addWidget(self.series3d_list)
        buttons = QHBoxLayout()
        buttons.addWidget(self.remove_3d_button)
        buttons.addWidget(self.clear_3d_button)
        list_layout.addLayout(buttons)
        list_layout.addWidget(self.d3_contrast_warning_label)
        list_layout.addWidget(self.d3_optimize_colors_button)

        props_group = QGroupBox("Series Properties")
        form = QFormLayout(props_group)
        form.addRow("Label", self.d3_label_edit)
        form.addRow("Plot type", self.d3_plot_type_combo)
        form.addRow("Color", self.d3_color_button)
        form.addRow(self.d3_marker_label, self.d3_marker_combo)
        form.addRow(self.d3_marker_size_label, self.d3_marker_size_spin)
        form.addRow(self.d3_line_style_label, self.d3_line_style_combo)
        form.addRow(self.d3_line_width_label, self.d3_line_width_spin)
        form.addRow("Transparency", self.d3_alpha_spin)
        form.addRow(self.d3_visible_check)

        self.list_section_3d = CollapsibleSection("3D Series", list_group)
        self.props_section_3d = CollapsibleSection("Series Properties", props_group)

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(self.list_section_3d)
        page_layout.addWidget(self.props_section_3d)
        page_layout.addStretch(1)

        self.series3d_list.currentRowChanged.connect(self._on_3d_selection_changed)
        self.remove_3d_button.clicked.connect(self._on_3d_remove_clicked)
        self.clear_3d_button.clicked.connect(self._on_3d_clear_clicked)
        self.d3_label_edit.editingFinished.connect(self._apply_3d_label)
        self.d3_plot_type_combo.currentIndexChanged.connect(self._apply_3d_plot_type)
        self.d3_color_button.clicked.connect(self._pick_3d_color)
        self.d3_visible_check.toggled.connect(self._apply_3d_visible)
        self.d3_marker_combo.currentIndexChanged.connect(self._apply_3d_marker)
        self.d3_marker_size_spin.valueChanged.connect(self._apply_3d_marker_size)
        self.d3_line_style_combo.currentIndexChanged.connect(self._apply_3d_line_style)
        self.d3_line_width_spin.valueChanged.connect(self._apply_3d_line_width)
        self.d3_alpha_spin.valueChanged.connect(self._apply_3d_alpha)
        self.d3_optimize_colors_button.clicked.connect(self._on_optimize_colors)

        return page

    def _sync_3d_plot_type_visibility(self, plot_type: Plot3DType) -> None:
        show_marker = plot_type in (Plot3DType.SCATTER, Plot3DType.LINE_MARKER)
        show_line = plot_type in (Plot3DType.LINE, Plot3DType.LINE_MARKER)
        self.d3_marker_label.setVisible(show_marker)
        self.d3_marker_combo.setVisible(show_marker)
        self.d3_marker_size_label.setVisible(show_marker)
        self.d3_marker_size_spin.setVisible(show_marker)
        self.d3_line_style_label.setVisible(show_line)
        self.d3_line_style_combo.setVisible(show_line)
        self.d3_line_width_label.setVisible(show_line)
        self.d3_line_width_spin.setVisible(show_line)

    @staticmethod
    def _item_text(series: PlotSeries | Series3D) -> str:
        return f"{series.label}  [stale — re-add]" if series.stale else series.label

    def set_figure(self, figure: GnoviFigure) -> None:
        """Repoint this panel at a different `GnoviFigure` (e.g. after
        Open/New Project swaps the active figure) and reload from it."""
        self._figure = figure
        self.refresh()

    def refresh(self, select_id: str | None = None) -> None:
        self.active_panel_label.refresh(self._figure)
        if isinstance(self._figure.active_panel, Panel3D):
            self._stack.setCurrentWidget(self._page_3d)
            self._refresh_3d_page(select_id=select_id)
        else:
            self._stack.setCurrentWidget(self._page_2d)
            self._refresh_2d_page(select_id=select_id)

    def _refresh_2d_page(self, select_id: str | None = None) -> None:
        self.series_list.blockSignals(True)
        self.series_list.clear()
        target_row = -1
        for i, series in enumerate(self._figure.series):
            item = QListWidgetItem(self._item_text(series))
            if series.stale:
                item.setForeground(QColor(STALE_COLOR))
            item.setData(Qt.UserRole, series.id)
            self.series_list.addItem(item)
            if select_id is not None and series.id == select_id:
                target_row = i
        self.series_list.blockSignals(False)

        if target_row >= 0:
            self.series_list.setCurrentRow(target_row)
        elif self.series_list.count() > 0:
            self.series_list.setCurrentRow(0)
        else:
            self.series_list.setCurrentRow(-1)
            self._on_selection_changed(-1)

    def _current_series(self) -> PlotSeries | None:
        item = self.series_list.currentItem()
        if item is None:
            return None
        return self._figure.get_series(item.data(Qt.UserRole))

    def _set_editors_enabled(self, enabled: bool) -> None:
        for widget in (
            self.label_edit,
            self.color_button,
            self.visible_check,
            self.width_spin,
            self.style_combo,
            self.marker_combo,
            self.marker_size_spin,
            self.marker_filled_check,
            self.marker_edge_width_spin,
            self.alpha_spin,
            self.zorder_spin,
            self.offset_spin,
            self.normalize_check,
            self.bins_spin,
            self.hist_mode_combo,
        ):
            widget.setEnabled(enabled)

    def _set_color_swatch(self, button: QPushButton, color: str | None) -> None:
        button.setStyleSheet(f"background-color: {color or _DEFAULT_COLOR};")

    def _update_move_button_state(self, row: int) -> None:
        """Move Up/Down enabled state from `row`'s position alone -- no
        selection (-1) or a single-series list disables both; the first
        row disables Move Up, the last disables Move Down."""
        count = self.series_list.count()
        self.move_up_button.setEnabled(row > 0)
        self.move_down_button.setEnabled(0 <= row < count - 1)

    def _on_selection_changed(self, row: int) -> None:
        series = self._current_series()
        self._set_editors_enabled(series is not None)
        self._update_move_button_state(row)
        if series is None:
            return

        self._updating = True
        self.label_edit.setText(series.label)
        self._set_color_swatch(self.color_button, series.color)
        self.visible_check.setChecked(series.visible)
        self.width_spin.setValue(series.line_width)
        self.style_combo.setCurrentIndex(max(self.style_combo.findData(series.line_style), 0))
        self.marker_combo.setCurrentIndex(max(self.marker_combo.findData(series.marker), 0))
        self.marker_size_spin.setValue(series.marker_size)
        self.marker_filled_check.setChecked(series.marker_filled)
        self.marker_edge_width_spin.setValue(series.marker_edge_width)
        self.alpha_spin.setValue(series.alpha)
        self.zorder_spin.setValue(series.zorder)

        is_histogram = series.plot_type == PlotType.HISTOGRAM
        self.bins_label.setVisible(is_histogram)
        self.bins_spin.setVisible(is_histogram)
        self.hist_mode_label.setVisible(is_histogram)
        self.hist_mode_combo.setVisible(is_histogram)
        if is_histogram:
            self.bins_spin.setValue(0 if series.bins == "auto" else int(series.bins))
            self.hist_mode_combo.setCurrentIndex(max(self.hist_mode_combo.findData(series.hist_mode), 0))

        self.offset_label.setVisible(not is_histogram)
        self.offset_spin.setVisible(not is_histogram)
        self.normalize_check.setVisible(not is_histogram)
        if not is_histogram:
            self.offset_spin.setValue(series.y_offset)
            self.normalize_check.setChecked(series.normalize_to_max)
        self._updating = False

    def _refresh_current_item_text(self) -> None:
        item = self.series_list.currentItem()
        series = self._current_series()
        if item is not None and series is not None:
            item.setText(self._item_text(series))

    def _apply_label(self) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.label = self.label_edit.text()
        self._refresh_current_item_text()
        self.changed.emit()

    def _pick_color(self) -> None:
        series = self._current_series()
        if series is None:
            return
        initial = QColor(series.color or _DEFAULT_COLOR)
        color = QColorDialog.getColor(initial, self, "Series Color")
        if not color.isValid():
            return
        series.color = color.name()
        # Explicit user choice -- never silently overridden by a later
        # theme switch or "Optimize Colors for Theme" auto-pass (see
        # `update_contrast_warnings`/`_on_optimize_colors` below).
        series.color_is_manual = True
        self._set_color_swatch(self.color_button, series.color)
        self.update_contrast_warnings(self._dark_mode)
        self.changed.emit()

    def _apply_visible(self, checked: bool) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.visible = checked
        self.changed.emit()

    def _apply_width(self, value: float) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.line_width = value
        self.changed.emit()

    def _apply_style(self, _index: int) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.line_style = self.style_combo.currentData()
        self.changed.emit()

    def _apply_marker(self, _index: int) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.marker = self.marker_combo.currentData()
        self.changed.emit()

    def _apply_marker_size(self, value: float) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.marker_size = value
        self.changed.emit()

    def _apply_marker_filled(self, checked: bool) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.marker_filled = checked
        self.changed.emit()

    def _apply_marker_edge_width(self, value: float) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.marker_edge_width = value
        self.changed.emit()

    def _apply_alpha(self, value: float) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.alpha = value
        self.changed.emit()

    def _apply_zorder(self, value: float) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.zorder = value
        self.changed.emit()

    def _apply_offset(self, value: float) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.y_offset = value
        self.changed.emit()

    def _apply_normalize(self, checked: bool) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.normalize_to_max = checked
        self.changed.emit()

    def _apply_bins(self, value: int) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.bins = "auto" if value == 0 else value
        self.changed.emit()

    def _apply_hist_mode(self, _index: int) -> None:
        series = self._current_series()
        if series is None or self._updating:
            return
        series.hist_mode = self.hist_mode_combo.currentData()
        self.changed.emit()

    def _on_move_up_clicked(self) -> None:
        self._move_selected_series(-1)

    def _on_move_down_clicked(self) -> None:
        self._move_selected_series(1)

    def _move_selected_series(self, delta: int) -> None:
        """Shift the selected series one logical position (-1 up, +1 down)
        within the active panel -- a pure list-position change (see
        `Panel.move_series`), never touching Z-order or any other series
        property. A boundary/no-op move (nothing selected, or already at
        the first/last position) returns False from the model and this
        deliberately skips both refresh() and changed.emit() -- the UI
        buttons are already disabled at a boundary (`_update_move_button_
        state`), so this only matters as a safety net."""
        series = self._current_series()
        if series is None:
            return
        if not self._figure.active_panel.move_series(series.id, delta):
            return
        self.refresh(select_id=series.id)
        self.changed.emit()

    def _on_remove_clicked(self) -> None:
        series = self._current_series()
        if series is None:
            return
        self._figure.remove_series(series.id)
        self.refresh()
        self.changed.emit()

    def _on_clear_clicked(self) -> None:
        self._figure.clear_series()
        self.refresh()
        self.changed.emit()

    def _on_auto_stack(self) -> None:
        step = self.offset_step_spin.value() or None
        used_step = auto_stack_offsets(self._figure.active_panel, step=step)
        self._updating = True
        self.offset_step_spin.setValue(used_step)
        self._updating = False
        self._on_selection_changed(self.series_list.currentRow())
        self.changed.emit()

    def _on_reset_offsets(self) -> None:
        reset_offsets(self._figure.active_panel)
        self._on_selection_changed(self.series_list.currentRow())
        self.changed.emit()

    # --- Theme-aware contrast warning (manual colors only) -----------------

    def update_contrast_warnings(self, dark_mode: bool) -> None:
        """Refresh the non-modal low-contrast banner for the active panel's
        visible, manually-colored series against the current Plot Theme.
        Call after every render (theme switch, series edit, panel switch) --
        see `MainWindow._rerender`. Never changes a color itself.

        Works identically for `Panel`/`PlotSeries` and `Panel3D`/
        `Series3D` -- both expose the same `.visible`/`.stale`/
        `.color_is_manual`/`.color` field names, and `is_low_contrast`
        itself is format-agnostic, so this is the exact same algorithm
        2D already used, only now also applied when the active panel is a
        `Panel3D`; there is no second contrast check to maintain. Which
        page's banner widgets get shown/hidden is the only thing that
        depends on the active panel's type."""
        self._dark_mode = dark_mode
        panel = self._figure.active_panel
        self._low_contrast_series = [
            series
            for series in panel.series
            if series.visible
            and not series.stale
            and series.color_is_manual
            and series.color
            and is_low_contrast(series.color, dark_mode)
        ]
        count = len(self._low_contrast_series)
        text = ""
        if count:
            noun = "series has" if count == 1 else "series have"
            text = f"{count} {noun} low contrast on the current plot background."
        is_3d = isinstance(panel, Panel3D)
        self.contrast_warning_label.setText(text if not is_3d else "")
        self.contrast_warning_label.setVisible(bool(count) and not is_3d)
        self.optimize_colors_button.setVisible(bool(count) and not is_3d)
        self.d3_contrast_warning_label.setText(text if is_3d else "")
        self.d3_contrast_warning_label.setVisible(bool(count) and is_3d)
        self.d3_optimize_colors_button.setVisible(bool(count) and is_3d)

    def _on_optimize_colors(self) -> None:
        """Explicit, user-triggered re-color of the currently flagged
        low-contrast manual colors from the theme-appropriate cycle --
        the only way a manually chosen color ever changes (see
        `PlotSeries.color_is_manual`/`Series3D.color_is_manual`). Shared by
        both pages' "Optimize Colors for Theme" buttons -- `_low_contrast_
        series` already holds whichever type is currently relevant (see
        `update_contrast_warnings`), so no branching is needed here beyond
        picking the right "currently selected series" accessor to restore
        the selection afterward."""
        cycle = theme_color_cycle(self._dark_mode)
        for i, series in enumerate(self._low_contrast_series):
            series.color = cycle[i % len(cycle)]
            series.color_is_manual = False
        is_3d = isinstance(self._figure.active_panel, Panel3D)
        current = self._current_3d_series() if is_3d else self._current_series()
        self.refresh(select_id=current.id if current is not None else None)
        self.update_contrast_warnings(self._dark_mode)
        self.changed.emit()

    # --- 3D page behavior ----------------------------------------------------

    def _refresh_3d_page(self, select_id: str | None = None) -> None:
        panel = self._figure.active_panel
        series_list = panel.series if isinstance(panel, Panel3D) else []

        self.series3d_list.blockSignals(True)
        self.series3d_list.clear()
        target_row = -1
        for i, series in enumerate(series_list):
            item = QListWidgetItem(self._item_text(series))
            if series.stale:
                item.setForeground(QColor(STALE_COLOR))
            item.setData(Qt.UserRole, series.id)
            self.series3d_list.addItem(item)
            if select_id is not None and series.id == select_id:
                target_row = i
        self.series3d_list.blockSignals(False)

        if target_row >= 0:
            self.series3d_list.setCurrentRow(target_row)
        elif self.series3d_list.count() > 0:
            self.series3d_list.setCurrentRow(0)
        else:
            self.series3d_list.setCurrentRow(-1)
            self._on_3d_selection_changed(-1)

    def _current_3d_series(self) -> Series3D | None:
        item = self.series3d_list.currentItem()
        if item is None:
            return None
        panel = self._figure.active_panel
        if not isinstance(panel, Panel3D):
            return None
        return panel.get_series(item.data(Qt.UserRole))

    def _set_3d_editors_enabled(self, enabled: bool) -> None:
        for widget in (
            self.d3_label_edit,
            self.d3_plot_type_combo,
            self.d3_color_button,
            self.d3_visible_check,
            self.d3_marker_combo,
            self.d3_marker_size_spin,
            self.d3_line_style_combo,
            self.d3_line_width_spin,
            self.d3_alpha_spin,
        ):
            widget.setEnabled(enabled)

    def _on_3d_selection_changed(self, _row: int) -> None:
        series = self._current_3d_series()
        self._set_3d_editors_enabled(series is not None)
        if series is None:
            return
        self._updating = True
        self.d3_label_edit.setText(series.label)
        self.d3_plot_type_combo.setCurrentIndex(max(self.d3_plot_type_combo.findData(series.plot_type), 0))
        self._sync_3d_plot_type_visibility(series.plot_type)
        self._set_color_swatch(self.d3_color_button, series.color)
        self.d3_visible_check.setChecked(series.visible)
        self.d3_marker_combo.setCurrentIndex(max(self.d3_marker_combo.findData(series.marker), 0))
        self.d3_marker_size_spin.setValue(series.marker_size)
        self.d3_line_style_combo.setCurrentIndex(max(self.d3_line_style_combo.findData(series.line_style), 0))
        self.d3_line_width_spin.setValue(series.line_width)
        self.d3_alpha_spin.setValue(series.alpha)
        self._updating = False

    def _refresh_current_3d_item_text(self) -> None:
        item = self.series3d_list.currentItem()
        series = self._current_3d_series()
        if item is not None and series is not None:
            item.setText(self._item_text(series))

    def _apply_3d_label(self) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        series.label = self.d3_label_edit.text()
        self._refresh_current_3d_item_text()
        self.changed.emit()

    def _apply_3d_plot_type(self, _index: int) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        # `QComboBox.currentData()` round-trips a str-subclassed Enum
        # through QVariant and hands back a plain `str` (same Qt quirk
        # `dataset_panel._current_plot_type` documents for 2D, and
        # `plot3d_panel.Plot3DPanel._on_add_clicked` normalizes on
        # creation) -- normalize here too, or a plot-type EDIT (as opposed
        # to a fresh Add) would silently downgrade `series.plot_type` to a
        # plain string that crashes `to_dict()` on save.
        raw_plot_type = self.d3_plot_type_combo.currentData()
        series.plot_type = raw_plot_type if isinstance(raw_plot_type, Plot3DType) else Plot3DType(raw_plot_type)
        self._sync_3d_plot_type_visibility(series.plot_type)
        self.changed.emit()

    def _pick_3d_color(self) -> None:
        series = self._current_3d_series()
        if series is None:
            return
        initial = QColor(series.color or _DEFAULT_COLOR)
        color = QColorDialog.getColor(initial, self, "Series Color")
        if not color.isValid():
            return
        series.color = color.name()
        series.color_is_manual = True
        self._set_color_swatch(self.d3_color_button, series.color)
        self.changed.emit()

    def _apply_3d_visible(self, checked: bool) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        series.visible = checked
        self.changed.emit()

    def _apply_3d_marker(self, _index: int) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        series.marker = self.d3_marker_combo.currentData()
        self.changed.emit()

    def _apply_3d_marker_size(self, value: float) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        series.marker_size = value
        self.changed.emit()

    def _apply_3d_line_style(self, _index: int) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        series.line_style = self.d3_line_style_combo.currentData()
        self.changed.emit()

    def _apply_3d_line_width(self, value: float) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        series.line_width = value
        self.changed.emit()

    def _apply_3d_alpha(self, value: float) -> None:
        series = self._current_3d_series()
        if series is None or self._updating:
            return
        series.alpha = value
        self.changed.emit()

    def _on_3d_remove_clicked(self) -> None:
        panel = self._figure.active_panel
        series = self._current_3d_series()
        if series is None or not isinstance(panel, Panel3D):
            return
        panel.remove_series(series.id)
        self.refresh()
        self.changed.emit()

    def _on_3d_clear_clicked(self) -> None:
        panel = self._figure.active_panel
        if not isinstance(panel, Panel3D):
            return
        panel.clear_series()
        self.refresh()
        self.changed.emit()
