from __future__ import annotations

from enum import Enum

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from gnovi_plot.gui.styles import ACTIVE_PANEL_BADGE_COLOR
from gnovi_plot.plotting.backends.matplotlib_backend import (
    apply_figure_layout,
    build_projection_aware_axes,
    fit_panel_legends_to_axes,
    render_figure,
    render_panel_with_figure_background,
)
from gnovi_plot.plotting.figure import GnoviFigure, Panel, Panel3D

# Interactive-only chrome, kept out of scientific output two different
# ways: the active-panel badge is a separate Qt widget never added to the
# Matplotlib Figure at all (see `_ActivePanelBadge`), so it structurally
# cannot appear in any export. The reference cursor below, in contrast, IS
# drawn as real Matplotlib `Line2D` artists directly on the live Figure
# (see `update_reference_cursor`) -- since that same live Figure is now
# GNOVI Export Figure's own WYSIWYG source (see the class docstring), any
# caller saving it must explicitly call `clear_reference_cursor()` first
# (see `gui.dialogs.export_figure_dialog.ExportFigureDialog
# ._hide_gui_only_overlays` and `gui.main_window._CursorSafeNavigationToolbar`).
_CURSOR_COLOR = "#8a8f99"
_ACTIVE_PANEL_BADGE_MARGIN_PX = 6

# XRD peak-fit transient overlay (see `set_analysis_overlay` / gui.widgets.
# xrd_analysis_section's "Peak Profile Fitting" subsection). Same live-only,
# never-in-export contract as the peak-marker overlay -- the artists all go
# into `_analysis_overlay_artists`, which `clear_gui_only_overlays()` already
# strips before any figure-to-disk path.
_FIT_SPAN_COLOR = "#8a8f99"
_FIT_SPAN_ALPHA = 0.12
_FIT_TOTAL_COLOR = "#2e7d32"
_FIT_BASELINE_COLOR = "#8a8f99"


class ReferenceCursorMode(str, Enum):
    """On-screen-only crosshair/reference-line overlay that follows the
    mouse, independent of the fixed-width status-bar coordinate readout
    (see MainWindow._on_mouse_move)."""

    OFF = "off"
    X_LINE = "x"
    Y_LINE = "y"
    CROSSHAIR = "crosshair"


class _ActivePanelBadge(QLabel):
    """GUI-only "which panel is active" indicator -- a plain Qt child
    widget floating above the canvas, entirely separate from the
    Matplotlib Figure/Axes. Never a spine/border highlight: scientific
    axes styling (spine color/width, exactly as the user configured it in
    Axes settings) is never touched to indicate selection. Since this is
    a Qt widget drawn by Qt's own compositor on top of the canvas -- not a
    Matplotlib artist -- it structurally cannot appear in `ax.figure`'s own
    rendering, and therefore never appears in Matplotlib's toolbar "Save",
    nor in any PNG/TIFF/SVG/PDF export (those all render a fresh, separate
    `Figure` -- see `export.figure_export` -- that this widget was never
    part of to begin with)."""

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setStyleSheet(
            f"background-color: {ACTIVE_PANEL_BADGE_COLOR}; color: white; "
            "font-weight: 600; font-size: 8pt; padding: 2px 7px; border-radius: 8px;"
        )
        self.hide()


class PlotCanvas(FigureCanvasQTAgg):
    """Interactive multi-panel Matplotlib canvas embedded in the GUI.

    Keeps the Matplotlib Axes grid in sync with `GnoviFigure.layout`, but
    delegates the actual drawing to `plotting.backends.matplotlib_backend`
    so the exact same code path renders on-screen and into exported files.
    `self.figure` -- this canvas's own live Matplotlib Figure -- is also
    the WYSIWYG export source: `gui.dialogs.export_figure_dialog` saves it
    directly via `export.figure_export.export_live_figure` for "Complete
    Figure"/"Active Panel" export, exactly like the Matplotlib navigation
    toolbar's own "Save" button does, rather than reconstructing a second
    Figure. (`export.figure_export.export_figure` still builds its own
    fresh, correctly-sized Figure for headless/scripted use -- a
    `GnoviFigure` model with no live canvas involved at all.)

    When `GnoviFigure.lock_aspect_ratio` is set, the canvas stays fully
    responsive to workspace resizing but letterboxes/pillarboxes the actual
    subplot grid within it so the configured `figure_width_in` /
    `figure_height_in` aspect ratio is always what's previewed, rather than
    stretching to fill whatever shape the splitter happens to be -- see
    `_letterbox_rect`.

    After every render (and on every resize), also runs
    `matplotlib_backend.fit_panel_legends_to_axes` -- a preview-only pass
    that shrinks a panel's on-screen legend (padding, then font size, down
    to a readability floor) if it would otherwise overflow into a
    neighboring panel, WITHOUT touching the configured
    `Panel.legend_fontsize`/`GnoviFigure.legend_font_size`. Since GNOVI's
    own Export Figure now saves this exact live Figure, an exported legend
    reflects whatever's genuinely on screen at export time (true WYSIWYG,
    matching the Matplotlib toolbar's own Save) -- the headless
    `export.figure_export.export_figure` path (no live canvas) never
    shrinks anything, always using the exact configured size.

    Which panel is active is shown by `_ActivePanelBadge`, a plain Qt
    overlay widget positioned over the active Axes -- never a spine/border
    color change on the Axes themselves (scientific axes styling and GUI
    selection state stay completely separate). Being a Qt widget, not a
    Matplotlib artist, it structurally can't appear in Matplotlib's
    toolbar "Save" or any export.

    Focus mode (`render(..., focused_panel=...)`, see that method's own
    docstring) shows exactly one Panel alone, filling the whole plotting
    area, without ever touching `GnoviFigure.layout`/`.panels` -- purely a
    change to what THIS canvas renders. `self.is_focused`/
    `self._focused_panel_index` track this so `panel_index_for_axes`/
    `active_axes` keep mapping the one Axes actually on screen back to its
    real position in `figure.panels`, never assuming Axes index == Panel
    index (only true outside Focus mode).
    """

    def __init__(self, parent=None):
        figure = Figure()
        super().__init__(figure)
        self.setParent(parent)
        self._layout: tuple[int, int] | None = None
        # Which cells (in `figure.panels` order) are 3D -- part of the
        # rebuild-cache key alongside `self._layout` below (see
        # `_ensure_layout`): converting one Panel to/from Panel3D at an
        # UNCHANGED grid position never changes `(rows, cols)`, but still
        # requires rebuilding that one Axes with the matching projection.
        self._projection_flags: tuple[bool, ...] | None = None
        self.axes_list: list = []
        self._last_figure: GnoviFigure | None = None
        self._last_dark_mode: bool = False
        # The MODEL index (in `figure.panels`, never a canvas-local
        # `axes_list` index) of the Panel currently shown alone in Focus
        # mode, or None outside Focus -- set fresh on every `render()`
        # call from whichever `focused_panel` it was given, this is what
        # lets `panel_index_for_axes`/`active_axes` below correctly map
        # the ONE Axes Focus mode actually draws back to its real model
        # position, instead of assuming Axes index == Panel index (true in
        # normal mode, false in Focus mode -- see `render`'s docstring).
        self._focused_panel_index: int | None = None
        self._last_focused_panel: Panel | Panel3D | None = None
        self._cursor_mode: ReferenceCursorMode = ReferenceCursorMode.OFF
        self._cursor_artists: list = []
        # XRD peak-marker/label and background/smoothing-preview overlays
        # (see gui.widgets.xrd_analysis_section.XRDAnalysisSection's own
        # docstring for why these are LIVE-ONLY, reconstructed from the
        # current XRDAnalysisResult rather than persisted Panel/figure
        # state): plain Matplotlib artists drawn directly on the active
        # panel's Axes, cleared and never reused across a render() (which
        # already ax.cla()s every Axes -- same "drop stale refs, never
        # .remove() them" convention as _cursor_artists above).
        self._analysis_overlay_artists: list = []
        # CV analysis overlay (selected-cycle tint, sweep tint, switching-
        # potential line, candidate / enabled peak markers) -- same LIVE-
        # ONLY contract as the XRD overlay above: reconstructed each render
        # from the current CVCycleAnalysisResult, never persisted, never in
        # a publication export (see `ExportFigureDialog._hide_gui_only_
        # overlays`).
        self._cv_overlay_artists: list = []
        self._active_panel_badge = _ActivePanelBadge(self)
        self._ensure_layout((1, 1), [Panel()])

    def _ensure_layout(self, layout: tuple[int, int], panels: list[Panel | Panel3D]) -> None:
        """Rebuild the Axes grid to `layout`, one Axes per `panels[i]` (same
        order), each with `projection="3d"` exactly where `panels[i]` is a
        `Panel3D` -- via `build_projection_aware_axes`, see that function's
        own docstring for why a per-cell choice, made here rather than a
        uniform `self.figure.subplots(...)` call, is what makes a mixed
        2D/3D Figure possible at all. No-ops if neither the grid shape nor
        which cells are 3D actually changed since the last call -- rebuild-
        cache key is `(layout, tuple(isinstance(p, Panel3D) for p in
        panels))`, since converting one Panel to/from Panel3D at an
        UNCHANGED grid position never changes `layout` alone."""
        projection_flags = tuple(isinstance(p, Panel3D) for p in panels)
        if layout == self._layout and projection_flags == self._projection_flags:
            return
        rows, cols = layout
        self.figure.clear()
        self.axes_list = build_projection_aware_axes(self.figure, rows, cols, panels)
        self._layout = layout
        self._projection_flags = projection_flags

    @property
    def axes(self):
        """Backward-compatible alias for the first panel's Axes."""
        return self.axes_list[0]

    @property
    def is_focused(self) -> bool:
        return self._focused_panel_index is not None

    def active_axes(self, figure: GnoviFigure):
        """The Axes for `figure`'s currently active panel -- in Focus mode
        (`self.is_focused`) that's always the one Axes actually drawn
        (`axes_list[0]`), regardless of what `figure.active_panel_index`
        numerically is, since Focus never resizes `axes_list` to match it."""
        if self.is_focused:
            return self.axes_list[0]
        return self.axes_list[figure.active_panel_index]

    def panel_index_for_axes(self, ax) -> int | None:
        """The MODEL panel index `ax` belongs to (e.g. from a click event's
        `event.inaxes`), or None if `ax` isn't one of ours. In Focus mode,
        the only Axes we own (`axes_list[0]`) maps back to
        `self._focused_panel_index` -- the focused Panel's real position
        in `figure.panels` -- never to the canvas-local index `0`."""
        if self.is_focused:
            return self._focused_panel_index if ax is self.axes_list[0] else None
        try:
            return self.axes_list.index(ax)
        except ValueError:
            return None

    def render(
        self, figure: GnoviFigure, *, dark_mode: bool = False, focused_panel: Panel | Panel3D | None = None
    ) -> None:
        """Fully redraw from `figure` -- every panel normally, or (when
        `focused_panel` is given) exactly that one Panel alone, occupying
        the whole plotting area ("Focus mode"). `focused_panel` must be
        one of `figure.panels` (the SAME object -- never a clone); Focus
        never touches `figure.layout`/`figure.panels` to achieve this, it
        only changes what THIS CANVAS renders -- see
        `gui.main_window.MainWindow._focus_panel`'s own docstring for the
        full "why" (no clone, no Workbench, no model mutation).

        Reusing `render_panel` directly (via `matplotlib_backend.
        render_panel_with_figure_background`, never `render_figure`'s
        zip-over-`figure.panels` loop, which assumes `len(axes_list) ==
        len(figure.panels)` -- never true in Focus mode) is what keeps
        Focus-mode rendering byte-identical to how that same Panel would
        render normally, with no second rendering implementation.

        Reading a series' data never mutates the underlying
        Dataset.dataframe (see plotting.backends.matplotlib_backend).
        `dark_mode` only affects this on-screen preview -- exported
        figures resolve their own background independently (see
        `export.figure_export`)."""
        if focused_panel is not None:
            self._ensure_layout((1, 1), [focused_panel])
            self._focused_panel_index = figure.panels.index(focused_panel)
            render_panel_with_figure_background(self.axes_list[0], focused_panel, figure, dark_mode=dark_mode)
        else:
            self._ensure_layout(figure.layout, figure.panels)
            render_figure(self.axes_list, figure, dark_mode=dark_mode)
            self._focused_panel_index = None
        # render_panel() calls ax.cla() on every panel above, which already
        # discarded any previously-drawn reference-cursor artists -- drop
        # our stale references too (without calling .remove() on them: cla()
        # already did, and doing so again raises).
        self._cursor_artists = []
        self._analysis_overlay_artists = []
        self._cv_overlay_artists = []
        self._last_figure = figure
        self._last_dark_mode = dark_mode
        self._last_focused_panel = focused_panel
        self._apply_layout(figure)
        self.draw()  # synchronous: fit_panel_legends_to_axes/badge positioning need real extents
        self._fit_legends(figure, dark_mode, focused_panel)
        self._update_active_panel_badge(figure)
        self.draw_idle()

    def _fit_legends(
        self, figure: GnoviFigure, dark_mode: bool, focused_panel: Panel | Panel3D | None
    ) -> None:
        """`fit_panel_legends_to_axes` (via `_legend_kwargs`) reads `Panel`-
        only legend fields `Panel3D` still doesn't have (`legend_ncol`/
        `legend_frameon`/`legend_fontsize`/`legend_title` -- `Panel3D`'s own
        legend support is deliberately smaller, see that class's own
        docstring), so every `Panel3D`/its Axes must be excluded from the
        `(axes_list, panels)` pairs handed to it, never just left for it to
        silently skip (it would `AttributeError` on `panel.legend_fontsize`,
        not skip cleanly, since that call assumes every panel it's given is
        2D). `Panel3D`'s own legend always renders at its full configured
        size -- no preview-only shrink-to-fit pass, unlike 2D (see
        `render_panel_3d`'s own legend block; "do not overbuild" for this
        milestone)."""
        if focused_panel is not None:
            if not isinstance(focused_panel, Panel3D):
                fit_panel_legends_to_axes(self.axes_list, figure, dark_mode=dark_mode, panels=[focused_panel])
            return
        pairs = [(ax, panel) for ax, panel in zip(self.axes_list, figure.panels) if not isinstance(panel, Panel3D)]
        if pairs:
            legend_axes, legend_panels = zip(*pairs)
            fit_panel_legends_to_axes(list(legend_axes), figure, dark_mode=dark_mode, panels=list(legend_panels))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Keep an aspect-locked preview correctly letterboxed, any panel's
        # on-screen legend correctly fitted, and the active-panel badge
        # correctly positioned, as the workspace resizes (splitter drags,
        # drawer collapse/expand, window resize) -- without waiting for the
        # next content change.
        if self._last_figure is not None:
            self._apply_layout(self._last_figure)
            self.draw()
            self._fit_legends(self._last_figure, self._last_dark_mode, self._last_focused_panel)
            self._update_active_panel_badge(self._last_figure)
            self.draw_idle()

    def _apply_layout(self, figure: GnoviFigure) -> None:
        apply_figure_layout(self.figure, figure, rect=self._letterbox_rect(figure))

    def _letterbox_rect(self, figure: GnoviFigure) -> tuple[float, float, float, float]:
        """The (left, bottom, right, top) figure-fraction box the subplot
        grid's margins (see `apply_figure_layout`) should be expressed
        within. Full-bleed (0, 0, 1, 1) --
        today's fully-responsive stretch-to-fill behavior -- unless the
        figure's aspect ratio is locked, in which case it shrinks to the
        centered sub-rectangle matching `figure_width_in`/`figure_height_in`
        for the canvas's current on-screen pixel size."""
        if not figure.lock_aspect_ratio or figure.figure_width_in <= 0 or figure.figure_height_in <= 0:
            return (0.0, 0.0, 1.0, 1.0)

        canvas_w = max(self.width(), 1)
        canvas_h = max(self.height(), 1)
        target_ratio = figure.figure_width_in / figure.figure_height_in
        canvas_ratio = canvas_w / canvas_h

        if canvas_ratio > target_ratio:
            # Canvas wider than the target -- pillarbox (margins on the sides).
            content_w_frac = target_ratio / canvas_ratio
            content_h_frac = 1.0
        else:
            # Canvas taller than the target -- letterbox (margins top/bottom).
            content_w_frac = 1.0
            content_h_frac = canvas_ratio / target_ratio

        left = (1.0 - content_w_frac) / 2
        bottom = (1.0 - content_h_frac) / 2
        return (left, bottom, left + content_w_frac, bottom + content_h_frac)

    def _update_active_panel_badge(self, figure: GnoviFigure) -> None:
        """Move/relabel the GUI-only active-panel badge (see
        `_ActivePanelBadge`) to sit just OUTSIDE the active panel's Axes,
        above its top-right corner -- so "click a panel to make it active"
        (see `MainWindow._on_canvas_click`) has visible feedback without
        ever occupying scientific plotting space or touching the Axes/
        spines themselves. Shown for every layout, including a single panel
        (1x1), per the badge's own purpose: "which panel is active" stays
        meaningful even with just one. Recomputed from the active Axes'
        actual current on-screen position on every call, so it tracks any
        cause of that position changing (resize, drawer/bottom-panel
        resize, layout change, Figure/Panel Aspect Ratio change, margin/
        spacing change) automatically -- see `render()`/`resizeEvent()`,
        the only two callers. Hidden outright in Focus mode: with only one
        Panel ever visible, "which one is active" is never in question.
        """
        if self.is_focused:
            self._active_panel_badge.hide()
            return
        index = figure.active_panel_index
        if not 0 <= index < len(self.axes_list):
            self._active_panel_badge.hide()
            return
        ax = self.axes_list[index]
        renderer = self.get_renderer()
        if renderer is None:
            self._active_panel_badge.hide()
            return
        ax_bbox = ax.get_window_extent(renderer=renderer)

        self._active_panel_badge.setText(f"P{index + 1} · ACTIVE")
        self._active_panel_badge.adjustSize()
        badge_w = self._active_panel_badge.width()
        badge_h = self._active_panel_badge.height()

        # Matplotlib's window extent is bottom-left-origin (y grows
        # upward); Qt widget coordinates are top-left-origin (y grows
        # downward). Right-aligned with the panel's own right edge, resting
        # just above its top edge.
        x = int(ax_bbox.x1) - badge_w
        y = int(self.height() - ax_bbox.y1) - badge_h - _ACTIVE_PANEL_BADGE_MARGIN_PX
        # Clamped to stay fully within the canvas widget -- this is a
        # GUI-only overlay, so it must never be allowed to reshuffle panel
        # geometry (margins/spacing) just to make room for itself; if a
        # panel sits flush against the figure's own edge, the badge simply
        # sits as close as it can rather than pushing anything.
        x = max(0, min(x, self.width() - badge_w))
        y = max(0, y)
        self._active_panel_badge.move(x, y)
        self._active_panel_badge.raise_()
        self._active_panel_badge.show()

    # --- Reference cursor (Off / X line / Y line / Crosshair) --------------

    def set_cursor_mode(self, mode: ReferenceCursorMode) -> None:
        self._cursor_mode = mode
        self._clear_cursor_artists()
        self.draw_idle()

    def update_reference_cursor(self, ax, xdata: float | None, ydata: float | None) -> None:
        """Redraw the reference-cursor overlay at `(xdata, ydata)` in `ax`."""
        self._clear_cursor_artists()
        if self._cursor_mode == ReferenceCursorMode.OFF:
            return
        if self._cursor_mode in (ReferenceCursorMode.X_LINE, ReferenceCursorMode.CROSSHAIR) and xdata is not None:
            self._cursor_artists.append(
                ax.axvline(xdata, color=_CURSOR_COLOR, linewidth=0.8, linestyle="--", zorder=1000)
            )
        if self._cursor_mode in (ReferenceCursorMode.Y_LINE, ReferenceCursorMode.CROSSHAIR) and ydata is not None:
            self._cursor_artists.append(
                ax.axhline(ydata, color=_CURSOR_COLOR, linewidth=0.8, linestyle="--", zorder=1000)
            )
        self.draw_idle()

    def clear_reference_cursor(self) -> None:
        if self._cursor_artists:
            self._clear_cursor_artists()
            self.draw_idle()

    def _clear_cursor_artists(self) -> None:
        for artist in self._cursor_artists:
            artist.remove()
        self._cursor_artists = []

    # --- XRD analysis overlay (peak markers/labels + background/smoothing
    # preview) -- see gui.widgets.xrd_analysis_section.XRDAnalysisSection's
    # own docstring for why this is deliberately transient/live-only,
    # never a persisted Panel/figure annotation. Always drawn on the
    # ACTIVE panel's Axes only -- XRDAnalysisSection.overlay_points()
    # already returns None whenever the current XRD result's own
    # source_panel_id doesn't match the active panel, so this never needs
    # its own separate panel targeting. --------------------------------

    def clear_analysis_overlay(self) -> None:
        """Drop the overlay -- called whenever there's nothing to show
        (no current XRD result, no preview). Never calls `.remove()` on
        stale artist refs after a `render()` (that already `ax.cla()`'d
        them away, same convention as `_clear_cursor_artists` above would
        need if called post-render -- but unlike the cursor, this is
        called independently of render, so removal here IS still valid
        when the Axes haven't been cleared since the artists were added."""
        for artist in self._analysis_overlay_artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass  # already detached (e.g. a render() cla()'d it away)
        self._analysis_overlay_artists = []
        self.draw_idle()

    def set_analysis_overlay(
        self,
        figure: GnoviFigure,
        *,
        peak_points: list[tuple[float, float, str]] | None,
        preview_xy: tuple | None,
        fit_window: tuple[float, float] | None = None,
        fit_curves: dict | None = None,
        window_axis: str = "x",
        window_marker: float | None = None,
    ) -> None:
        """Redraw the XRD peak-marker/label overlay (`peak_points`, each
        `(two_theta, intensity, label)`), the background/smoothing preview
        curve (`preview_xy`, `(x_array, y_array)`), and/or the peak-profile
        fitting aids on the active panel's Axes -- always a full
        clear-and-redraw of whatever this canvas drew before, never an
        incremental diff. A no-op (after clearing) when all inputs are
        `None`/empty, or the active panel is a `Panel3D` (XRD overlays
        never apply to 3D).

        `fit_window` (a `(min, max)` 2theta pair) draws a translucent span
        showing the region that will be / was fitted. `fit_curves` (a dict
        with `"total_xy"` and/or `"baseline_xy"`, each `(x_array,
        y_array)`) draws the fitted total profile and the fitted local
        baseline. Both are transient analysis aids: their artists join
        `_analysis_overlay_artists` (so `clear_gui_only_overlays()` removes
        them before any export/save), they carry no legend label, and they
        never become a `PlotSeries` or persisted figure content -- only an
        explicit "Add Fitted Curve to Plot" does that.

        `window_axis="y"` draws `fit_window` as a horizontal band instead
        (I–V Analysis with the voltage on the Y axis), and `window_marker`
        draws a single line at one coordinate on that same axis (the first
        bound of an in-progress two-click window pick).

        Resolves the target Axes itself rather than calling
        `active_axes()`: that method assumes `figure.active_panel_index`
        is always in bounds for `self.axes_list` (true for every OTHER
        caller, which only ever runs right after a matching `render()`)
        and would raise `IndexError` -- or, for a negative index, silently
        wrap to the wrong Axes -- if it weren't. An XRD overlay refresh
        can be triggered by `AnalysisPanel`/`XRDAnalysisSection` signals
        independently of any render (e.g. a preview recomputed before the
        canvas has redrawn a just-changed figure), so this stays
        deliberately fail-safe: an out-of-range index means no overlay
        drawn, never a crash or a wrong-panel overlay. Focus mode is
        still resolved exactly like `active_axes()` does (the one Axes
        this canvas actually owns while focused).

        Viewport-neutral by construction: every artist below is added via
        `ax.plot()`/`ax.scatter()`/`ax.axvspan()`, which -- on an Axes with
        autoscaling on, the normal state whenever the Panel doesn't pin an
        explicit xlim/ylim (see `plotting.backends.matplotlib_backend.
        render_panel`) -- each independently request an autoscale-view
        update against `ax.dataLim`. `clear_analysis_overlay()`'s
        `artist.remove()` does not retract a removed artist's earlier
        contribution to `dataLim` (ordinary Matplotlib behaviour, not a
        bug in this canvas), so left alone that accumulates across
        repeated preview/overlay refreshes and can visibly nudge the
        viewport even when the same, unchanged overlay is redrawn --
        exactly the drift this canvas must not cause. So the view limits
        are captured before any transient artist is added and restored
        (via the public `auto=None`, "leave autoscaling as it is" -- see
        `Axes.set_xlim`) right after, regardless of how many/which kinds
        of overlay artists were drawn. This only wraps the transient-
        overlay artists added here; it never touches `render_panel`'s own
        legitimate autoscale-on-genuine-data-change behaviour, which runs
        through a full `Axes.cla()` and is unaffected by anything below."""
        self.clear_analysis_overlay()
        if isinstance(figure.active_panel, Panel3D):
            return
        if (
            not peak_points
            and preview_xy is None
            and fit_window is None
            and fit_curves is None
            and window_marker is None
        ):
            return
        if self.is_focused:
            ax = self.axes_list[0]
        elif 0 <= figure.active_panel_index < len(self.axes_list):
            ax = self.axes_list[figure.active_panel_index]
        else:
            ax = None
        if ax is None:
            return

        xlim, ylim = ax.get_xlim(), ax.get_ylim()

        if preview_xy is not None:
            x, y = preview_xy
            (line,) = ax.plot(x, y, linestyle="--", linewidth=1.0, color="#8a8f99", zorder=999)
            self._analysis_overlay_artists.append(line)

        if peak_points:
            xs = [p[0] for p in peak_points]
            ys = [p[1] for p in peak_points]
            scatter = ax.scatter(xs, ys, marker="v", s=40, color="#d64545", zorder=1000)
            self._analysis_overlay_artists.append(scatter)
            for x, y, label in peak_points:
                if not label:
                    continue
                annotation = ax.annotate(
                    label,
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8,
                    color="#d64545",
                    zorder=1000,
                )
                self._analysis_overlay_artists.append(annotation)

        if fit_window is not None:
            lo, hi = fit_window
            draw_span = ax.axhspan if window_axis == "y" else ax.axvspan
            span = draw_span(lo, hi, color=_FIT_SPAN_COLOR, alpha=_FIT_SPAN_ALPHA, zorder=0)
            self._analysis_overlay_artists.append(span)

        if window_marker is not None:
            draw_line = ax.axhline if window_axis == "y" else ax.axvline
            marker = draw_line(window_marker, color=_FIT_TOTAL_COLOR, linestyle="--", linewidth=1.0, zorder=1003)
            self._analysis_overlay_artists.append(marker)

        if fit_curves is not None:
            baseline_xy = fit_curves.get("baseline_xy")
            if baseline_xy is not None:
                (line,) = ax.plot(
                    baseline_xy[0], baseline_xy[1],
                    linestyle=":", linewidth=1.1, color=_FIT_BASELINE_COLOR, zorder=1001,
                )
                self._analysis_overlay_artists.append(line)
            total_xy = fit_curves.get("total_xy")
            if total_xy is not None:
                (line,) = ax.plot(
                    total_xy[0], total_xy[1],
                    linewidth=1.4, color=_FIT_TOTAL_COLOR, zorder=1002,
                )
                self._analysis_overlay_artists.append(line)

        # Restore the pre-overlay view: `auto=None` leaves the Axes'
        # autoscale-enabled state exactly as it was (see this method's own
        # docstring) -- only the numeric limits are pinned back, so a
        # later genuine `render_panel()` autoscale is unaffected.
        ax.set_xlim(*xlim, auto=None)
        ax.set_ylim(*ylim, auto=None)
        self.draw_idle()

    # --- CV analysis overlay (selected-cycle / sweep tint, switching-
    # potential line, candidate / enabled peak markers) -- see
    # gui.widgets.cv_analysis_section.CVAnalysisSection. Same live-only,
    # reconstruct-each-render, never-in-export contract as the XRD overlay
    # above; drawn on the ACTIVE panel's Axes only, resolved fail-safe. ---

    def clear_cv_overlay(self) -> None:
        for artist in self._cv_overlay_artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        self._cv_overlay_artists = []
        self.draw_idle()

    # --- common export/save boundary --------------------------------------

    def clear_gui_only_overlays(self) -> None:
        """Detach EVERY live-only interaction aid that is a real Matplotlib
        artist on the figure -- the reference cursor, the XRD peak/preview
        overlay, and the CV cycle/sweep/candidate overlay. The single point
        every path that writes the *live* figure to disk must call first
        (GNOVI's Export dialog -- see `gui.dialogs.export_figure_dialog.
        ExportFigureDialog._hide_gui_only_overlays` -- and Matplotlib's own
        navigation-toolbar Save -- see `gui.main_window.
        _CursorSafeNavigationToolbar.save_figure`), so no analysis aid can
        end up in a publication file. Each redraws on the next mouse
        move / render. Headless export paths (`export.figure_export.
        export_figure`) build a fresh figure and never see these artists,
        so they do not need this."""
        self.clear_reference_cursor()
        self.clear_analysis_overlay()
        self.clear_cv_overlay()

    def set_cv_overlay(self, figure: GnoviFigure, payload: dict | None) -> None:
        """Redraw the CV overlay from ``payload`` (see ``CVAnalysisSection.
        overlay_payload``) -- a full clear-and-redraw. A no-op (after
        clearing) when ``payload`` is falsy or the active panel is a
        ``Panel3D``. Axes resolution mirrors ``set_analysis_overlay``: an
        out-of-range ``active_panel_index`` means no overlay, never a crash
        or a wrong-panel draw."""
        self.clear_cv_overlay()
        if not payload or isinstance(figure.active_panel, Panel3D):
            return
        if self.is_focused:
            ax = self.axes_list[0]
        elif 0 <= figure.active_panel_index < len(self.axes_list):
            ax = self.axes_list[figure.active_panel_index]
        else:
            return

        rising = payload.get("cycle_rising_xy")
        falling = payload.get("cycle_falling_xy")
        if rising is not None:
            (line,) = ax.plot(rising[0], rising[1], color="#b45309", linewidth=2.0, alpha=0.9, zorder=998)
            self._cv_overlay_artists.append(line)
        if falling is not None:
            (line,) = ax.plot(falling[0], falling[1], color="#1d569f", linewidth=2.0, alpha=0.9, zorder=998)
            self._cv_overlay_artists.append(line)

        e_switch = payload.get("switching_potential_v")
        if e_switch is not None:
            vline = ax.axvline(e_switch, color="#8a8f99", linestyle="--", linewidth=1.0, zorder=997)
            self._cv_overlay_artists.append(vline)

        candidate = payload.get("candidate_xy")
        if candidate and candidate[0]:
            scatter = ax.scatter(
                candidate[0], candidate[1], marker="o", s=48, facecolors="none",
                edgecolors="#556360", linewidths=1.2, zorder=1001,
            )
            self._cv_overlay_artists.append(scatter)
        for key, marker, color in (
            ("anodic_xy", "^", "#b45309"),
            ("cathodic_xy", "v", "#1d569f"),
        ):
            pts = payload.get(key)
            if pts and pts[0]:
                scatter = ax.scatter(pts[0], pts[1], marker=marker, s=60, color=color, zorder=1002)
                self._cv_overlay_artists.append(scatter)

        self.draw_idle()
