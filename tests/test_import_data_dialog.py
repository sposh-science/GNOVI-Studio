"""Import Data dialog: header-row handling, including headerless files (#98)."""

from __future__ import annotations

from gnovi_plot.data.importers.text_importer import NO_HEADER
from gnovi_plot.gui.dialogs.import_data_dialog import ImportDataDialog


def test_headerless_file_is_detected_and_previews_every_row(gui_widget, tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("10.0 12.5\n10.1 13.0\n10.2 11.8\n")

    dialog = gui_widget(ImportDataDialog(path))

    assert dialog.no_header_check.isChecked()
    assert not dialog.header_row_spin.isEnabled()
    assert dialog.result.header_row == NO_HEADER
    assert list(dialog.result.dataframe.columns) == ["Column 1", "Column 2"]
    assert len(dialog.result.dataframe) == 3


def test_file_with_a_header_is_not_marked_headerless(gui_widget, tmp_path):
    path = tmp_path / "pattern.csv"
    path.write_text("# Instrument: X\nPotential/V,Current/A\n0.1,1e-6\n0.2,2e-6\n0.3,3e-6\n")

    dialog = gui_widget(ImportDataDialog(path))

    assert not dialog.no_header_check.isChecked()
    assert dialog.result.header_row == 1
    assert list(dialog.result.dataframe.columns) == ["Potential/V", "Current/A"]


def test_user_can_still_choose_a_header_row_for_a_headerless_file(gui_widget, tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("10.0 12.5\n10.1 13.0\n10.2 11.8\n")
    dialog = gui_widget(ImportDataDialog(path))

    dialog.no_header_check.setChecked(False)

    assert dialog.header_row_spin.isEnabled()
    assert dialog.result.header_row == 0
    assert len(dialog.result.dataframe) == 2

    dialog.no_header_check.setChecked(True)

    assert dialog.result.header_row == NO_HEADER
    assert len(dialog.result.dataframe) == 3


def test_clicking_a_raw_row_makes_it_the_header(gui_widget, tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("10.0 12.5\n10.1 13.0\n10.2 11.8\n")
    dialog = gui_widget(ImportDataDialog(path))

    dialog.raw_table.setCurrentCell(1, 0)

    assert not dialog.no_header_check.isChecked()
    assert dialog.result.header_row == 1
    assert list(dialog.result.dataframe.columns) == ["10.1", "13.0"]
