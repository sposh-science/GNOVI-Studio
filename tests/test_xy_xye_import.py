"""XRD-2: .xy/.xye import support -- reuses the existing text-importer
architecture (see data.importers.text_importer's own module docstring),
no dedicated diffraction parser. Verifies no regression on the existing
supported extensions.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnovi_plot.data.importers.text_importer import (
    NO_HEADER,
    SUPPORTED_EXTENSIONS,
    WHITESPACE,
    DataImportError,
    detect_table_start,
    import_table,
    load_text_file,
    parse_table,
)


def test_xy_and_xye_are_supported_extensions():
    assert ".xy" in SUPPORTED_EXTENSIONS
    assert ".xye" in SUPPORTED_EXTENSIONS


def test_existing_extensions_unchanged():
    assert {".csv", ".txt", ".tsv", ".dat"} <= SUPPORTED_EXTENSIONS


def test_load_xy_with_header_whitespace_delimited(tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("2theta intensity\n10.0 12.5\n10.1 13.0\n10.2 11.8\n")
    df = load_text_file(path)
    assert list(df.columns) == ["2theta", "intensity"]
    assert len(df) == 3
    assert df["intensity"].iloc[0] == pytest.approx(12.5)


def test_load_xye_with_header_preserves_uncertainty_column(tmp_path):
    path = tmp_path / "pattern.xye"
    path.write_text("2theta intensity esd\n10.0 12.5 0.3\n10.1 13.0 0.31\n10.2 11.8 0.29\n")
    df = load_text_file(path)
    assert list(df.columns) == ["2theta", "intensity", "esd"]
    assert df["esd"].iloc[0] == pytest.approx(0.3)


def test_xy_with_leading_comment_metadata_via_import_table(tmp_path):
    """Instrument exports often place free-form metadata above the real
    table (see text_importer's own module docstring) -- detect_table_start
    finds the real header row even for a .xy/.xye file, same as any other
    supported extension."""
    path = tmp_path / "pattern.xy"
    path.write_text(
        "# Instrument: Lab Diffractometer\n# Radiation: Cu Ka1\n2theta intensity\n10.0 12.5\n10.1 13.0\n10.2 11.8\n"
    )
    result = import_table(path)
    assert result.header_row == 2
    assert list(result.dataframe.columns) == ["2theta", "intensity"]
    assert len(result.dataframe) == 3
    assert result.raw_header_lines == ["# Instrument: Lab Diffractometer", "# Radiation: Cu Ka1"]


# --- headerless files (#98) ----------------------------------------------
#
# A typical .xy/.xye export has no header line. Its first row is data and
# must never be consumed as column names.


@pytest.mark.parametrize(
    ("name", "text", "columns"),
    [
        ("pattern.xy", "10.0 12.5\n10.1 13.0\n10.2 11.8\n", ["Column 1", "Column 2"]),
        ("pattern.xye", "10.0 12.5 0.3\n10.1 13.0 0.31\n10.2 11.8 0.29\n", ["Column 1", "Column 2", "Column 3"]),
        ("pattern.csv", "10.0,12.5\n10.1,13.0\n10.2,11.8\n", ["Column 1", "Column 2"]),
        ("pattern.tsv", "10.0\t12.5\n10.1\t13.0\n10.2\t11.8\n", ["Column 1", "Column 2"]),
        ("pattern.dat", "  10.0   12.5\n  10.1   13.0\n  10.2   11.8\n", ["Column 1", "Column 2"]),
    ],
)
def test_headerless_file_keeps_every_row(tmp_path, name, text, columns):
    path = tmp_path / name
    path.write_text(text)

    for df in (load_text_file(path), import_table(path).dataframe):
        assert list(df.columns) == columns
        assert len(df) == 3
        assert df.iloc[0, 0] == pytest.approx(10.0)  # the first data row survives
        assert df.iloc[0, 1] == pytest.approx(12.5)


def test_headerless_detection_reports_no_header_row(tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("\n10.0 12.5\n10.1 13.0\n10.2 11.8\n")

    result = import_table(path)

    assert result.header_row == NO_HEADER
    assert result.data_start_row == 1  # the leading blank line is skipped
    assert result.raw_header_lines == [""]
    assert len(result.dataframe) == 3


def test_negative_and_scientific_values_in_the_first_row_are_data(tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("-1.5e-3 2E+02\n-1.4e-3 2.1E+02\n")

    df = load_text_file(path)

    assert len(df) == 2
    assert df.iloc[0, 0] == pytest.approx(-1.5e-3)


def test_a_text_header_is_still_used_as_column_names(tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("2theta intensity\n10.0 12.5\n10.1 13.0\n")

    result = import_table(path)

    assert result.header_row == 0
    assert list(result.dataframe.columns) == ["2theta", "intensity"]
    assert list(load_text_file(path).columns) == ["2theta", "intensity"]


def test_an_explicit_header_row_overrides_headerless_detection(tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("10.0 12.5\n10.1 13.0\n10.2 11.8\n")

    result = import_table(path, header_row=0, data_start_row=1)

    assert list(result.dataframe.columns) == ["10.0", "12.5"]
    assert len(result.dataframe) == 2


def test_parse_table_headerless_rejects_a_negative_data_start():
    with pytest.raises(DataImportError):
        parse_table(["1 2", "3 4"], WHITESPACE, NO_HEADER, -1)


def test_unsupported_extension_still_rejected(tmp_path):
    path = tmp_path / "pattern.raw"
    path.write_text("10.0 12.5\n")
    with pytest.raises(DataImportError):
        load_text_file(path)
