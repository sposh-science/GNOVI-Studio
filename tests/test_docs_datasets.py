"""Validation of the User Manual's example datasets (``docs/datasets/``).

Each domain directory holds a ``manifest.json`` (true parameters, files,
reference results), a fixed-seed ``generate.py`` and the committed data
files. These tests check that:

1. every manifest is complete and consistent with the files on disk;
2. each generator reproduces its committed files exactly;
3. GNOVI Studio's importer reads every file with the documented columns;
4. GNOVI Studio's analyses reproduce every reference result the manual
   quotes, within the quoted precision (``tolerance``);
5. every quoted reference result agrees with the known true parameter
   (``truth``) within a scientific tolerance (``true_tolerance``).

(4) guards the manual's numbers against regressions in GNOVI; (5) guards
the numbers against being merely self-consistent.
"""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from gnovi_plot.analysis.fitting import fit_curve
from gnovi_plot.data.importers.text_importer import load_text_file
from gnovi_plot.modules.electrical.iv import fit_iv_linear
from gnovi_plot.modules.electrochemistry.common import segment_sweeps
from gnovi_plot.modules.electrochemistry.cv import (
    default_prominence,
    detect_cv_peaks,
    mv_to_sample_distance,
    pair_cycles,
)
from gnovi_plot.modules.electrochemistry.results import couple_from_peak_results, peak_result_from_seed
from gnovi_plot.modules.raman.peaks import detect_raman_peaks
from gnovi_plot.modules.xrd.fitting import fit_xrd_peak
from gnovi_plot.modules.xrd.peaks import detect_peaks
from gnovi_plot.modules.xrd.preprocessing import arpls_baseline, savgol_smooth
from gnovi_plot.modules.xrd.radiation import radiation_from_preset
from tests.docs_datasets import DATASETS_DIR, DOMAINS, load_generator

_DATA_SUFFIXES = {".csv", ".xy", ".xye", ".txt", ".tsv", ".dat"}


def _manifest(domain: str) -> dict:
    return json.loads((DATASETS_DIR / domain / "manifest.json").read_text(encoding="utf-8"))


def _references():
    for domain in DOMAINS:
        for ref in _manifest(domain)["reference_results"]:
            marks = []
            if ref.get("known_issue"):
                marks.append(pytest.mark.xfail(reason=ref["known_issue"], strict=True))
            yield pytest.param(domain, ref, id=f"{domain}-{ref['id']}", marks=marks)


def _xy(domain: str, filename: str) -> tuple[np.ndarray, np.ndarray]:
    df = load_text_file(DATASETS_DIR / domain / filename)
    return df.iloc[:, 0].to_numpy(dtype=float), df.iloc[:, 1].to_numpy(dtype=float)


# --- 1. manifests --------------------------------------------------------


@pytest.mark.parametrize("domain", DOMAINS)
def test_manifest_matches_the_files_on_disk(domain):
    manifest = _manifest(domain)
    directory = DATASETS_DIR / domain
    assert manifest["domain"] == domain
    assert isinstance(manifest["seed"], int)
    assert (directory / manifest["generator"]).is_file()
    listed = {f["name"] for f in manifest["files"]}
    on_disk = {p.name for p in directory.iterdir() if p.suffix in _DATA_SUFFIXES}
    assert listed == on_disk, "every data file must be listed in the manifest, and vice versa"
    for ref in manifest["reference_results"]:
        assert ref["file"] in listed
        for name, result in ref["results"].items():
            assert {"value", "tolerance", "unit"} <= result.keys(), name
            if "truth" in result:
                assert "true_tolerance" in result, name


# --- 2. generators -------------------------------------------------------


def _header_and_values(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [line.replace(",", " ").split() for line in lines[1:]]
    return lines[0], np.array(rows, dtype=float)


@pytest.mark.parametrize("domain", DOMAINS)
def test_generator_reproduces_the_committed_files(domain, tmp_path):
    """Same header, same shape, same numbers. Values are compared to a
    relative 1e-12 rather than as text: files written at full float
    precision (the CV fixtures) differ in the last digit between NumPy
    builds, because ``exp`` is not correctly rounded on every platform."""
    written = load_generator(domain).write(tmp_path)
    assert {p.name for p in written} == {f["name"] for f in _manifest(domain)["files"]}
    for path in written:
        header, values = _header_and_values(path)
        committed_header, committed_values = _header_and_values(DATASETS_DIR / domain / path.name)
        assert header == committed_header, path.name
        assert values.shape == committed_values.shape, path.name
        np.testing.assert_allclose(values, committed_values, rtol=1e-12, atol=0, err_msg=path.name)


# --- 3. import -----------------------------------------------------------


@pytest.mark.parametrize("domain", DOMAINS)
def test_files_import_with_the_documented_columns(domain):
    for entry in _manifest(domain)["files"]:
        df = load_text_file(DATASETS_DIR / domain / entry["name"])
        assert list(df.columns) == entry["columns"], entry["name"]
        values = df.to_numpy(dtype=float)
        assert np.all(np.isfinite(values)), entry["name"]


# --- 4. GNOVI reproduces the reference results ---------------------------


def _run_xrd_detect(domain, ref):
    x, y = _xy(domain, ref["file"])
    seeds = detect_peaks(x, y, prominence=ref["settings"]["prominence"])
    positions = [s.two_theta for s in seeds]
    return {"peak_count": len(positions), "peak_positions": positions}


def _run_xrd_peak_fit(domain, ref):
    s = ref["settings"]
    x, y = _xy(domain, ref["file"])
    fit = fit_xrd_peak(
        x, y, s["model"], fit_window=tuple(s["window"]), baseline=s["baseline"],
        radiation=radiation_from_preset(s["radiation"]),
        source_dataset_id="docs", x_column="TwoTheta", y_column="Intensity",
    )
    return {"center": fit.params["center"], "fwhm": fit.fwhm, "eta": fit.eta,
            "area": fit.area, "d_spacing": fit.d_spacing}


def _run_raman_detect(domain, ref):
    s = ref["settings"]
    x, y = _xy(domain, ref["file"])
    background = s["background"]
    if background != "none":
        corrected = arpls_baseline(x, y, lam=background["lam"])
        x, y = corrected.two_theta, corrected.corrected
    smoothed = savgol_smooth(x, y, **s["smoothing"])
    seeds = detect_raman_peaks(smoothed.two_theta, smoothed.smoothed_intensity, prominence=s["prominence"])
    positions = [p.raman_shift for p in seeds]
    return {"peak_count": len(positions), "peak_positions": positions}


def _run_iv_linear(domain, ref):
    s = ref["settings"]
    v, i = _xy(domain, ref["file"])
    window = tuple(s["window"]) if s["window"] else None
    fit = fit_iv_linear(v, i, voltage_unit=s["voltage_unit"], current_unit=s["current_unit"],
                        window=window, fit_mode=s["fit_mode"])
    return {name: getattr(fit, name) for name in ref["results"]}


def _run_curve_fit(domain, ref):
    s = ref["settings"]
    x, y = _xy(domain, ref["file"])
    fit = fit_curve(x, y, s["model"], degree=s.get("degree", 2),
                    source_dataset_id="docs", x_column="x", y_column="y")
    return dict(fit.params)


def _run_cv_couple(domain, ref):
    """The Cyclic Voltammetry tool's Find Peaks with its defaults: last
    complete cycle, both sweeps, data-scaled default prominence, no
    baseline (raw extrema)."""
    e, i = _xy(domain, ref["file"])
    cycle = [c for c in pair_cycles(segment_sweeps(e)) if c.complete][-1]
    prominence = default_prominence(np.concatenate([i[s.start:s.end] for s in cycle.sweeps]))
    distance = mv_to_sample_distance(e, ref["settings"]["min_separation_mv"])
    seeds = []
    for sweep in cycle.sweeps:
        seeds.extend(detect_cv_peaks(e, i, sweep, prominence=prominence or 0.0, distance=distance))
    metrics, _anodic, _cathodic = couple_from_peak_results([peak_result_from_seed(s) for s in seeds])
    return {"epa_v": metrics.epa_v, "epc_v": metrics.epc_v, "delta_ep_v": metrics.delta_ep_v,
            "e_half_v": metrics.e_half_v, "ipa_raw_a": metrics.ipa_raw_a,
            "ratio_ipa_over_ipc": metrics.ratio_ipa_over_ipc}


_RUNNERS = {
    "xrd_detect": _run_xrd_detect,
    "xrd_peak_fit": _run_xrd_peak_fit,
    "raman_detect": _run_raman_detect,
    "iv_linear": _run_iv_linear,
    "curve_fit": _run_curve_fit,
    "cv_couple": _run_cv_couple,
}


def _assert_close(actual, expected, tolerance, label):
    if isinstance(expected, bool):
        assert actual is expected, label
    elif isinstance(expected, list):
        assert len(actual) == len(expected), label
        for a, e in zip(actual, expected):
            assert abs(a - e) <= tolerance, f"{label}: {actual} vs {expected}"
    else:
        assert actual is not None, label
        assert abs(actual - expected) <= tolerance, f"{label}: {actual} vs {expected} (±{tolerance})"


@pytest.mark.parametrize(("domain", "ref"), list(_references()))
def test_gnovi_reproduces_the_reference_results(domain, ref):
    for module in ref.get("requires", []):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"needs the optional '{module}' package")
    actual = _RUNNERS[ref["analysis"]](domain, ref)
    for name, result in ref["results"].items():
        _assert_close(actual[name], result["value"], result["tolerance"], f"{ref['id']}.{name}")


# --- 5. reference results agree with the true parameters -----------------


def _truth(domain: str, name: str):
    parameters = _manifest(domain)["parameters"]
    if name in parameters:
        return parameters[name]["value"]
    value = getattr(load_generator(domain), name)
    return value() if callable(value) else value


@pytest.mark.parametrize(("domain", "ref"), [
    pytest.param(d, r, id=f"{d}-{r['id']}") for d in DOMAINS for r in _manifest(d)["reference_results"]
])
def test_reference_results_recover_the_true_parameters(domain, ref):
    checked = 0
    for name, result in ref["results"].items():
        if "truth" in result:
            truth = _truth(domain, result["truth"])
            _assert_close(result["value"], truth, result["true_tolerance"], f"{ref['id']}.{name} vs truth")
            checked += 1
    if not checked:
        pytest.skip("no result in this reference has a known true value")
