"""IVAnalysisResult project persistence (Issue #91): save/reopen through
the real `.gnovi` container, including a fresh Python process that never
imports the GUI layer, so `core.project_io` itself must register the
"iv_linear" result kind. Mirrors test_project_io_raman.py."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

from gnovi_plot.core.project import Project
from gnovi_plot.core.project_io import PROJECT_FORMAT_VERSION, load_project, save_project
from gnovi_plot.data.dataset import Dataset
from gnovi_plot.modules.electrical.iv import fit_iv_linear
from gnovi_plot.modules.electrical.results import IVAnalysisResult, build_iv_analysis_result


def _project_with_iv_result():
    v = np.linspace(-200.0, 200.0, 41)
    i = v / 1.5 + np.tile([0.03, -0.02], 21)[:41]  # ~1.5 kΩ in mV / µA
    df = pd.DataFrame({"V": v, "I": i})
    dataset = Dataset(name="IV sweep", dataframe=df)
    project = Project.new()
    project.dataset_manager.add(dataset)
    workbench = project.workbenches[0]
    panel_id = workbench.figure.active_panel.id
    fit = fit_iv_linear(v, i, voltage_unit="mV", current_unit="µA", window=(-100.0, 100.0))
    result = build_iv_analysis_result(
        source_dataset_id=dataset.id,
        source_dataset_name=dataset.name,
        x_column="V",
        y_column="I",
        fit=fit,
        voltage_unit="mV",
        current_unit="µA",
        window=(-100.0, 100.0),
        source_panel_id=panel_id,
    )
    workbench.analysis_results.add(panel_id, result)
    return project, panel_id, result


def test_save_reopen_preserves_an_iv_result_exactly(tmp_path):
    project, panel_id, result = _project_with_iv_result()
    reloaded = load_project(save_project(project, tmp_path / "iv.gnovi"))
    restored = reloaded.workbenches[0].analysis_results.current(panel_id)
    assert isinstance(restored, IVAnalysisResult)
    assert restored == result
    assert restored.fit.resistance_ohm == result.fit.resistance_ohm  # bit-for-bit


def test_iv_result_persistence_needed_no_project_format_bump():
    assert PROJECT_FORMAT_VERSION == 3


def test_an_iv_result_is_restored_in_a_fresh_process_without_the_gui(tmp_path):
    project, panel_id, result = _project_with_iv_result()
    out_path = save_project(project, tmp_path / "iv.gnovi")
    script = f"""
import sys
from gnovi_plot.core.project_io import load_project
assert "gnovi_plot.gui" not in sys.modules
loaded = load_project(r{out_path.as_posix()!r})
restored = loaded.workbenches[0].analysis_results.current({panel_id!r})
assert restored is not None, "I-V result was not restored"
assert type(restored).__name__ == "IVAnalysisResult", type(restored).__name__
assert restored.result_id == {result.result_id!r}
assert restored.fit.resistance_ohm == {result.fit.resistance_ohm!r}
assert restored.parameters["window"] == [-100.0, 100.0]
print("OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
