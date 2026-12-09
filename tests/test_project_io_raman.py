"""RamanAnalysisResult project persistence: save/reopen through the real
`.gnovi` container, including a fresh Python process that never imports
the GUI layer -- `core.project_io` itself must register the "raman_peaks"
result kind, not rely on `gui.widgets.raman_analysis_section` having
imported `modules.raman.results` first. Mirrors test_project_io_xrd.py.
"""

from __future__ import annotations

import subprocess
import sys

import pandas as pd

from gnovi_plot.core.project import Project
from gnovi_plot.core.project_io import PROJECT_FORMAT_VERSION, load_project, save_project
from gnovi_plot.data.dataset import Dataset
from gnovi_plot.modules.raman.peaks import RamanPeakSeed
from gnovi_plot.modules.raman.results import RamanAnalysisResult, build_raman_analysis_result

_PARAMETERS = {
    "detection": {"prominence": 120.0, "distance": 3, "height": None, "width": None},
    "detection_input": "background_corrected",
    "preprocessing": {
        "background": {"method": "polynomial", "degree": 2},
        "smoothing": None,
    },
}


def _project_with_raman_result():
    df = pd.DataFrame(
        {"shift": [100.0, 200.0, 300.0, 400.0, 500.0], "intensity": [10.0, 900.0, 15.0, 400.0, 12.0]}
    )
    dataset = Dataset(name="raman spectrum", dataframe=df)
    project = Project.new()
    project.dataset_manager.add(dataset)
    workbench = project.workbenches[0]
    panel_id = workbench.figure.active_panel.id

    disabled = RamanPeakSeed(raman_shift=400.0, intensity=400.0, origin="automatic", index=3, prominence=388.0)
    disabled.enabled = False
    result = build_raman_analysis_result(
        source_dataset_id=dataset.id,
        source_dataset_name=dataset.name,
        x_column="shift",
        y_column="intensity",
        peaks=[
            RamanPeakSeed(raman_shift=200.0, intensity=900.0, origin="automatic", index=1, prominence=885.0),
            disabled,
            RamanPeakSeed.manual(450.0, 50.0),
        ],
        source_panel_id=panel_id,
        parameters=_PARAMETERS,
    )
    workbench.analysis_results.add(panel_id, result)
    return project, panel_id, result


def test_save_reopen_preserves_a_raman_analysis_result(tmp_path):
    project, panel_id, result = _project_with_raman_result()

    reloaded = load_project(save_project(project, tmp_path / "raman.gnovi"))
    restored = reloaded.workbenches[0].analysis_results.current(panel_id)

    assert isinstance(restored, RamanAnalysisResult)
    assert restored.result_id == result.result_id
    assert [p.raman_shift for p in restored.peaks] == [200.0, 400.0, 450.0]
    assert [p.enabled for p in restored.peaks] == [True, False, True]
    assert [p.origin for p in restored.peaks] == [p.origin for p in result.peaks]
    assert restored.parameters == _PARAMETERS


def test_raman_result_persistence_needed_no_project_format_bump():
    assert PROJECT_FORMAT_VERSION == 3


def test_a_raman_result_is_restored_in_a_fresh_process_without_the_gui(tmp_path):
    """A same-process check would be meaningless: pytest has almost
    certainly imported the GUI layer (which imports `modules.raman.
    results` itself) via other test files by the time this runs."""
    project, panel_id, result = _project_with_raman_result()
    out_path = save_project(project, tmp_path / "raman.gnovi")

    script = f"""
import sys
from gnovi_plot.core.project_io import load_project
assert "gnovi_plot.gui" not in sys.modules
loaded = load_project(r{out_path.as_posix()!r})
restored = loaded.workbenches[0].analysis_results.current({panel_id!r})
assert restored is not None, "Raman analysis result was not restored"
assert type(restored).__name__ == "RamanAnalysisResult", type(restored).__name__
assert restored.result_id == {result.result_id!r}
assert [p.enabled for p in restored.peaks] == [True, False, True]
assert restored.parameters["detection_input"] == "background_corrected"
print("OK")
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout
