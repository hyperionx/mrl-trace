from pathlib import Path

import nbformat

from mrl_trace.figures import FIGURES
from mrl_trace.plotting import figures


def test_all_first_party_figure_producers_draw():
    import matplotlib.pyplot as plt

    external = {"window_external", "fig_s1_window_external"}
    for stem, function_name in FIGURES.items():
        if stem in external:
            continue
        figure = getattr(figures, function_name)()
        figure.canvas.draw()
        plt.close(figure)


def test_notebooks_are_executed():
    root = Path(__file__).resolve().parents[1] / "notebooks"
    paths = sorted(root.glob("*.ipynb"))
    assert len(paths) == 3
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        code = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert code
        assert all(cell.execution_count is not None for cell in code)
        assert any(cell.outputs for cell in code)
        figure_cells = [cell for cell in code if "display(fig)" in cell.source]
        assert figure_cells
        for cell in figure_cells:
            assert any("image/png" in output.get("data", {}) for output in cell.outputs)
