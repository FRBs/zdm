"""Tests for the tutorial notebook series in zdm/notebooks/ (or zdm/notebooks/tutorials/).

Two kinds of test:

* ``test_notebook_is_valid`` and ``test_links_resolve`` are quick and always run. They check that
  every notebook is valid nbformat and that every link between notebooks points at a file that exists.
* ``test_notebook_executes`` runs every notebook from top to bottom (about 25 minutes in total) and
  fails on any error. It is skipped unless the environment variable ZDM_TEST_NOTEBOOKS is set, e.g.

      ZDM_TEST_NOTEBOOKS=1 pytest zdm/tests/test_tutorial_notebooks.py

Running the notebooks needs ``nbclient`` and ``ipykernel``.
"""
import os
import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

_NB_ROOT = Path(__file__).resolve().parent.parent / "notebooks"
NB_DIR = _NB_ROOT / "tutorials" if (_NB_ROOT / "tutorials").is_dir() else _NB_ROOT      # the tutorials branch keeps them in zdm/notebooks
NOTEBOOKS = sorted(NB_DIR.glob("*.ipynb"))
IDS = [p.stem for p in NOTEBOOKS]


def test_series_exists():
    assert NOTEBOOKS, f"no notebooks found in {NB_DIR}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=IDS)
def test_notebook_is_valid(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=IDS)
def test_links_resolve(path):
    """Every [text](file.ipynb) link in a markdown cell must point at an existing notebook."""
    nb = nbformat.read(path, as_version=4)
    missing = []
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        for target in re.findall(r"\]\(([^)#\s]+\.ipynb)\)", cell.source):
            if not (NB_DIR / target).exists():
                missing.append(target)
    assert not missing, f"{path.name} links to missing notebooks: {sorted(set(missing))}"


@pytest.mark.skipif(not os.environ.get("ZDM_TEST_NOTEBOOKS"),
                    reason="set ZDM_TEST_NOTEBOOKS=1 to execute the tutorial notebooks (slow)")
@pytest.mark.parametrize("path", NOTEBOOKS, ids=IDS)
def test_notebook_executes(path):
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    nb = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                                     resources={"metadata": {"path": str(NB_DIR)}})
    client.execute()    # raises CellExecutionError on the first failing cell
