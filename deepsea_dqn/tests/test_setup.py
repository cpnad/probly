"""Prüft, dass die Umgebung wie gepinnt funktioniert."""

from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import probly
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("package", "expected"),
    [
        ("numpy", "2.5.5"),
        ("torch", "2.15.0"),
        ("matplotlib", "3.11.2"),
        ("pytest", "9.2.0"),
        ("probly", "0.9.1"),
    ],
)
def test_pinned_version(package, expected):
    assert version(package).split("+")[0] == expected


def test_probly_comes_from_submodule():
    assert Path(probly.__file__).resolve().is_relative_to(ROOT / "external" / "probly")


def test_torch_numpy_interop():
    tensor = torch.from_numpy(np.ones((2, 8), dtype=np.float32))
    assert torch.nn.Linear(8, 4)(tensor).shape == (2, 4)


def test_matplotlib_renders_headless(tmp_path):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    fig.savefig(tmp_path / "plot.png")
    plt.close(fig)
    assert (tmp_path / "plot.png").stat().st_size > 0


def test_probly_dropout_transform():
    from probly.transformation import dropout

    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    result = dropout(model, p=0.2)
    assert any(isinstance(m, torch.nn.Dropout) for m in result.modules())
    assert result(torch.zeros(1, 8)).shape == (1, 4)
