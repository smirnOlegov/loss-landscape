from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import evaluation
import net_plotter
import plot_surface


def test_parse_coordinate_spec_returns_integer_count():
    xmin, xmax, xnum = plot_surface.parse_coordinate_spec("-1:1:11")

    assert xmin == -1.0
    assert xmax == 1.0
    assert xnum == 11
    assert isinstance(xnum, int)


def test_setup_surface_file_reopens_partial_file(tmp_path):
    surf_file = tmp_path / "partial.h5"
    with h5py.File(surf_file, "w") as handle:
        handle["dir_file"] = "old_direction.h5"
    args = SimpleNamespace(xmin=-1.0, xmax=1.0, xnum=3, y=True, ymin=-2.0, ymax=2.0, ynum=5)

    plot_surface.setup_surface_file(args, str(surf_file), "direction.h5")

    with h5py.File(surf_file, "r") as handle:
        np.testing.assert_allclose(handle["xcoordinates"][:], np.linspace(-1.0, 1.0, 3))
        np.testing.assert_allclose(handle["ycoordinates"][:], np.linspace(-2.0, 2.0, 5))


def test_ensure_dataset_available_uses_datapath(monkeypatch):
    calls = []
    monkeypatch.setattr(plot_surface.dataloader, "get_relative_path", lambda path: "/repo/" + path)

    class FakeCIFAR10:
        def __init__(self, root, train, download):
            calls.append((root, train, download))

    monkeypatch.setattr(plot_surface.torchvision.datasets, "CIFAR10", FakeCIFAR10)

    plot_surface.ensure_dataset_available("cifar10", "data")

    assert calls == [("/repo/data", True, True)]


def test_crunch_evaluates_surface_points_through_loss_evaluator(tmp_path, monkeypatch):
    surf_file = tmp_path / "surface.h5"
    with h5py.File(surf_file, "w") as handle:
        handle["xcoordinates"] = np.array([0.0])

    model = nn.Linear(2, 2)
    weights = net_plotter.get_weights(model)
    directions = [[np.zeros_like(weight.numpy()) for weight in weights]]
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0, 0.0]]), torch.tensor([0])),
        batch_size=1,
        shuffle=False,
    )
    args = SimpleNamespace(loss_name="crossentropy", cuda=False, dir_type="weights", ngpu=1)
    calls = []

    class FakeLossEvaluator:
        def __init__(self, model, loader, criterion, device):
            calls.append((model, loader, criterion, device))

        def __call__(self, *args, **kwargs):
            return 1.25, 100.0

    monkeypatch.setattr(plot_surface, "LossEvaluator", FakeLossEvaluator, raising=False)
    monkeypatch.setattr(
        evaluation,
        "eval_loss",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("bypassed LossEvaluator")),
    )

    plot_surface.crunch(
        str(surf_file), model, weights, None, directions, loader, "train_loss", "train_acc", None, 0, args
    )

    assert len(calls) == 1
    assert isinstance(calls[0][2], nn.CrossEntropyLoss)
    assert calls[0][3] == "cpu"
    with h5py.File(surf_file, "r") as handle:
        np.testing.assert_allclose(handle["train_loss"][:], np.array([1.25]))
        np.testing.assert_allclose(handle["train_acc"][:], np.array([100.0]))


def test_run_post_analysis_writes_requested_metrics(monkeypatch):
    calls = []
    args = SimpleNamespace(
        quadratic=True,
        quadratic_full=True,
        quadratic_k=3,
        mc_radius=0.75,
        mc_samples=5,
        mc_seed=7,
        h1=True,
        asam=True,
        asam_rho=0.25,
        asam_nonadaptive=False,
        loss_name="crossentropy",
        cuda=False,
    )

    monkeypatch.setattr(
        plot_surface,
        "analyze_surface_file",
        lambda path, loss_key: calls.append(("quadratic", path, loss_key)) or {"l2": 0.0},
    )
    monkeypatch.setattr(
        plot_surface,
        "write_asam_sharpness",
        lambda path, evaluator, rho, adaptive: calls.append(("asam", path, rho, adaptive)) or 0.5,
    )
    monkeypatch.setattr(
        plot_surface,
        "analyze_full_quadratic",
        lambda path, evaluator, k, radius, n_samples, seed, h1: calls.append(
            ("full", path, k, radius, n_samples, seed, h1)
        )
        or {"rmse": 0.0},
    )
    monkeypatch.setattr(plot_surface, "LossEvaluator", lambda *args, **kwargs: object())

    plot_surface.run_post_analysis("surface.h5", object(), object(), args, rank=0)

    assert calls == [
        ("quadratic", "surface.h5", "train_loss"),
        ("full", "surface.h5", 3, 0.75, 5, 7, True),
        ("asam", "surface.h5", 0.25, True),
    ]


def test_run_post_analysis_skips_workers(monkeypatch):
    args = SimpleNamespace(
        quadratic=True,
        quadratic_full=True,
        asam=True,
        asam_rho=0.25,
        asam_nonadaptive=False,
    )
    monkeypatch.setattr(
        plot_surface,
        "analyze_surface_file",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("rank worker should skip")),
    )

    plot_surface.run_post_analysis("surface.h5", object(), object(), args, rank=1)
