import numpy as np
import torch
import h5py
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import loss_landscape
from loss_landscape.core import LossEvaluator
from loss_landscape.quadratic import (
    Quadratic2D,
    QuadraticFull,
    analyze_full_quadratic,
    analyze_surface_file,
    h1_montecarlo,
    l2_grid,
    l2_montecarlo,
)


def test_quadratic_api_is_exported_from_top_level_package():
    assert loss_landscape.Quadratic2D is Quadratic2D
    assert loss_landscape.QuadraticFull is QuadraticFull


def test_quadratic_2d_fit_from_grid_recovers_known_psd_surface():
    x = np.linspace(-1.0, 1.0, 7)
    y = np.linspace(-0.5, 0.5, 5)
    X, Y = np.meshgrid(x, y, indexing="ij")
    Z = 1.5 + 0.25 * X - 0.5 * Y + X**2 + 0.25 * X * Y + 2.0 * Y**2

    quad = Quadratic2D.fit_from_grid(X, Y, Z)
    Q = quad.eval(X, Y)
    metrics = l2_grid(Z, Q, dx=x[1] - x[0], dy=y[1] - y[0])

    np.testing.assert_allclose(Q, Z, atol=1e-10)
    assert metrics["l2"] < 1e-10
    assert metrics["relative_l2"] < 1e-10
    assert metrics["linf"] < 1e-10


def test_quadratic_2d_fit_from_autodiff_projects_gradient_and_hessian():
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.5, -0.25]]))
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")

    quad = Quadratic2D.fit_from_autodiff(
        evaluator,
        delta=np.array([1.0, 0.0], dtype=np.float32),
        eta=np.array([0.0, 1.0], dtype=np.float32),
    )

    np.testing.assert_allclose(quad.offset, 0.0, atol=1e-7)
    np.testing.assert_allclose(quad.gradient, np.array([0.0, 0.0]), atol=1e-7)
    np.testing.assert_allclose(quad.hessian, np.array([[2.0, 4.0], [4.0, 8.0]]), atol=1e-6)


def test_quadratic_2d_to_psd_clips_negative_curvature():
    quad = Quadratic2D(
        offset=0.0,
        gradient=np.array([0.0, 0.0]),
        hessian=np.array([[2.0, 0.0], [0.0, -3.0]]),
    )

    psd = quad.to_psd()

    eigvals = np.linalg.eigvalsh(psd.hessian)
    np.testing.assert_allclose(eigvals, np.array([0.0, 2.0]), atol=1e-12)


def test_quadratic_full_eval_recovers_known_quadratic_loss():
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")

    quad = QuadraticFull.fit(evaluator, k=1)

    np.testing.assert_allclose(quad.eval(np.array([0.5, -0.25])), 0.0, atol=1e-7)
    np.testing.assert_allclose(quad.eval(np.array([1.0, 0.0])), 1.0, atol=1e-6)


def test_l2_montecarlo_is_zero_for_exact_full_quadratic_samples():
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")
    quad = QuadraticFull.fit(evaluator, k=1)
    samples = np.array([[0.5, -0.25], [1.0, 0.0], [0.0, 0.5]], dtype=float)

    metrics = l2_montecarlo(evaluator, quad, samples)

    assert metrics["rmse"] < 1e-6
    assert metrics["relative_rmse"] < 1e-6


def test_h1_montecarlo_is_zero_for_exact_full_quadratic_samples():
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")
    quad = QuadraticFull.fit(evaluator, k=1)
    samples = np.array([[0.5, -0.25], [1.0, 0.0], [0.0, 0.5]], dtype=float)

    metrics = h1_montecarlo(evaluator, quad, samples)

    assert metrics["h1_rmse"] < 2e-6
    assert metrics["h1_relative_rmse"] < 2e-6


def test_analyze_surface_file_writes_quadratic_outputs(tmp_path):
    path = tmp_path / "surface.h5"
    x = np.linspace(-1.0, 1.0, 5)
    y = np.linspace(-1.0, 1.0, 5)
    X, Y = np.meshgrid(x, y, indexing="ij")
    Z = 1.0 + X**2 + Y**2
    with h5py.File(path, "w") as handle:
        handle["xcoordinates"] = x
        handle["ycoordinates"] = y
        handle["train_loss"] = Z

    metrics = analyze_surface_file(str(path), loss_key="train_loss")

    assert metrics["l2"] < 1e-10
    with h5py.File(path, "r") as handle:
        np.testing.assert_allclose(handle["Q_grid"][:], Z, atol=1e-10)
        np.testing.assert_allclose(handle["L_minus_Q"][:], np.zeros_like(Z), atol=1e-10)
        assert handle.attrs["quadratic_l2"] < 1e-10


def test_analyze_full_quadratic_writes_monte_carlo_metrics(tmp_path):
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")
    path = tmp_path / "surface.h5"
    with h5py.File(path, "w"):
        pass

    metrics = analyze_full_quadratic(
        str(path),
        evaluator,
        k=1,
        radius=0.1,
        n_samples=4,
        seed=0,
        h1=True,
    )

    assert metrics["rmse"] < 1e-6
    assert metrics["h1_rmse"] < 2e-6
    with h5py.File(path, "r") as handle:
        assert handle.attrs["full_quadratic_rmse"] < 1e-6
        assert handle.attrs["full_quadratic_h1_rmse"] < 2e-6
        assert handle.attrs["full_quadratic_samples"] == 4
