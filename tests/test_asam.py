import torch
import h5py
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from loss_landscape.core import LossEvaluator
from loss_landscape.metrics.asam import compute_asam_sharpness, write_asam_sharpness


def test_compute_asam_sharpness_matches_one_step_nonadaptive_perturbation():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")

    sharpness = compute_asam_sharpness(evaluator, rho=0.1, adaptive=False)

    assert abs(sharpness - 0.21) < 1e-6
    assert abs(model.weight.item() - 1.0) < 1e-7


def test_compute_asam_sharpness_uses_parameter_scale_when_adaptive():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2.0)
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")

    sharpness = compute_asam_sharpness(evaluator, rho=0.1, adaptive=True)

    assert abs(sharpness - 0.84) < 1e-6
    assert abs(model.weight.item() - 2.0) < 1e-7


def test_write_asam_sharpness_persists_metric_to_hdf5(tmp_path):
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    loader = DataLoader(
        TensorDataset(torch.tensor([[1.0]]), torch.tensor([[0.0]])),
        batch_size=1,
        shuffle=False,
    )
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")
    path = tmp_path / "surface.h5"
    with h5py.File(path, "w"):
        pass

    sharpness = write_asam_sharpness(str(path), evaluator, rho=0.1, adaptive=False)

    assert abs(sharpness - 0.21) < 1e-6
    with h5py.File(path, "r") as handle:
        assert abs(handle.attrs["asam_sharpness"] - 0.21) < 1e-6
        assert abs(handle.attrs["asam_rho"] - 0.1) < 1e-12
        assert not bool(handle.attrs["asam_adaptive"])
