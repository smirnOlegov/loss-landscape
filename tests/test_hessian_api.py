import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import hess_vec_prod
from loss_landscape.core import LossEvaluator


def _quadratic_evaluator():
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.5, -0.25]]))
    inputs = torch.tensor([[1.0, 2.0]])
    targets = torch.tensor([[0.0]])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=1, shuffle=False)
    return LossEvaluator(model, loader, nn.MSELoss(), device="cpu")


def test_loss_evaluator_grad_matches_quadratic_gradient():
    evaluator = _quadratic_evaluator()

    np.testing.assert_allclose(evaluator.grad(), np.array([0.0, 0.0]), atol=1e-7)


def test_loss_evaluator_hvp_matches_quadratic_hessian_vector_product():
    evaluator = _quadratic_evaluator()
    vector = np.array([3.0, -1.0], dtype=np.float32)

    np.testing.assert_allclose(evaluator.hvp(vector), np.array([2.0, 4.0]), atol=1e-6)


def test_loss_evaluator_hvp_matches_finite_difference_of_grad_across_batches():
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.25, -0.5]]))
    inputs = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    targets = torch.tensor([[0.0], [0.0]])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=1, shuffle=False)
    evaluator = LossEvaluator(model, loader, nn.MSELoss(), device="cpu")
    vector = np.array([1.0, 1.0], dtype=np.float32)

    epsilon = 1e-3
    base_weight = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.copy_(base_weight + torch.tensor(vector.reshape(1, 2)) * epsilon)
    grad_plus = evaluator.grad()
    with torch.no_grad():
        model.weight.copy_(base_weight - torch.tensor(vector.reshape(1, 2)) * epsilon)
    grad_minus = evaluator.grad()
    with torch.no_grad():
        model.weight.copy_(base_weight)

    finite_difference = (grad_plus - grad_minus) / (2 * epsilon)

    np.testing.assert_allclose(evaluator.hvp(vector), finite_difference, atol=1e-4)


def test_top_k_hessian_eigs_matches_quadratic_spectrum():
    evaluator = _quadratic_evaluator()

    eigvals, eigvecs, calls = hess_vec_prod.top_k_hessian_eigs(evaluator, k=1, which="LA")

    assert eigvals.shape == (1,)
    assert eigvecs.shape == (2, 1)
    assert calls > 0
    np.testing.assert_allclose(eigvals, np.array([10.0]), atol=1e-5)


def test_legacy_min_max_hessian_eigs_uses_evaluator_path():
    evaluator = _quadratic_evaluator()

    maxeig, mineig, calls = hess_vec_prod.min_max_hessian_eigs(
        evaluator.model, evaluator.loader, evaluator.criterion
    )

    assert calls > 0
    np.testing.assert_allclose(maxeig, 10.0, atol=1e-5)
    np.testing.assert_allclose(mineig, 0.0, atol=1e-5)
