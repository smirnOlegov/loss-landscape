import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import evaluation
from loss_landscape.core.evaluator import LossEvaluator


def test_loss_evaluator_matches_eval_loss_for_cross_entropy():
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    criterion = nn.CrossEntropyLoss()
    inputs = torch.tensor(
        [[1.0, 0.0, -1.0], [0.5, 0.25, 0.0], [-1.0, 1.0, 0.5], [0.0, 0.0, 1.0]]
    )
    targets = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)

    expected_loss, expected_acc = evaluation.eval_loss(model, criterion, loader, use_cuda=False)
    evaluator = LossEvaluator(model, loader, criterion, device="cpu")
    actual_loss, actual_acc = evaluator()

    assert math.isclose(actual_loss, expected_loss, rel_tol=0.0, abs_tol=1e-7)
    assert math.isclose(actual_acc, expected_acc, rel_tol=0.0, abs_tol=1e-7)

