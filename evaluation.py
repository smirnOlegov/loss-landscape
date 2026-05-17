"""
    The calculation to be performed at each point (modified model), evaluating
    the loss value, accuracy and eigen values of the hessian matrix
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def loss_outputs(net, criterion, inputs, targets):
    outputs = net(inputs)
    if isinstance(criterion, nn.MSELoss) and targets.dim() == 1 and outputs.dim() == 2:
        targets = targets.to(outputs.device)
        one_hot_targets = torch.zeros(
            targets.size(0), outputs.size(1), device=outputs.device, dtype=outputs.dtype
        )
        one_hot_targets.scatter_(1, targets.view(-1, 1), 1.0)
        outputs = F.softmax(outputs, dim=1)
        return criterion(outputs, one_hot_targets), outputs

    return criterion(outputs, targets), outputs


def eval_loss(net, criterion, loader, use_cuda=False):
    """
    Evaluate the loss value for a given 'net' on the dataset provided by the loader.

    Args:
        net: the neural net model
        criterion: loss function
        loader: dataloader
        use_cuda: use cuda or not
    Returns:
        loss value and accuracy
    """
    correct = 0
    total_loss = 0
    total = 0 # number of samples
    num_batch = len(loader)

    if use_cuda:
        net.cuda()
    net.eval()

    with torch.no_grad():
        if isinstance(criterion, nn.CrossEntropyLoss):
            for batch_idx, (inputs, targets) in enumerate(loader):
                batch_size = inputs.size(0)
                total += batch_size
                if use_cuda:
                    inputs, targets = inputs.cuda(), targets.cuda()
                loss, outputs = loss_outputs(net, criterion, inputs, targets)
                total_loss += loss.item()*batch_size
                _, predicted = torch.max(outputs.detach(), 1)
                correct += predicted.eq(targets).sum().item()

        elif isinstance(criterion, nn.MSELoss):
            for batch_idx, (inputs, targets) in enumerate(loader):
                batch_size = inputs.size(0)
                total += batch_size

                if use_cuda:
                    inputs = inputs.cuda()
                    targets = targets.cuda()
                loss, outputs = loss_outputs(net, criterion, inputs, targets)
                total_loss += loss.item()*batch_size
                _, predicted = torch.max(outputs.detach(), 1)
                correct += predicted.eq(targets).sum().item()

    return total_loss/total, 100.*correct/total
