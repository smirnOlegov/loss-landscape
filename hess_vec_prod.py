import torch
import time
import numpy as np
from torch import nn
from scipy.sparse.linalg import LinearOperator, eigsh

import evaluation

################################################################################
#                              Supporting Functions
################################################################################
def npvec_to_tensorlist(vec, params):
    """ Convert a numpy vector to a list of tensor with the same dimensions as params

        Args:
            vec: a 1D numpy vector
            params: a list of parameters from net

        Returns:
            rval: a list of tensors with the same shape as params
    """
    loc = 0
    rval = []
    for p in params:
        numel = p.data.numel()
        rval.append(torch.from_numpy(vec[loc:loc+numel]).view(p.data.shape).float())
        loc += numel
    assert loc == vec.size, 'The vector has more elements than the net has parameters'
    return rval


def gradtensor_to_npvec(net, include_bn=False):
    """ Extract gradients from net, and return a concatenated numpy vector.

        Args:
            net: trained model
            include_bn: If include_bn, then gradients w.r.t. BN parameters and bias
            values are also included. Otherwise only gradients with dim > 1 are considered.

        Returns:
            a concatenated numpy vector containing all gradients
    """
    filter = lambda p: include_bn or len(p.data.size()) > 1
    return np.concatenate([p.grad.data.cpu().numpy().ravel() for p in net.parameters() if filter(p)])


################################################################################
#                  For computing Hessian-vector products
################################################################################
def eval_hess_vec_prod(vec, params, net, criterion, dataloader, use_cuda=False):
    """
    Evaluate product of the Hessian of the loss function with a direction vector "vec".
    The product result is saved in the grad of net.

    Args:
        vec: a list of tensor with the same dimensions as "params".
        params: the parameter list of the net (ignoring biases and BN parameters).
        net: model with trained parameters.
        criterion: loss function.
        dataloader: dataloader for the dataset.
        use_cuda: use GPU.
    """

    if use_cuda:
        net.cuda()
        vec = [v.cuda() for v in vec]

    net.eval()
    net.zero_grad() # clears grad for every parameter in the net
    total_samples = sum(inputs.size(0) for inputs, _ in dataloader)
    if total_samples == 0:
        raise ValueError("dataloader produced no batches")

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        batch_size = inputs.size(0)
        if use_cuda:
            inputs, targets = inputs.cuda(), targets.cuda()

        loss, _ = evaluation.loss_outputs(net, criterion, inputs, targets)
        loss = loss * batch_size / total_samples
        grad_f = torch.autograd.grad(loss, inputs=params, create_graph=True)

        # Compute inner product of gradient with the direction vector
        prod = torch.zeros(1, device=grad_f[0].device, dtype=grad_f[0].dtype)
        for (g, v) in zip(grad_f, vec):
            prod = prod + (g * v.to(g.device)).sum()

        # Compute the Hessian-vector product, H*v
        # prod.backward() computes dprod/dparams for every parameter in params and
        # accumulate the gradients into the params.grad attributes
        prod.backward()


################################################################################
#                  For computing Eigenvalues of Hessian
################################################################################
def hessian_linear_operator(evaluator, verbose=False, rank=0):
    """Build a scipy LinearOperator for evaluator.hvp."""
    params = evaluator.parameters()
    n_params = sum(p.numel() for p in params)

    def matvec(vec):
        matvec.count += 1
        start_time = time.time()
        product = evaluator.hvp(vec)
        prod_time = time.time() - start_time
        if verbose and rank == 0:
            print("   Iter: %d  time: %f" % (matvec.count, prod_time))
        return product

    matvec.count = 0
    return LinearOperator((n_params, n_params), matvec=matvec), matvec


def top_k_hessian_eigs(evaluator, k=1, which="LA", tol=1e-2, verbose=False, rank=0):
    """Compute top-k Hessian eigenpairs through evaluator.hvp."""
    operator, matvec = hessian_linear_operator(evaluator, verbose=verbose, rank=rank)
    eigvals, eigvecs = eigsh(operator, k=k, which=which, tol=tol)
    return eigvals, eigvecs, matvec.count


def min_max_hessian_eigs_from_evaluator(evaluator, rank=0, verbose=False):
    """Compute largest and smallest Hessian eigenvalues from a LossEvaluator."""
    if verbose and rank == 0:
        print("Rank %d: computing max eigenvalue" % rank)

    max_vals, _, max_calls = top_k_hessian_eigs(
        evaluator, k=1, which="LA", tol=1e-2, verbose=verbose, rank=rank
    )
    maxeig = max_vals[0]

    operator, matvec = hessian_linear_operator(evaluator, verbose=verbose, rank=rank)
    shift = maxeig * 0.51

    def shifted_hess_vec_prod(vec):
        return operator.matvec(vec) - shift * vec

    if verbose and rank == 0:
        print("Rank %d: Computing shifted eigenvalue" % rank)

    shifted = LinearOperator(operator.shape, matvec=shifted_hess_vec_prod)
    eigvals, _ = eigsh(shifted, k=1, tol=1e-2)
    mineig = (eigvals + shift)[0]

    if maxeig <= 0 and mineig > 0:
        maxeig, mineig = mineig, maxeig

    return maxeig, mineig, max_calls + matvec.count


def min_max_hessian_eigs(net, dataloader, criterion, rank=0, use_cuda=False, verbose=False):
    """
        Compute the largest and the smallest eigenvalues of the Hessian marix.

        Args:
            net: the trained model.
            dataloader: dataloader for the dataset, may use a subset of it.
            criterion: loss function.
            rank: rank of the working node.
            use_cuda: use GPU
            verbose: print more information

        Returns:
            maxeig: max eigenvalue
            mineig: min eigenvalue
            hess_vec_prod.count: number of iterations for calculating max and min eigenvalues
    """

    from loss_landscape.core import LossEvaluator

    device = "cuda" if use_cuda else "cpu"
    evaluator = LossEvaluator(net, dataloader, criterion, device=device)
    return min_max_hessian_eigs_from_evaluator(evaluator, rank=rank, verbose=verbose)
