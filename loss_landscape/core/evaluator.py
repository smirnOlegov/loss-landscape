import numpy as np
import torch

import evaluation


class LossEvaluator:
    """Central entry point for evaluating loss, gradients, and HVPs."""

    def __init__(self, model, loader, criterion, device="cpu", include_bn=False):
        self.model = model
        self.loader = loader
        self.criterion = criterion
        self.device = torch.device(device)
        self.include_bn = include_bn
        self.model.to(self.device)

    @property
    def use_cuda(self):
        return self.device.type == "cuda"

    def __call__(self, theta_or_step=None, weights=None, directions=None, states=None):
        if theta_or_step is not None:
            import net_plotter

            target = self.model.module if hasattr(self.model, "module") else self.model
            if states is not None:
                net_plotter.set_states(target, states, directions, theta_or_step)
            elif weights is not None:
                net_plotter.set_weights(target, weights, directions, theta_or_step)
            else:
                raise ValueError("weights or states must be provided when evaluating a step")

        return evaluation.eval_loss(self.model, self.criterion, self.loader, self.use_cuda)

    def parameters(self):
        return [
            p
            for p in self.model.parameters()
            if p.requires_grad and (self.include_bn or len(p.size()) > 1)
        ]

    def grad(self):
        import hess_vec_prod

        self.model.zero_grad()
        self.model.eval()
        total_samples = 0
        total_loss = None

        for inputs, targets in self.loader:
            batch_size = inputs.size(0)
            total_samples += batch_size
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            loss, _ = evaluation.loss_outputs(self.model, self.criterion, inputs, targets)
            loss = loss * batch_size
            total_loss = loss if total_loss is None else total_loss + loss

        if total_loss is None or total_samples == 0:
            raise ValueError("loader produced no batches")

        (total_loss / total_samples).backward()
        return hess_vec_prod.gradtensor_to_npvec(self.model, self.include_bn)

    def hvp(self, vec):
        import hess_vec_prod

        params = self.parameters()
        if isinstance(vec, np.ndarray):
            vec = hess_vec_prod.npvec_to_tensorlist(vec, params)
        hess_vec_prod.eval_hess_vec_prod(
            vec, params, self.model, self.criterion, self.loader, self.use_cuda
        )
        return hess_vec_prod.gradtensor_to_npvec(self.model, self.include_bn)
