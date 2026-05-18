import numpy as np
import torch


def compute_asam_sharpness(evaluator, rho=0.5, adaptive=True):
    baseline_loss, _ = evaluator()
    grad = np.asarray(evaluator.grad(), dtype=np.float64)
    params = evaluator.parameters()
    theta = np.concatenate([p.detach().cpu().numpy().ravel() for p in params]).astype(np.float64)

    if adaptive:
        scale = np.abs(theta)
        direction = (scale**2) * grad
        norm = np.linalg.norm(scale * grad)
    else:
        direction = grad
        norm = np.linalg.norm(grad)

    if norm == 0.0:
        return 0.0

    epsilon = rho * direction / norm
    chunks = _vector_to_tensors(epsilon, params)

    with torch.no_grad():
        for param, chunk in zip(params, chunks):
            param.add_(chunk.to(param.device))
    try:
        perturbed_loss, _ = evaluator()
    finally:
        with torch.no_grad():
            for param, chunk in zip(params, chunks):
                param.sub_(chunk.to(param.device))

    return float(perturbed_loss - baseline_loss)


def write_asam_sharpness(path, evaluator, rho=0.5, adaptive=True):
    import h5py

    sharpness = compute_asam_sharpness(evaluator, rho=rho, adaptive=adaptive)
    with h5py.File(path, "a") as handle:
        handle.attrs["asam_sharpness"] = sharpness
        handle.attrs["asam_rho"] = float(rho)
        handle.attrs["asam_adaptive"] = bool(adaptive)
    return sharpness


def _vector_to_tensors(vector, params):
    loc = 0
    chunks = []
    for param in params:
        numel = param.numel()
        chunk = torch.from_numpy(vector[loc : loc + numel]).view(param.shape).type_as(param)
        chunks.append(chunk)
        loc += numel
    if loc != vector.size:
        raise ValueError("perturbation vector size does not match evaluator parameters")
    return chunks
