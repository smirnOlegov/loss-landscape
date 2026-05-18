from dataclasses import dataclass

import numpy as np


@dataclass
class Quadratic2D:
    offset: float
    gradient: np.ndarray
    hessian: np.ndarray

    @classmethod
    def fit_from_grid(cls, x, y, values):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        values = np.asarray(values, dtype=float)
        design = np.column_stack(
            [
                np.ones(values.size),
                x.ravel(),
                y.ravel(),
                0.5 * x.ravel() ** 2,
                x.ravel() * y.ravel(),
                0.5 * y.ravel() ** 2,
            ]
        )
        offset, gx, gy, hxx, hxy, hyy = np.linalg.lstsq(
            design, values.ravel(), rcond=None
        )[0]
        return cls(
            offset=float(offset),
            gradient=np.array([gx, gy], dtype=float),
            hessian=np.array([[hxx, hxy], [hxy, hyy]], dtype=float),
        )

    @classmethod
    def fit_from_autodiff(cls, evaluator, delta, eta):
        delta = np.asarray(delta, dtype=float).ravel()
        eta = np.asarray(eta, dtype=float).ravel()
        offset, _ = evaluator()
        gradient = np.asarray(evaluator.grad(), dtype=float)
        hvp_delta = np.asarray(evaluator.hvp(delta), dtype=float)
        hvp_eta = np.asarray(evaluator.hvp(eta), dtype=float)
        hessian = np.array(
            [
                [np.dot(delta, hvp_delta), np.dot(delta, hvp_eta)],
                [np.dot(eta, hvp_delta), np.dot(eta, hvp_eta)],
            ],
            dtype=float,
        )
        return cls(
            offset=float(offset),
            gradient=np.array([np.dot(gradient, delta), np.dot(gradient, eta)], dtype=float),
            hessian=0.5 * (hessian + hessian.T),
        )

    def to_psd(self):
        eigvals, eigvecs = np.linalg.eigh(self.hessian)
        clipped = np.clip(eigvals, 0.0, None)
        return Quadratic2D(
            offset=self.offset,
            gradient=self.gradient.copy(),
            hessian=(eigvecs * clipped) @ eigvecs.T,
        )

    def eval(self, alpha, beta):
        alpha = np.asarray(alpha, dtype=float)
        beta = np.asarray(beta, dtype=float)
        return (
            self.offset
            + self.gradient[0] * alpha
            + self.gradient[1] * beta
            + 0.5 * self.hessian[0, 0] * alpha**2
            + self.hessian[0, 1] * alpha * beta
            + 0.5 * self.hessian[1, 1] * beta**2
        )


@dataclass
class QuadraticFull:
    offset: float
    theta_star: np.ndarray
    eigvals: np.ndarray
    eigvecs: np.ndarray

    @classmethod
    def fit(cls, evaluator, k=20, tol=1e-6):
        offset, _ = evaluator()
        params = evaluator.parameters()
        theta_star = np.concatenate(
            [p.detach().cpu().numpy().ravel() for p in params]
        ).astype(float)
        n_params = theta_star.size
        k = min(k, n_params)
        if n_params == 0:
            raise ValueError("evaluator has no parameters")

        if k >= n_params:
            hessian = np.column_stack(
                [
                    np.asarray(evaluator.hvp(np.eye(n_params)[idx]), dtype=float)
                    for idx in range(n_params)
                ]
            )
            eigvals, eigvecs = np.linalg.eigh(0.5 * (hessian + hessian.T))
        else:
            import hess_vec_prod

            eigvals, eigvecs, _ = hess_vec_prod.top_k_hessian_eigs(
                evaluator, k=k, which="LA", tol=tol
            )

        clipped = np.clip(np.asarray(eigvals, dtype=float), 0.0, None)
        keep = clipped > 0.0
        return cls(
            offset=float(offset),
            theta_star=theta_star,
            eigvals=clipped[keep],
            eigvecs=np.asarray(eigvecs, dtype=float)[:, keep],
        )

    def eval(self, theta):
        theta = np.asarray(theta, dtype=float).ravel()
        delta = theta - self.theta_star
        projections = self.eigvecs.T @ delta
        return float(self.offset + 0.5 * np.sum(self.eigvals * projections**2))

    def gradient(self, theta):
        theta = np.asarray(theta, dtype=float).ravel()
        delta = theta - self.theta_star
        projections = self.eigvecs.T @ delta
        return self.eigvecs @ (self.eigvals * projections)


def l2_grid(values, approximation, dx=1.0, dy=1.0, mask=None):
    values = np.asarray(values, dtype=float)
    approximation = np.asarray(approximation, dtype=float)
    diff = values - approximation
    if mask is not None:
        diff = diff[mask]
        values = values[mask]

    cell_area = float(dx) * float(dy)
    l2 = float(np.sqrt(np.sum(diff**2) * cell_area))
    value_l2 = float(np.sqrt(np.sum(values**2) * cell_area))
    return {
        "l2": l2,
        "relative_l2": 0.0 if value_l2 == 0.0 else l2 / value_l2,
        "linf": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
    }


def analyze_surface_file(path, loss_key="train_loss"):
    import h5py

    with h5py.File(path, "r+") as handle:
        x = handle["xcoordinates"][:]
        y = handle["ycoordinates"][:] if "ycoordinates" in handle else np.array([0.0])
        loss_grid = handle[loss_key][:]
        x_grid, y_grid = np.meshgrid(x, y, indexing="ij")
        if loss_grid.ndim == 1:
            loss_grid = loss_grid[:, None]

        quadratic = Quadratic2D.fit_from_grid(x_grid, y_grid, loss_grid).to_psd()
        q_grid = quadratic.eval(x_grid, y_grid)
        residual = loss_grid - q_grid
        metrics = l2_grid(
            loss_grid,
            q_grid,
            dx=_coordinate_spacing(x),
            dy=_coordinate_spacing(y),
        )

        _replace_dataset(handle, "Q_grid", q_grid)
        _replace_dataset(handle, "L_minus_Q", residual)
        for key, value in metrics.items():
            handle.attrs["quadratic_" + key] = value
        return metrics


def l2_montecarlo(evaluator, quadratic, samples):
    samples = np.asarray(samples, dtype=float)
    baseline = _parameter_vector(evaluator)
    losses = []
    approximations = []
    for sample in samples:
        _set_parameter_vector(evaluator, sample)
        loss, _ = evaluator()
        losses.append(loss)
        approximations.append(quadratic.eval(sample))
    _set_parameter_vector(evaluator, baseline)

    losses = np.asarray(losses, dtype=float)
    approximations = np.asarray(approximations, dtype=float)
    diff = losses - approximations
    rmse = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0
    denom = float(np.sqrt(np.mean(losses**2))) if losses.size else 0.0
    return {
        "rmse": rmse,
        "relative_rmse": 0.0 if denom == 0.0 else rmse / denom,
        "linf": float(np.max(np.abs(diff))) if diff.size else 0.0,
    }


def h1_montecarlo(evaluator, quadratic, samples):
    samples = np.asarray(samples, dtype=float)
    baseline = _parameter_vector(evaluator)
    grad_diffs = []
    grad_norms = []
    for sample in samples:
        _set_parameter_vector(evaluator, sample)
        grad = np.asarray(evaluator.grad(), dtype=float)
        q_grad = quadratic.gradient(sample)
        grad_diffs.append(grad - q_grad)
        grad_norms.append(grad)
    _set_parameter_vector(evaluator, baseline)

    grad_diffs = np.asarray(grad_diffs, dtype=float)
    grad_norms = np.asarray(grad_norms, dtype=float)
    squared = np.sum(grad_diffs**2, axis=1) if grad_diffs.size else np.array([])
    grad_squared = np.sum(grad_norms**2, axis=1) if grad_norms.size else np.array([])
    rmse = float(np.sqrt(np.mean(squared))) if squared.size else 0.0
    denom = float(np.sqrt(np.mean(grad_squared))) if grad_squared.size else 0.0
    return {
        "h1_rmse": rmse,
        "h1_relative_rmse": 0.0 if denom == 0.0 else rmse / denom,
    }


def analyze_full_quadratic(
    path,
    evaluator,
    k=20,
    radius=1.0,
    n_samples=32,
    seed=0,
    h1=False,
):
    import h5py

    quadratic = QuadraticFull.fit(evaluator, k=k)
    samples = sample_parameter_ball(
        quadratic.theta_star,
        radius=radius,
        n_samples=n_samples,
        seed=seed,
    )
    metrics = l2_montecarlo(evaluator, quadratic, samples)
    if h1:
        metrics.update(h1_montecarlo(evaluator, quadratic, samples))

    with h5py.File(path, "a") as handle:
        for key, value in metrics.items():
            handle.attrs["full_quadratic_" + key] = value
        handle.attrs["full_quadratic_k"] = int(k)
        handle.attrs["full_quadratic_radius"] = float(radius)
        handle.attrs["full_quadratic_samples"] = int(n_samples)
        handle.attrs["full_quadratic_seed"] = int(seed)
    return metrics


def sample_parameter_ball(theta_star, radius=1.0, n_samples=32, seed=0):
    theta_star = np.asarray(theta_star, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_samples, theta_star.size))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    directions = directions / norms
    radii = rng.random((n_samples, 1)) ** (1.0 / max(theta_star.size, 1))
    return theta_star + float(radius) * directions * radii


def _coordinate_spacing(values):
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return 1.0
    return float(np.mean(np.diff(values)))


def _replace_dataset(handle, name, values):
    if name in handle:
        del handle[name]
    handle[name] = values


def _parameter_vector(evaluator):
    return np.concatenate(
        [p.detach().cpu().numpy().ravel() for p in evaluator.parameters()]
    ).astype(float)


def _set_parameter_vector(evaluator, vector):
    import torch

    vector = np.asarray(vector, dtype=float).ravel()
    loc = 0
    with torch.no_grad():
        for param in evaluator.parameters():
            numel = param.numel()
            chunk = torch.from_numpy(vector[loc : loc + numel]).view(param.shape).type_as(param)
            param.copy_(chunk.to(param.device))
            loc += numel
    if loc != vector.size:
        raise ValueError("sample vector size does not match evaluator parameters")
