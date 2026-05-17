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
