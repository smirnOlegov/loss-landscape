"""Modernized loss-landscape APIs."""

from .core import LossEvaluator
from .quadratic import (
    Quadratic2D,
    QuadraticFull,
    analyze_full_quadratic,
    analyze_surface_file,
    l2_grid,
    l2_montecarlo,
)

__all__ = [
    "LossEvaluator",
    "Quadratic2D",
    "QuadraticFull",
    "analyze_full_quadratic",
    "analyze_surface_file",
    "l2_grid",
    "l2_montecarlo",
]
