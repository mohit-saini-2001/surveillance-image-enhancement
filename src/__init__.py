"""Surveillance Image Enhancement package.

Provides classical computer vision restoration baselines (CLAHE, MSRCR, DCP)
alongside a production-ready Real-ESRGAN super-resolution wrapper and
quantitative benchmarking utilities.
"""

from .traditional_enhancers import (
    apply_clahe_lab,
    apply_msrcr,
    apply_dcp_dehaze,
    apply_bilateral_gamma,
)
from .metrics import evaluate_enhancement, compute_no_reference_metrics
from .visualizer import create_comparison_grid

__all__ = [
    "apply_clahe_lab",
    "apply_msrcr",
    "apply_dcp_dehaze",
    "apply_bilateral_gamma",
    "evaluate_enhancement",
    "compute_no_reference_metrics",
    "create_comparison_grid",
]
