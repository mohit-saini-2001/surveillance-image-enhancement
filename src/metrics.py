"""Quantitative Image Quality & Latency Evaluation Metrics.

Supports both:
    - Full-Reference metrics (PSNR, SSIM) when a clean ground-truth frame is
      available (e.g., LOL dataset or synthetically degraded surveillance frames).
    - No-Reference metrics (Laplacian Sharpness, RMS Contrast, Shannon Entropy,
      Mean Luminance) for real-world dark/hazy field feeds without ground truth.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_no_reference_metrics(bgr_image: np.ndarray) -> Dict[str, float]:
    """Compute reference-free perceptual statistics on a single frame.

    Args:
        bgr_image: Input BGR or grayscale uint8 image.

    Returns:
        Dictionary with mean brightness, RMS contrast, Laplacian edge sharpness,
        and grayscale Shannon entropy (information richness in bits).
    """
    gray = (
        cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        if bgr_image.ndim == 3
        else bgr_image
    )

    # Mean exposure level (0-255)
    mean_luminance = float(np.mean(gray))

    # RMS contrast (standard deviation of pixel intensities)
    rms_contrast = float(np.std(gray.astype(np.float64)))

    # Edge sharpness proxy via variance of the 2D Laplacian operator
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Shannon entropy measures detail/texture richness across intensity bins
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    probs = hist / max(hist.sum(), 1.0)
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))

    return {
        "mean_luminance": round(mean_luminance, 2),
        "rms_contrast": round(rms_contrast, 2),
        "sharpness_laplacian": round(laplacian_var, 2),
        "entropy_bits": round(entropy, 3),
    }


def evaluate_enhancement(
    enhanced_bgr: np.ndarray,
    reference_bgr: Optional[np.ndarray] = None,
    latency_ms: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate an enhanced image with full-reference and no-reference metrics.

    If `reference_bgr` is supplied and dimensions differ (e.g., after 2x/4x
    super-resolution), `enhanced_bgr` is area-downsampled to match reference
    dimensions before computing PSNR and SSIM.

    Args:
        enhanced_bgr: Enhanced output image (BGR uint8).
        reference_bgr: Optional clean ground-truth image (BGR uint8).
        latency_ms: Optional measured inference time in milliseconds.

    Returns:
        Dictionary of quantitative metrics ready for DataFrame/CSV logging.
    """
    results: Dict[str, float] = {}
    if latency_ms is not None:
        results["latency_ms"] = round(latency_ms, 2)
        results["fps"] = round(1000.0 / max(latency_ms, 1e-3), 2)

    if reference_bgr is not None:
        ref = reference_bgr
        enh = enhanced_bgr
        if enh.shape[:2] != ref.shape[:2]:
            enh = cv2.resize(enh, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        if enh.ndim == 2 and ref.ndim == 3:
            enh = cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)
        elif enh.ndim == 3 and ref.ndim == 2:
            ref = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)

        psnr_val = peak_signal_noise_ratio(ref, enh, data_range=255)
        ssim_val = structural_similarity(
            ref,
            enh,
            channel_axis=-1 if ref.ndim == 3 else None,
            data_range=255,
        )
        results["psnr_db"] = round(float(psnr_val), 3)
        results["ssim"] = round(float(ssim_val), 4)

    results.update(compute_no_reference_metrics(enhanced_bgr))
    return results


def benchmark_callable(
    fn: Callable[[np.ndarray], np.ndarray],
    bgr_image: np.ndarray,
    reference_bgr: Optional[np.ndarray] = None,
    warmup: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run an enhancement function, measure wall-clock latency, and compute metrics."""
    if warmup:
        _ = fn(bgr_image)

    start = time.perf_counter()
    output = fn(bgr_image)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    metrics = evaluate_enhancement(output, reference_bgr=reference_bgr, latency_ms=elapsed_ms)
    return output, metrics
