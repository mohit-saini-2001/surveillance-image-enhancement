"""Classical Computer Vision Image Enhancement Algorithms.

This module implements fast, deterministic image restoration techniques
tailored for optical and aerial surveillance imagery captured under
low-light, high-noise, or hazy/smoky atmospheric conditions.

Implemented Pipelines:
    1. LAB-Space CLAHE: Local contrast amplification without hue distortion.
    2. Multi-Scale Retinex with Color Restoration (MSRCR): Shadow detail
       recovery based on illumination-reflectance decomposition.
    3. Dark Channel Prior (DCP) Dehazing: Atmospheric scattering removal
       with guided-filter transmission refinement.
    4. Adaptive Gamma + Bilateral Filtering: Fast edge-preserving night lift.
"""

from typing import Sequence, Tuple
import cv2
import numpy as np


def apply_clahe_lab(
    bgr_image: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast by applying CLAHE strictly to the luminance channel.

    Operating in CIELAB space prevents the severe color shifts and channel
    clipping that occur when histogram equalization is applied directly in BGR.

    Args:
        bgr_image: Input image in OpenCV BGR uint8 format (H, W, 3).
        clip_limit: Threshold for contrast limiting. Higher values increase
            local contrast but may amplify sensor noise in dark regions.
        tile_grid_size: Grid dimensions (rows, cols) for contextual regions.

    Returns:
        Contrast-enhanced BGR uint8 image.
    """
    if bgr_image.ndim == 2:
        # Handle single-channel grayscale / thermal inputs directly
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(bgr_image)

    # Convert BGR -> CIELAB so luminance (L) is decoupled from chrominance (A, B)
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Equalize local luminance histograms while capping amplification slope
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def _single_scale_retinex(img_float: np.ndarray, sigma: float) -> np.ndarray:
    """Compute Single-Scale Retinex (SSR): log(I) - log(Gaussian(I, sigma))."""
    blurred = cv2.GaussianBlur(img_float, (0, 0), sigmaX=sigma, sigmaY=sigma)
    # Add 1.0 to guarantee strict positivity inside log10()
    return np.log10(img_float + 1.0) - np.log10(blurred + 1.0)


def apply_msrcr(
    bgr_image: np.ndarray,
    sigmas: Sequence[float] = (15.0, 80.0, 250.0),
    alpha: float = 125.0,
    beta: float = 46.0,
    gain: float = 192.0,
    offset: float = -30.0,
    low_clip: float = 0.01,
    high_clip: float = 0.99,
) -> np.ndarray:
    """Enhance low-light frames using Multi-Scale Retinex with Color Restoration.

    Combines fine (small sigma), medium, and global (large sigma) Retinex
    scales to preserve crisp target edges while lifting deep shadows, then
    re-applies chromatic balance via a color restoration factor (CRF).

    Args:
        bgr_image: Input BGR uint8 image.
        sigmas: Standard deviations for multi-scale Gaussian surround filters.
        alpha: Nonlinearity strength parameter for color restoration.
        beta: Scaling constant for color restoration.
        gain: Linear gain applied to final MSRCR response.
        offset: Linear bias offset before percentile stretch.
        low_clip: Lower quantile clipped during dynamic range normalization.
        high_clip: Upper quantile clipped during dynamic range normalization.

    Returns:
        Restored BGR uint8 image.
    """
    if bgr_image.ndim == 2:
        bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)

    img_float = bgr_image.astype(np.float64) + 1.0

    # Step 1: Multi-Scale Retinex (equal-weighted average across scales)
    msr = np.zeros_like(img_float, dtype=np.float64)
    for sigma in sigmas:
        msr += _single_scale_retinex(img_float, sigma)
    msr /= float(len(sigmas))

    # Step 2: Color Restoration Factor to counteract Retinex graying effect
    channel_sum = np.sum(img_float, axis=2, keepdims=True)
    color_restoration = beta * (
        np.log10(alpha * img_float) - np.log10(channel_sum)
    )
    msrcr = gain * (msr * color_restoration) + offset

    # Step 3: Simplest Color Balance (percentile clipping per channel)
    output = np.zeros_like(msrcr)
    for c in range(3):
        channel = msrcr[:, :, c]
        low_val = np.quantile(channel, low_clip)
        high_val = np.quantile(channel, high_clip)
        denom = max(high_val - low_val, 1e-6)
        normalized = (channel - low_val) / denom * 255.0
        output[:, :, c] = np.clip(normalized, 0.0, 255.0)

    return output.astype(np.uint8)


def _guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 40,
    eps: float = 1e-3,
) -> np.ndarray:
    """Edge-preserving guided filter used to refine DCP transmission maps.

    Implemented cleanly using OpenCV box filters to avoid extra contrib
    package dependencies (cv2.ximgproc).
    """
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_64F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_64F, ksize)
    mean_ip = cv2.boxFilter(guide * src, cv2.CV_64F, ksize)
    cov_ip = mean_ip - mean_i * mean_p

    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_64F, ksize)
    var_i = mean_ii - mean_i * mean_i

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_64F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_64F, ksize)
    return mean_a * guide + mean_b


def apply_dcp_dehaze(
    bgr_image: np.ndarray,
    patch_size: int = 15,
    omega: float = 0.90,
    t_min: float = 0.15,
    guided_radius: int = 40,
) -> np.ndarray:
    """Remove atmospheric haze, fog, or smoke using Dark Channel Prior (DCP).

    Based on the physical atmospheric scattering model:
        I(x) = J(x) * t(x) + A * (1 - t(x))
    where I(x) is observed hazy radiance, J(x) is true scene radiance,
    A is global atmospheric light, and t(x) is the medium transmission map.

    Args:
        bgr_image: Input hazy BGR uint8 image.
        patch_size: Spatial window size for computing the dark channel.
        omega: Haze retention factor (0 < omega <= 1) to keep natural depth.
        t_min: Lower bound on transmission to prevent noise blow-up in sky regions.
        guided_radius: Window radius for guided-filter refinement of t(x).

    Returns:
        Dehazed BGR uint8 image.
    """
    if bgr_image.ndim == 2:
        bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)

    img_norm = bgr_image.astype(np.float64) / 255.0

    # Step 1: Compute dark channel (min across RGB channels, then local min filter)
    min_channel = np.min(img_norm, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)

    # Step 2: Estimate atmospheric light A from top 0.1% brightest dark-channel pixels
    num_pixels = dark_channel.size
    top_k = max(int(num_pixels * 0.001), 1)
    flat_dark = dark_channel.ravel()
    flat_img = img_norm.reshape(-1, 3)
    brightest_indices = np.argpartition(flat_dark, -top_k)[-top_k:]
    # Pick the pixel among top_k with highest grayscale intensity
    intensities = np.mean(flat_img[brightest_indices], axis=1)
    atmo_light = flat_img[brightest_indices[np.argmax(intensities)]]
    atmo_light = np.maximum(atmo_light, 1e-3)

    # Step 3: Estimate raw transmission map t(x)
    normalized_by_a = img_norm / atmo_light.reshape(1, 1, 3)
    raw_transmission = 1.0 - omega * cv2.erode(np.min(normalized_by_a, axis=2), kernel)

    # Step 4: Refine transmission map with grayscale guided filter to remove halos
    gray_guide = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    refined_t = _guided_filter(gray_guide, raw_transmission, radius=guided_radius, eps=1e-3)
    refined_t = np.clip(refined_t, t_min, 1.0)

    # Step 5: Recover haze-free scene radiance J(x)
    recovered = (img_norm - atmo_light.reshape(1, 1, 3)) / refined_t[:, :, None] + atmo_light.reshape(1, 1, 3)
    recovered = np.clip(recovered * 255.0, 0.0, 255.0)
    return recovered.astype(np.uint8)


def apply_bilateral_gamma(
    bgr_image: np.ndarray,
    target_brightness: float = 0.45,
    bilateral_d: int = 7,
    sigma_color: float = 40.0,
    sigma_space: float = 40.0,
) -> np.ndarray:
    """Fast edge-preserving denoising followed by adaptive gamma exposure correction.

    Automatically estimates an optimal gamma curve from the frame's mean
    luminance so bright daytime frames remain unaltered while dark night
    frames are lifted cleanly without blurring object silhouettes.

    Args:
        bgr_image: Input BGR uint8 image.
        target_brightness: Desired normalized mean luminance in (0, 1).
        bilateral_d: Diameter of pixel neighborhood for bilateral denoising.
        sigma_color: Filter sigma in color space.
        sigma_space: Filter sigma in coordinate space.

    Returns:
        Denoised and exposure-corrected BGR uint8 image.
    """
    # Step 1: Suppress high-frequency night sensor noise while preserving edges
    denoised = cv2.bilateralFilter(bgr_image, bilateral_d, sigma_color, sigma_space)

    # Step 2: Estimate adaptive gamma based on current average frame brightness
    gray = (
        cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        if denoised.ndim == 3
        else denoised
    )
    mean_luma = float(np.clip(np.mean(gray) / 255.0, 0.02, 0.98))

    # Only brighten when frame is darker than target_brightness
    if mean_luma < target_brightness:
        gamma = np.log(target_brightness) / np.log(mean_luma)
        gamma = float(np.clip(gamma, 0.35, 1.0))
    else:
        gamma = 1.0

    # Precompute 256-entry lookup table for O(1) per-pixel gamma mapping
    lut = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(denoised, lut)
