"""Synthetic Adverse-Condition Surveillance Test Generator.

Defense optical datasets often lack exact clean/degraded ground-truth pairs.
This script generates controlled low-light, noisy, and hazy test scenes so
you can rigorously benchmark PSNR, SSIM, and restoration fidelity across
classical OpenCV pipelines and Real-ESRGAN.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np


def synthesize_aerial_scene(width: int = 640, height: int = 480) -> np.ndarray:
    """Render a clean synthetic airfield/perimeter scene if no input image is provided."""
    rng = np.random.default_rng(42)
    terrain = rng.integers(55, 85, size=(height, width, 3), dtype=np.uint8)
    terrain[:, :, 1] = np.clip(terrain[:, :, 1] + 25, 0, 255)  # olive tint
    canvas = cv2.GaussianBlur(terrain, (5, 5), 0)

    # Runway tarmac & markings
    cv2.rectangle(canvas, (70, 170), (570, 290), (75, 78, 82), -1)
    cv2.rectangle(canvas, (70, 170), (570, 290), (200, 200, 200), 2)
    for x in range(100, 540, 55):
        cv2.rectangle(canvas, (x, 226), (x + 30, 234), (235, 235, 235), -1)

    # Hangar structures
    cv2.rectangle(canvas, (110, 55), (250, 135), (145, 150, 155), -1)
    cv2.rectangle(canvas, (110, 55), (250, 135), (60, 65, 70), 2)
    cv2.rectangle(canvas, (300, 65), (430, 135), (130, 140, 148), -1)

    # Stylized small aerial / ground vehicles (representing small distant targets)
    cv2.rectangle(canvas, (180, 210), (218, 226), (45, 115, 180), -1)
    cv2.rectangle(canvas, (390, 240), (425, 254), (185, 185, 195), -1)
    cv2.circle(canvas, (490, 110), 18, (180, 180, 170), 2)
    cv2.putText(canvas, "H", (483, 117), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 210), 2)

    # Perimeter road & watchtower
    cv2.line(canvas, (0, 380), (width, 350), (95, 95, 92), 18)
    cv2.rectangle(canvas, (505, 315), (545, 355), (165, 155, 140), -1)
    return canvas


def degrade_low_light_and_noise(
    clean_bgr: np.ndarray,
    gamma: float = 2.8,
    exposure_scale: float = 0.42,
    noise_sigma: float = 9.0,
    downscale_factor: float = 0.5,
) -> np.ndarray:
    """Simulate dark, low-resolution night surveillance with sensor read noise."""
    h, w = clean_bgr.shape[:2]
    rng = np.random.default_rng(7)

    # Downscale to simulate distant optics / low-res sensor
    small = cv2.resize(
        clean_bgr,
        (max(1, int(w * downscale_factor)), max(1, int(h * downscale_factor))),
        interpolation=cv2.INTER_AREA,
    )
    img_f = small.astype(np.float32) / 255.0

    # Non-linear low-light exposure drop
    dark = (img_f ** gamma) * exposure_scale * 255.0
    noise = rng.normal(0.0, noise_sigma, size=dark.shape).astype(np.float32)
    noisy_dark = np.clip(dark + noise, 0.0, 255.0).astype(np.uint8)
    return noisy_dark


def degrade_atmospheric_haze(
    clean_bgr: np.ndarray,
    beta: float = 1.6,
    airlight: float = 215.0,
) -> np.ndarray:
    """Simulate uniform + depth-graded atmospheric fog/haze."""
    h, _ = clean_bgr.shape[:2]
    # Vertical depth gradient (horizon near top is hazier than foreground)
    depth = np.linspace(1.0, 0.35, h, dtype=np.float32)[:, None, None]
    transmission = np.exp(-beta * depth)
    hazy = clean_bgr.astype(np.float32) * transmission + airlight * (1.0 - transmission)
    return np.clip(hazy, 0.0, 255.0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paired surveillance degradation tests.")
    parser.add_argument("--source", type=str, default=None, help="Optional clean input image path.")
    parser.add_argument("--out_dir", type=str, default="data/sample_benchmark", help="Output folder.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "clean").mkdir(parents=True, exist_ok=True)
    (out_dir / "degraded").mkdir(parents=True, exist_ok=True)

    if args.source and Path(args.source).exists():
        clean = cv2.imread(args.source)
        stem = Path(args.source).stem
    else:
        clean = synthesize_aerial_scene()
        stem = "airfield_scene"

    cv2.imwrite(str(out_dir / "clean" / f"{stem}_night.png"), clean)
    cv2.imwrite(str(out_dir / "degraded" / f"{stem}_night.png"), degrade_low_light_and_noise(clean))

    cv2.imwrite(str(out_dir / "clean" / f"{stem}_hazy.png"), clean)
    cv2.imwrite(str(out_dir / "degraded" / f"{stem}_hazy.png"), degrade_atmospheric_haze(clean))

    print(f"Generated paired test images in: {out_dir}")


if __name__ == "__main__":
    main()
