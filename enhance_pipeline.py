"""Unified Defense & Surveillance Image Enhancement Pipeline.

Runs classical computer vision enhancers (CLAHE, MSRCR, DCP, Bilateral-Gamma),
Real-ESRGAN blind super-resolution, and a Hybrid (Classical + GAN) pipeline
across a single image or directory, logging quantitative metrics (PSNR, SSIM,
Sharpness, Contrast, Latency/FPS) and exporting side-by-side comparison grids.

Usage:
    # Fast classical-only benchmark (CPU friendly)
    python enhance_pipeline.py --input data/sample_benchmark/degraded --reference_dir data/sample_benchmark/clean --modes clahe msrcr dcp bilateral

    # Full Classical + Real-ESRGAN + Hybrid benchmark (recommended on T4 GPU)
    python enhance_pipeline.py --input data/sample_benchmark/degraded --reference_dir data/sample_benchmark/clean --modes clahe msrcr dcp realesrgan hybrid --gan_model realesr-general-x4v3 --denoise 0.45 --outscale 2.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.metrics import benchmark_callable, evaluate_enhancement
from src.traditional_enhancers import (
    apply_bilateral_gamma,
    apply_clahe_lab,
    apply_dcp_dehaze,
    apply_msrcr,
)
from src.visualizer import create_comparison_grid

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(input_path: Path) -> List[Path]:
    """Gather all supported image files from a single path or directory."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            [p for p in input_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTS]
        )
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def build_enhancer_registry(
    modes: List[str],
    gan_model: str,
    denoise_strength: float,
    outscale: float,
    tile_size: int,
    preserve_size: bool,
) -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Construct the ordered dictionary of enhancement callables requested via CLI."""
    registry: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    gan_engine = None

    needs_gan = any(m in {"realesrgan", "hybrid"} for m in modes)
    if needs_gan:
        from src.gan_enhancer import SurveillanceGANEnhancer

        gan_engine = SurveillanceGANEnhancer(
            model_name=gan_model,
            denoise_strength=denoise_strength,
            tile_size=tile_size,
        )

    for mode in modes:
        if mode == "clahe":
            registry["CLAHE (LAB)"] = lambda img: apply_clahe_lab(img, clip_limit=2.5)
        elif mode == "msrcr":
            registry["MSRCR (Retinex)"] = lambda img: apply_msrcr(img)
        elif mode == "dcp":
            registry["DCP Dehaze"] = lambda img: apply_dcp_dehaze(img)
        elif mode == "bilateral":
            registry["Bilateral+Gamma"] = lambda img: apply_bilateral_gamma(img)
        elif mode == "realesrgan" and gan_engine is not None:
            registry[f"Real-ESRGAN ({gan_model})"] = (
                lambda img, eng=gan_engine: eng.enhance(
                    img, outscale=outscale, preserve_input_size=preserve_size
                )
            )
        elif mode == "hybrid" and gan_engine is not None:
            # Hybrid pipeline: deterministic low-light lift -> GAN super-resolution & artifact cleanup
            registry["Hybrid (CLAHE + Real-ESRGAN)"] = (
                lambda img, eng=gan_engine: eng.enhance(
                    apply_clahe_lab(img, clip_limit=2.0),
                    outscale=outscale,
                    preserve_input_size=preserve_size,
                )
            )
        else:
            raise ValueError(f"Unknown enhancement mode: '{mode}'")

    return registry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Surveillance Image Enhancement & Quantitative Benchmarking Pipeline"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to an input image or folder of degraded surveillance images.",
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        default=None,
        help="Optional directory of clean ground-truth images with matching filenames for PSNR/SSIM.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Directory to save enhanced images, comparison grids, and benchmark CSV.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["clahe", "msrcr", "dcp", "realesrgan", "hybrid"],
        choices=["clahe", "msrcr", "dcp", "bilateral", "realesrgan", "hybrid"],
        help="Enhancement algorithms to execute and compare.",
    )
    parser.add_argument(
        "--gan_model",
        type=str,
        default="realesr-general-x4v3",
        choices=["realesr-general-x4v3", "RealESRGAN_x4plus", "RealESRGAN_x2plus"],
        help="Real-ESRGAN backbone checkpoint.",
    )
    parser.add_argument(
        "--denoise",
        type=float,
        default=0.5,
        help="DNI denoise strength in [0.0, 1.0] for realesr-general-x4v3.",
    )
    parser.add_argument(
        "--outscale",
        type=float,
        default=2.0,
        help="Output spatial magnification factor for Real-ESRGAN.",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=400,
        help="Tile size (px) for Real-ESRGAN to prevent VRAM exhaustion (0 disables tiling).",
    )
    parser.add_argument(
        "--preserve_size",
        action="store_true",
        help="Resize Real-ESRGAN output back to original input dimensions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_files = collect_images(Path(args.input))
    if not input_files:
        raise RuntimeError(f"No supported images found in {args.input}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.reference_dir) if args.reference_dir else None

    enhancers = build_enhancer_registry(
        modes=args.modes,
        gan_model=args.gan_model,
        denoise_strength=args.denoise,
        outscale=args.outscale,
        tile_size=args.tile,
        preserve_size=args.preserve_size,
    )

    benchmark_rows: List[Dict] = []

    for img_path in tqdm(input_files, desc="Enhancing surveillance frames"):
        raw_img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if raw_img is None:
            print(f"[Warning] Skipping unreadable image: {img_path}")
            continue

        ref_img: Optional[np.ndarray] = None
        if ref_dir is not None:
            candidate_ref = ref_dir / img_path.name
            if candidate_ref.exists():
                ref_img = cv2.imread(str(candidate_ref), cv2.IMREAD_COLOR)

        # Evaluate degraded baseline first
        raw_metrics = evaluate_enhancement(raw_img, reference_bgr=ref_img)
        benchmark_rows.append({"image": img_path.name, "method": "Raw Input", **raw_metrics})

        panels: List[Tuple[str, np.ndarray, Optional[Dict[str, float]]]] = [
            ("Raw Input", raw_img, raw_metrics)
        ]

        # Run each selected enhancer and save individual restored frames
        for method_name, fn in enhancers.items():
            enhanced_img, metrics = benchmark_callable(fn, raw_img, reference_bgr=ref_img)
            benchmark_rows.append({"image": img_path.name, "method": method_name, **metrics})
            panels.append((method_name, enhanced_img, metrics))

            safe_method = (
                method_name.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("+", "plus")
            )
            method_dir = output_dir / safe_method
            method_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(method_dir / img_path.name), enhanced_img)

        # Save visual comparison grid for README / inspection
        grid_path = output_dir / "comparisons" / f"{img_path.stem}_comparison.png"
        create_comparison_grid(panels, output_path=grid_path, cols=3)

    # Export detailed per-image and aggregated benchmark tables
    df = pd.DataFrame(benchmark_rows)
    csv_path = output_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)

    numeric_cols = [c for c in df.columns if c not in {"image", "method"}]
    summary = df.groupby("method", sort=False)[numeric_cols].mean().round(3)
    print("\n=== Mean Benchmark Summary ===")
    print(summary.to_string())
    print(f"\nSaved detailed CSV report to: {csv_path}")
    print(f"Saved visual grids to: {output_dir / 'comparisons'}")


if __name__ == "__main__":
    main()
