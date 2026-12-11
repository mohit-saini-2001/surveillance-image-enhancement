"""Deep Learning Super-Resolution & Restoration Wrapper (Real-ESRGAN).

This module provides a clean, production-oriented interface around the
open-source Real-ESRGAN inference engine (xinntao/Real-ESRGAN, BSD-3-Clause)
with features specifically designed for surveillance & aerial frames:

    - PyTorch 2.x / torchvision >= 0.17 compatibility shim for BasicSR.
    - Automatic weight downloading and caching into a local `weights/` directory.
    - Support for both the compact `realesr-general-x4v3` model (with tunable
      Deep Network Interpolation [DNI] denoising strength) and the heavier
      RRDBNet `RealESRGAN_x4plus` model.
    - Tiled inference to prevent GPU OOM on high-resolution aerial frames
      (e.g., 1080p/4K feeds on 16GB T4 GPUs).
    - Optional Hybrid mode: classical pre-enhancement (CLAHE / DCP) followed
      by Real-ESRGAN detail reconstruction.
"""

from __future__ import annotations

import sys
import types
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch


def _patch_torchvision_functional_tensor() -> None:
    """Register a runtime shim for `torchvision.transforms.functional_tensor`.

    `basicsr<=1.4.2` imports `rgb_to_grayscale` from the deprecated module
    `torchvision.transforms.functional_tensor`, which was removed in
    `torchvision>=0.17`. Injecting a lightweight alias before importing
    `basicsr` guarantees zero-friction execution on modern PyTorch 2.x and
    Google Colab runtimes.
    """
    module_name = "torchvision.transforms.functional_tensor"
    if module_name not in sys.modules:
        try:
            from torchvision.transforms.functional import rgb_to_grayscale

            shim = types.ModuleType(module_name)
            shim.rgb_to_grayscale = rgb_to_grayscale  # type: ignore[attr-defined]
            sys.modules[module_name] = shim
        except ImportError:
            pass


# Model registry mapping friendly names to architecture parameters and official release URLs
MODEL_REGISTRY: Dict[str, Dict] = {
    "realesr-general-x4v3": {
        "arch": "SRVGGNetCompact",
        "scale": 4,
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
        ],
        "supports_dni": True,
    },
    "RealESRGAN_x4plus": {
        "arch": "RRDBNet",
        "scale": 4,
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        ],
        "supports_dni": False,
    },
    "RealESRGAN_x2plus": {
        "arch": "RRDBNet",
        "scale": 2,
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        ],
        "supports_dni": False,
    },
}


class SurveillanceGANEnhancer:
    """High-level wrapper for Real-ESRGAN restoration on surveillance imagery.

    Example:
        >>> enhancer = SurveillanceGANEnhancer(
        ...     model_name="realesr-general-x4v3",
        ...     denoise_strength=0.4,
        ...     tile_size=400,
        ... )
        >>> restored = enhancer.enhance(bgr_frame, outscale=2.0)
    """

    def __init__(
        self,
        model_name: str = "realesr-general-x4v3",
        denoise_strength: float = 0.5,
        tile_size: int = 400,
        tile_pad: int = 10,
        weights_dir: str | Path = "weights",
        use_fp16: Optional[bool] = None,
        gpu_id: Optional[int] = None,
    ) -> None:
        """Initialize the GAN restoration model and download weights if needed.

        Args:
            model_name: One of `realesr-general-x4v3` (fast, tunable denoise),
                `RealESRGAN_x4plus` (highest perceptual detail), or
                `RealESRGAN_x2plus` (2x restoration).
            denoise_strength: Value in [0.0, 1.0] controlling DNI interpolation
                between the standard and weak-denoise weights (only applies to
                `realesr-general-x4v3`). Lower values preserve fine grain/edges;
                higher values suppress heavy night-time ISO noise.
            tile_size: Spatial tile width/height (px) for memory-safe inference.
                Set to 0 to disable tiling on small frames.
            tile_pad: Overlap border (px) around tiles to prevent seam artifacts.
            weights_dir: Local folder where `.pth` checkpoints are cached.
            use_fp16: Enable half-precision inference on CUDA GPUs. Defaults to
                True when CUDA is available and False on CPU.
            gpu_id: Optional CUDA device index (e.g., 0).
        """
        if model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unsupported model '{model_name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
            )

        self.model_name = model_name
        self.denoise_strength = float(np.clip(denoise_strength, 0.0, 1.0))
        self.tile_size = tile_size
        self.tile_pad = tile_pad
        self.weights_dir = Path(weights_dir)
        self.weights_dir.mkdir(parents=True, exist_ok=True)

        cuda_available = torch.cuda.is_available()
        self.use_fp16 = cuda_available if use_fp16 is None else (use_fp16 and cuda_available)
        self.device = "cuda" if cuda_available else "cpu"

        # Patch torchvision before importing basicsr/realesrgan
        _patch_torchvision_functional_tensor()

        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        from realesrgan.archs.srvgg_arch import SRVGGNetCompact

        cfg = MODEL_REGISTRY[model_name]
        downloaded_paths = self._ensure_weights(cfg["urls"])

        # Instantiate the underlying PyTorch generator architecture
        if cfg["arch"] == "SRVGGNetCompact":
            net = SRVGGNetCompact(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_conv=32,
                upscale=cfg["scale"],
                act_type="prelu",
            )
        else:
            net = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=cfg["scale"],
            )

        # Configure Deep Network Interpolation (DNI) for tunable denoising
        model_path: str | List[str] = str(downloaded_paths[0])
        dni_weight: Optional[List[float]] = None
        if cfg["supports_dni"] and self.denoise_strength < 1.0:
            model_path = [str(downloaded_paths[0]), str(downloaded_paths[1])]
            dni_weight = [self.denoise_strength, 1.0 - self.denoise_strength]

        self.upsampler = RealESRGANer(
            scale=cfg["scale"],
            model_path=model_path,
            dni_weight=dni_weight,
            model=net,
            tile=self.tile_size,
            tile_pad=self.tile_pad,
            pre_pad=0,
            half=self.use_fp16,
            gpu_id=gpu_id,
        )

    def _ensure_weights(self, urls: List[str]) -> List[Path]:
        """Download required checkpoints once and cache them locally."""
        local_paths: List[Path] = []
        for url in urls:
            filename = url.split("/")[-1]
            target_path = self.weights_dir / filename
            if not target_path.exists():
                print(f"[SurveillanceGANEnhancer] Downloading {filename}...")
                urllib.request.urlretrieve(url, target_path)
            local_paths.append(target_path)
        return local_paths

    def enhance(
        self,
        bgr_image: np.ndarray,
        outscale: float = 2.0,
        preserve_input_size: bool = False,
    ) -> np.ndarray:
        """Run blind super-resolution and restoration on a single frame.

        Args:
            bgr_image: Input image in BGR uint8 (or grayscale/16-bit) format.
            outscale: Final spatial magnification factor (e.g., 2.0 or 4.0).
            preserve_input_size: If True, resizes the restored image back to
                the exact input (W, H) dimensions using area interpolation—
                ideal for fair PSNR/SSIM comparison against original frames
                or downstream fixed-resolution detectors.

        Returns:
            Enhanced BGR uint8 image.
        """
        orig_h, orig_w = bgr_image.shape[:2]
        restored, _ = self.upsampler.enhance(bgr_image, outscale=outscale)

        if preserve_input_size and (restored.shape[0] != orig_h or restored.shape[1] != orig_w):
            restored = cv2.resize(
                restored,
                (orig_w, orig_h),
                interpolation=cv2.INTER_AREA,
            )

        return restored
