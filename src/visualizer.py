"""Side-by-Side Visual Comparison Grid Generator.

Produces publication-ready multi-panel comparison strips with crisp title
banners and optional metric overlays—ideal for GitHub README documentation
and technical defense portfolio presentations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _draw_banner(
    image: np.ndarray,
    title: str,
    subtitle: str = "",
    banner_height: int = 44,
) -> np.ndarray:
    """Attach a dark header banner with crisp white label text above an image."""
    h, w = image.shape[:2]
    banner = np.full((banner_height, w, 3), (22, 26, 33), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        banner,
        title,
        (10, 20),
        font,
        0.55,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            banner,
            subtitle,
            (10, 37),
            font,
            0.42,
            (130, 220, 170),
            1,
            cv2.LINE_AA,
        )

    return np.vstack([banner, image])


def create_comparison_grid(
    panels: List[Tuple[str, np.ndarray, Optional[Dict[str, float]]]],
    output_path: str | Path,
    cols: int = 3,
    panel_width: int = 480,
) -> np.ndarray:
    """Arrange multiple enhanced outputs into a labeled grid image.

    Args:
        panels: List of `(method_name, bgr_image, metrics_dict)` tuples.
        output_path: Destination file path (e.g., `outputs/comparison_grid.png`).
        cols: Number of columns per row.
        panel_width: Standardized display width (px) per panel; height scales
            proportionally to match the first panel's aspect ratio.

    Returns:
        Combined BGR uint8 grid image.
    """
    if not panels:
        raise ValueError("At least one panel is required to build a comparison grid.")

    base_h, base_w = panels[0][1].shape[:2]
    panel_height = int(round(panel_width * (base_h / max(base_w, 1))))

    formatted_tiles: List[np.ndarray] = []
    for title, img, metrics in panels:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        resized = cv2.resize(bgr, (panel_width, panel_height), interpolation=cv2.INTER_AREA)

        subtitle_parts: List[str] = []
        if metrics:
            if "psnr_db" in metrics:
                subtitle_parts.append(f"PSNR:{metrics['psnr_db']:.2f}dB")
            if "ssim" in metrics:
                subtitle_parts.append(f"SSIM:{metrics['ssim']:.3f}")
            if "latency_ms" in metrics:
                subtitle_parts.append(f"{metrics['latency_ms']:.1f}ms")
            elif "rms_contrast" in metrics:
                subtitle_parts.append(f"Contrast:{metrics['rms_contrast']:.1f}")
        subtitle = " | ".join(subtitle_parts)

        formatted_tiles.append(_draw_banner(resized, title, subtitle))

    # Pad incomplete final row with dark filler panels
    tile_h, tile_w = formatted_tiles[0].shape[:2]
    while len(formatted_tiles) % cols != 0:
        formatted_tiles.append(np.full((tile_h, tile_w, 3), (15, 18, 22), dtype=np.uint8))

    rows: List[np.ndarray] = []
    pad = np.full((tile_h, 6, 3), (45, 52, 62), dtype=np.uint8)
    for idx in range(0, len(formatted_tiles), cols):
        row_items = formatted_tiles[idx : idx + cols]
        interleaved: List[np.ndarray] = []
        for j, item in enumerate(row_items):
            if j > 0:
                interleaved.append(pad)
            interleaved.append(item)
        rows.append(np.hstack(interleaved))

    h_pad = np.full((6, rows[0].shape[1], 3), (45, 52, 62), dtype=np.uint8)
    final_rows: List[np.ndarray] = []
    for r_idx, row in enumerate(rows):
        if r_idx > 0:
            final_rows.append(h_pad)
        final_rows.append(row)

    grid = np.vstack(final_rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)
    return grid
