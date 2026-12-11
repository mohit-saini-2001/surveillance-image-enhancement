# Low-Light & Adverse-Weather Surveillance Image Enhancement

A modular computer vision restoration pipeline built for tactical, aerial, and night-time surveillance feeds. This repository benchmarks **deterministic classical OpenCV algorithms** (CLAHE, Multi-Scale Retinex, Dark Channel Prior dehazing) against **GAN-based blind super-resolution** (`Real-ESRGAN`) and a **Hybrid Classical + GAN pipeline**—evaluating restoration quality (`PSNR`, `SSIM`, Sharpness, Contrast) alongside edge inference latency (`ms/frame`, `FPS`).

---

## Key Engineering Features

* **Classical Edge-Ready Baselines (`src/traditional_enhancers.py`):**
  * **CIELAB CLAHE:** Boosts local target contrast on the luminance channel without inducing color shifts.
  * **Multi-Scale Retinex with Color Restoration (MSRCR):** Recovers hidden details in deep night shadows via multi-scale illumination-reflectance separation.
  * **Dark Channel Prior (DCP) Dehazing:** Removes atmospheric haze, fog, and smoke using guided-filter transmission refinement.
  * **Adaptive Gamma + Bilateral Denoising:** Fast edge-preserving exposure normalization for real-time CPU streams.
* **Production Real-ESRGAN Wrapper (`src/gan_enhancer.py`):**
  * Supports `realesr-general-x4v3` (with tunable Deep Network Interpolation denoising strength `--denoise`), `RealESRGAN_x4plus`, and `RealESRGAN_x2plus`.
  * Includes **tiled inference** (`--tile 400`) to prevent VRAM exhaustion on high-resolution surveillance imagery and **FP16 mixed precision** on CUDA GPUs.
  * Ships with an automatic runtime compatibility shim for `basicsr` on modern PyTorch 2.x / `torchvision >= 0.17` environments.
* **Automated Quantitative Benchmarking (`src/metrics.py` & `enhance_pipeline.py`):**
  * Computes full-reference (`PSNR`, `SSIM`) and no-reference (`Laplacian Sharpness`, `RMS Contrast`, `Shannon Entropy`) metrics plus per-frame latency (`ms` / `FPS`).
  * Automatically exports side-by-side comparison grids and a `benchmark_results.csv` report.

---

## Repository Structure

```text
surveillance-image-enhancement/
├── enhance_pipeline.py                 # Main CLI for batch enhancement & benchmarking
├── requirements.txt                    # Python dependencies
├── src/
│   ├── traditional_enhancers.py        # CLAHE, MSRCR, DCP Dehaze, Bilateral+Gamma
│   ├── gan_enhancer.py                 # Real-ESRGAN wrapper (DNI, tiling, FP16, PyTorch 2.x shim)
│   ├── metrics.py                      # PSNR, SSIM, Sharpness, Contrast, Entropy, Latency
│   └── visualizer.py                   # Side-by-side comparison grid builder
├── scripts/
│   └── generate_synthetic_test_data.py # Creates paired night/hazy test frames for PSNR/SSIM
└── notebooks/
    └── Surveillance_Enhancement_Colab.ipynb  # Ready-to-run Google Colab T4 notebook
```

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/mohit-saini-2001/surveillance-image-enhancement.git
cd surveillance-image-enhancement
pip install -r requirements.txt
```

### 2. Generate Sample Paired Test Data (or add your own ExDark / LOL / UAV frames)
```bash
python scripts/generate_synthetic_test_data.py --out_dir data/sample_benchmark
```

### 3. Run the Full Benchmark Pipeline
```bash
python enhance_pipeline.py \
  --input data/sample_benchmark/degraded \
  --reference_dir data/sample_benchmark/clean \
  --output outputs \
  --modes clahe msrcr dcp realesrgan hybrid \
  --gan_model realesr-general-x4v3 \
  --denoise 0.45 \
  --outscale 2.0 \
  --tile 400
```

> **Running on Google Colab (Free T4 GPU):** Open `notebooks/Surveillance_Enhancement_Colab.ipynb`, select **Runtime -> Change runtime type -> T4 GPU**, and execute all cells to generate visual grids and real hardware latency metrics.

---

## Benchmark Summary (Populate After Running on Your Dataset)

| Method | Category | PSNR (dB) | SSIM | Sharpness | Latency (ms/frame) | Ideal Deployment |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Raw Input** | Baseline | — | — | — | — | Unprocessed feed |
| **CLAHE (LAB)** | Classical CV | *TBD* | *TBD* | *TBD* | *TBD* | Ultra-low-latency edge CPU |
| **MSRCR (Retinex)** | Classical CV | *TBD* | *TBD* | *TBD* | *TBD* | Deep shadow night recovery |
| **DCP Dehaze** | Classical CV | *TBD* | *TBD* | *TBD* | *TBD* | Fog / smoke / haze feeds |
| **Real-ESRGAN (`x4v3`)** | Deep Learning (GAN) | *TBD* | *TBD* | *TBD* | *TBD* | Distant small-target upscaling |
| **Hybrid (CLAHE + GAN)** | Classical + GAN | *TBD* | *TBD* | *TBD* | *TBD* | Dark + low-res tactical imagery |

*(Add your generated `outputs/comparisons/*_comparison.png` visuals here after running on ExDark, LOL, or VisDrone night frames.)*

---

## Acknowledgments & Open-Source Attribution

* Pretrained blind super-resolution architectures (`SRVGGNetCompact`, `RRDBNet`) and inference utilities are powered by **[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** and **[BasicSR](https://github.com/XPixelGroup/BasicSR)** under the BSD-3-Clause License.
