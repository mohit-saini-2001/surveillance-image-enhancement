# Low-Light & Adverse-Weather Surveillance Image Enhancement

A modular computer vision restoration pipeline built for tactical, aerial, and night-time surveillance feeds. This repository benchmarks **deterministic classical OpenCV algorithms** (CLAHE, Multi-Scale Retinex, Dark Channel Prior dehazing) against **GAN-based blind super-resolution** (`Real-ESRGAN`) and a **Hybrid Classical + GAN pipeline**—evaluating restoration quality (`PSNR`, `SSIM`, Sharpness, Contrast, Entropy) alongside real hardware latency (`ms/frame`, `FPS`) on an NVIDIA Tesla T4 GPU.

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
├── enhance_pipeline.py                      # Main CLI for batch enhancement & benchmarking
├── requirements.txt                         # Python dependencies
├── assets/                                  # Visual comparison grids generated on T4 GPU
├── src/
│   ├── traditional_enhancers.py             # CLAHE, MSRCR, DCP Dehaze, Bilateral+Gamma
│   ├── gan_enhancer.py                      # Real-ESRGAN wrapper (DNI, tiling, FP16, PyTorch 2.x shim)
│   ├── metrics.py                           # PSNR, SSIM, Sharpness, Contrast, Entropy, Latency
│   └── visualizer.py                        # Side-by-side comparison grid builder
├── scripts/
│   └── generate_synthetic_test_data.py      # Creates paired night/hazy test frames for PSNR/SSIM
└── notebooks/
    └── Surveillance_Enhancement_Colab.ipynb # Ready-to-run Google Colab T4 notebook
```

---

## Benchmark Results (NVIDIA Tesla T4 GPU)

### 1. Overall Mean Performance (Night + Haze Combined)

| Method | Category | PSNR (dB) | SSIM | Sharpness | Mean Latency (ms) | Mean FPS | Ideal Deployment |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Raw Input** | Baseline | 9.75 | 0.420 | 311.10 | — | — | Unprocessed feed |
| **CLAHE (LAB)** | Classical CV | 10.74 | 0.469 | 1,389.08 | 43.31 | 195.72 | Ultra-low-latency edge CPU |
| **MSRCR (Retinex)** | Classical CV | 15.64 | 0.451 | 17,065.51 | 1,129.05 | 1.54 | Deep shadow contrast lift |
| **DCP Dehaze** | Classical CV | **16.07** | **0.520** | 576.01 | 59.11 | 22.50 | Fog / smoke / haze feeds |
| **Real-ESRGAN (`x4v3`)** | Deep Learning (GAN) | 9.63 | 0.415 | 187.44 | 865.90 | 6.18 | Distant small-target upscaling |
| **Hybrid (CLAHE + GAN)** | Classical + GAN | 10.36 | 0.510 | 372.44 | 199.45 | 8.41 | Dark + noisy low-res feeds |

### 2. Per-Scenario Breakdown (Key Engineering Takeaways)

| Scenario | Best Performing Method | PSNR (dB) | SSIM | Latency (ms) | Key Insight |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Atmospheric Haze** (`airfield_scene_hazy`) | **DCP Dehaze** | **22.23** *(vs. 9.55 raw)* | **0.950** *(vs. 0.747 raw)* | 88.53 (11.3 FPS) | Physics-based atmospheric scattering recovery significantly outperforms blind GANs on uniform/depth haze. |
| **Low-Light + Noise + Low-Res** (`airfield_scene_night`) | **Hybrid (CLAHE + Real-ESRGAN)** | **11.06** *(vs. 9.95 raw)* | **0.281** *(vs. 0.093 raw)* | 72.74 (13.8 FPS) | Achieves a **3.0x SSIM gain** over raw night footage—CLAHE lifts dark signal first, then Real-ESRGAN suppresses read noise and reconstructs target structure. |
| **Edge Speed Baseline** (`airfield_scene_night`) | **CLAHE (LAB)** | 11.71 | 0.194 | **2.63 (379.5 FPS)** | Deterministic sub-3ms preprocessing suitable for constrained onboard UAV CPUs. |

---

## Visual Results (Classical CV vs. Real-ESRGAN vs. Hybrid)

### Atmospheric Haze Removal
![Haze Restoration Comparison](assets/airfield_scene_hazy_comparison.png)

### Low-Light & Noise Restoration
![Night Restoration Comparison](assets/airfield_scene_night_comparison.png)

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/mohit-saini-2001/surveillance-image-enhancement.git](https://github.com/mohit-saini-2001/surveillance-image-enhancement.git)
cd surveillance-image-enhancement
pip install -r requirements.txt
```
> **Note for Python 3.13 / Google Colab runtimes:** Install the Python 3.13–compatible `BasicSR` build before `realesrgan`:
> ```bash
> pip install --no-build-isolation "git+[https://github.com/XPixelGroup/BasicSR.git@refs/pull/736/head](https://github.com/XPixelGroup/BasicSR.git@refs/pull/736/head)"
> pip install --no-deps realesrgan
> ```

### 2. Generate Paired Test Data (or add your own ExDark / LOL / UAV frames)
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

> **Running on Google Colab (Free T4 GPU):** Open `notebooks/Surveillance_Enhancement_Colab.ipynb`, select **Runtime -> Change runtime type -> T4 GPU**, and execute all cells.

---

## Acknowledgments & Open-Source Attribution

* Pretrained blind super-resolution architectures (`SRVGGNetCompact`, `RRDBNet`) and inference utilities are powered by **[xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** and **[BasicSR](https://github.com/XPixelGroup/BasicSR)** under the BSD-3-Clause License.
