# CV-HW1-Image_Enhancement

Computer Vision HW1 – Classical Image Enhancement of Degraded Photographs

## Objective
Enhance photographs affected by low contrast, non-uniform illumination / shadows,
and noise using classical image-processing methods, and compare them
quantitatively (PSNR, SSIM) and qualitatively (visual comparison figures).

## Methods
1. Baseline – degraded image, unchanged.
2. Linear contrast stretching – rescale intensities on the luminance channel.
3. Histogram equalization – equalization of the V channel in HSV
   (comment on color shifts and noise amplification).
4. Gamma correction – non-linear luminance mapping (gamma = 0.6), the chosen
   fourth method.

## Environment
- Python 3.11
- Dependencies: opencv-python, numpy, scikit-image, matplotlib

Install:

    pip install -r requirements.txt

## Run

    python run_me.py

The script: loads images from `images/originals/`, generates degraded copies
into `images/degraded/`, applies all four methods, writes enhanced images to
`results/outputs/`, and writes `results/metrics.csv` (PSNR, SSIM).

## Degradation parameters (fixed, reproducible)
- Random seed: 42
- Contrast reduction factor: 0.5 (intensities scaled toward the mean)
- Gaussian noise: sigma = 10 on the 0–255 scale
- All methods use the same degraded inputs and parameters.

## Metrics
- PSNR (dB) against the clean original (mandatory).
- SSIM via `skimage.metrics.structural_similarity` (channel_axis=2).

## Repository structure
| Path | Content |
|---|---|
| `images/originals/` | clean reference photographs |
| `images/degraded/` | synthetically degraded versions |
| `results/outputs/` | enhanced results per method |
| `results/metrics.csv` | PSNR and SSIM for every image × method |
| `run_me.py` | end-to-end pipeline |

## Image sources and licenses
| Image | Source | License |
|---|---|---|
| photo1.jpg | Own photograph | CC0 / own work |
| photo2.jpg | Own photograph | Own work |
| photo3.jpg | Own photograph | Own work |

(If using downloaded images, replace this row with the URL and the exact
license, e.g. Unsplash license / CC BY 4.0, and give author credit.)

## Notes
The clean originals serve only as references for the synthetic degradations;
in a real deployment no clean reference would be available.
