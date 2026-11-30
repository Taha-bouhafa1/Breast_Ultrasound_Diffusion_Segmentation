# Breast Ultrasound Conditional DDPM Segmentation

Conditional diffusion model for binary tumor segmentation on BUSI breast ultrasound images. Benign and malignant masks are merged as tumor `1`; normal images are background `0`.


## Architecture

The following diagram illustrates the training and inference pipelines of the conditional diffusion framework.

<p align="center">
  <img
    src="Conditional Diffusion for Ultrasound Uncertainty Segmentation.png"
    alt="Conditional DDPM architecture for breast ultrasound tumor segmentation"
    width="100%"
  />
</p>

During training, Gaussian noise is added to the ground-truth mask at sampled timesteps:

$$
M_t = \sqrt{\bar{\alpha}_t} M_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon,
\quad \epsilon \sim \mathcal{N}(0, I).
$$

The conditional network is a nested RSU U-Net with two residual U-blocks per encoder and decoder level, max-pooling downsampling, bilinear upsampling, and a single attention head at the 64 × 64 resolution. It receives the noisy mask \(M_t\), the ultrasound image \(I\), and a timestep embedding \(t\), then predicts the noise \(\hat{\epsilon}_\theta(M_t, I, t)\). The training objective is:

$$
\mathcal{L}_{MSE} = \mathbb{E}_{t, M_0, \epsilon}
\left[ \|\epsilon - \hat{\epsilon}_\theta(M_t, I, t)\|_2^2 \right].
$$

During final inference, DDPM reverse diffusion over \(T=2000\) timesteps starts from Gaussian noise and is conditioned on the ultrasound image to produce a segmentation probability map. Ten stochastic predictions are averaged and binarized; the same samples are used for entropy, variance, mutual information, and Grad-CAM analysis.

Generation mode trains a separate joint diffusion model on image–mask pairs and samples new BUSI-like images and masks from Gaussian noise. When no CLIP backend is available, filtering falls back to deterministic grayscale-thumbnail cosine similarity.

## Experiments

### Main model

- Binary conditional DDPM segmentation with a deterministic 70/15/15 train/validation/test split.
- All inputs are resized to 64 × 64; training uses a linear noise schedule, `T=2000`, full DDPM sampling, 100 epochs, batch size 4, and Adam with learning rate `2.5e-5`.
- Multi-mask union policy; ambiguous label overrides disabled.
- Main setting: normal images are evaluation-only negatives.
- Routine intermediate validation every 10 epochs uses 100-step DDIM sampling, selecting exactly 3 tumor + 1 normal image per figure. Figures show the denoising process (x0 at t=0.75/0.5/0.25), ten masks, mean probability, binary prediction, entropy/variance/mutual information (jet colormap), uncertainty overlays, Grad-CAM overlay, and Diffusion-CAM overlay.
- Full uncertainty analysis at epochs 10, 50, and 100: entropy, variance, mutual information, Grad-CAM (computed with real captured diffusion state x_t), Diffusion-CAM (conditioning-image gradient), and visualization figures showing the ultrasound, ground truth, denoising steps, ten masks, mean probability, binary prediction, uncertainty overlays, and Grad-CAM/Diffusion-CAM overlays.
- Metrics: Dice, IoU, HD95, precision, recall, and specificity.
- Final test evaluates all test images with the full DDPM protocol: 2000 steps and ten stochastic samples per image.

### Planned baseline comparisons

- **U-Net**: standard encoder-decoder convolutional segmentation baseline.
- **Attention U-Net**: U-Net with attention gates for focused feature selection.
- **SegNet**: encoder-decoder baseline with pooling-index upsampling.
- **DeepLabV3+**: atrous convolution and ASPP baseline for multi-scale context.
- All baselines use the same binary tumor target, split, preprocessing, and Dice/IoU/HD95 evaluation protocol.

## Project tree

```text
Breast_Ultrasound_Diffusion_Segmentation/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
├── data/splits/
├── datasets/
├── diffusion/
├── evaluation/
├── generation/
├── metrics/
├── models/conditional_ddpm/
├── scripts/
├── training/
└── utils/
```

Generated `results/` and `checkpoints/` are local outputs and are not tracked.

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Commands

Import check:

```bash
python scripts/check_imports.py
```

Preflight smoke test:

```bash
python scripts/preflight.py --project-root . --data-root .
```

Training:

```bash
python training/train_conditional_ddpm.py \
  --project-root . \
  --config configs/conditional_ddpm.yaml \
  --data-root .
```

Resume from latest checkpoint:

```bash
python training/train_conditional_ddpm.py \
  --project-root . \
  --config configs/conditional_ddpm.yaml \
  --data-root . \
  --resume-latest
```

Final evaluation:

```bash
python evaluation/evaluate_final.py --project-root . --data-root .
```

Final evaluation runs only after training completes successfully.

Image–mask generation requires a joint image–mask checkpoint. Set `train.enabled: true` in `configs/generation.yaml` once to train it, then generate samples:

```bash
python generation/generate_image_mask.py \
  --config configs/generation.yaml \
  --checkpoint checkpoints/generation/best.pth \
  --reference-dir data/raw/BUSI \
  --output-dir results/generation \
  --num-samples 64 \
  --top-k 20
```

## Citation

Taha Bouhafa. *Conditional DDPM for Breast Ultrasound Tumor Segmentation (BUSI)*. 2026.

```bibtex
@misc{bouhafa2026conditionalddpm,
  author = {Taha Bouhafa},
  title = {Conditional DDPM for Breast Ultrasound Tumor Segmentation (BUSI)},
  year = {2026}
}
```
