# Breast Ultrasound Conditional DDPM Segmentation

Conditional diffusion model for binary tumor segmentation on BUSI breast ultrasound images. Benign and malignant masks are merged as tumor `1`; normal images are background `0`.

Training was performed on Kaggle GPU infrastructure.

## Architecture

The following diagram illustrates the training and inference pipelines of the conditional diffusion framework.

<p align="center">
  <img
    src="docs/figures/conditional_ddpm_architecture.png"
    alt="Conditional DDPM architecture for breast ultrasound tumor segmentation"
    width="100%"
  />
</p>

During training, Gaussian noise is added to the ground-truth mask at sampled timesteps:

$$
M_t = \sqrt{\bar{\alpha}_t} M_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon,
\quad \epsilon \sim \mathcal{N}(0, I).
$$

The conditional U-Net receives the noisy mask \(M_t\), the ultrasound image \(I\), and a timestep embedding \(t\), then predicts the noise \(\hat{\epsilon}_\theta(M_t, I, t)\). The training objective is:

$$
\mathcal{L}_{MSE} = \mathbb{E}_{t, M_0, \epsilon}
\left[ \|\epsilon - \hat{\epsilon}_\theta(M_t, I, t)\|_2^2 \right].
$$

During inference, reverse diffusion starts from Gaussian noise and is conditioned on the ultrasound image to produce a segmentation probability map. Repeated stochastic predictions are used to estimate pixel-wise uncertainty.

## Experiments

### Main model

- Binary conditional DDPM segmentation with a deterministic 70/15/15 train/validation/test split.
- Multi-mask union policy; ambiguous label overrides disabled.
- Main setting: normal images are evaluation-only negatives.
- Routine validation every 10 epochs with lightweight single-sample Dice/IoU.
- Full uncertainty analysis at epoch 10 and at the final epoch: entropy, variance, mutual information, Grad-CAM, and visualization figures.
- Final evaluation with multiple uncertainty sample counts: `5`, `10`, `20`, `50`.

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

Final evaluation:

```bash
python evaluation/evaluate_final.py --project-root . --data-root .
```

Final evaluation runs only after training completes successfully.

## Citation

Taha Bouhafa. *Conditional DDPM for Breast Ultrasound Tumor Segmentation (BUSI)*. 2026.

```bibtex
@misc{bouhafa2026conditionalddpm,
  author = {Taha Bouhafa},
  title = {Conditional DDPM for Breast Ultrasound Tumor Segmentation (BUSI)},
  year = {2026}
}
```
