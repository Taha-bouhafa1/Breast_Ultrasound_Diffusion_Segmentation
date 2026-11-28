# Breast US Conditional DDPM Segmentation

Conditional diffusion model for binary tumor segmentation on BUSI breast ultrasound images. Benign and malignant masks are merged as tumor `1`; normal images are background `0`.

Training was performed on Kaggle GPU infrastructure.

## Experiments

- Binary conditional DDPM segmentation with a deterministic 70/15/15 train/validation/test split.
- Multi-mask union policy; ambiguous label overrides disabled.
- Main setting: normal images are evaluation-only negatives.
- Routine validation every 10 epochs with lightweight single-sample Dice/IoU.
- Full uncertainty analysis at epoch 10 and at the final epoch: entropy, variance, mutual information, Grad-CAM, and visualization figures.
- Final evaluation with multiple uncertainty sample counts: `5`, `10`, `20`, `50`.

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
