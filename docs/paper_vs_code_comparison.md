# D-DDPM Paper vs Implementation Comparison

## 1. Comparison Table

| Aspect | Paper | Implementation | Status |
|---|---|---|---|
| Resolution | 64x64 max | 256x256 | DIFFERS |
| Split ratio | 90:5:5 | 70:15:15 | DIFFERS |
| Timesteps | 2000 | DDIM 100 (validation) | DIFFERS |
| Batch size | 4 | 4 | MATCH |
| Learning rate | 2.5e-5 | 2.5e-5 | MATCH |
| Epochs | 100 | 100 | MATCH |
| Optimizer | Adam | Adam | MATCH |
| Noise schedule | linear | linear | MATCH |
| RSU depths | L=7 at each level | (7,6,5,4,3) by level | DIFFERS |
| Attention | single head | head=1 at res=64 only | PARTIAL |
| Sampling K | K=10 optimal | k=10 validation | MATCH |
| Loss | MSE noise prediction | MSE | MATCH |
| Conditioning | image concat as condition channel | condition concat | MATCH |

## 2. Reproduced Correctly
- Batch size, learning rate, epochs, optimizer, noise schedule, loss (MSE), conditioning channel, sampling K.

## 3. Differs
- Resolution (64 vs 256), split ratio (90:5:5 vs 70:15:15), timesteps (2000 vs 100-step DDIM), RSU depths (uniform 7 vs tapered), attention coverage.

## 4. Missing Components
- Diffusion-CAM (referenced in visualization, never computed) — `models/conditional_ddpm/diffusion_cam.py` exists but not integrated into `utils/visualization.py`.
- U-Net, Attention U-Net, TransUNet comparison models — directories exist but empty.
- Mode 2 joint image-mask generation not integrated with training.

## 5. Confirmed Bugs
- Intermediate diffusion states clamped to [0,1] in `diffusion/sampler.py` (lines 145-146, 187-188, 257-258, 300-301) — correctness.
- Grad-CAM target self-referential: `models/conditional_ddpm/diffusion_cam.py:69` uses `predicted_x0` as target.
- Sequential per-image sampling in `sample_masks`: `training/train_conditional_ddpm.py:177-209` loops per image.
- Validation at epoch 10 takes ~75 minutes.

## 6. Prioritized Action Plan
- Priority 1 (correctness): remove intermediate clamping in sampler; fix Grad-CAM target to use ground-truth/lesion mask.
- Priority 2 (performance): batch validation sampling in `sample_masks`.
- Priority 3 (missing): implement Diffusion-CAM integration, comparison models, Mode 2 joint generation.
- Do NOT change without approval: architecture, optimizer, loss, diffusion schedule, data split.
