from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_tumor_grad_cam(
    model,
    scheduler,
    condition,
    timestep,
    seed=42,
    x_t=None,
):
    target_layer = getattr(model, "output_norm", None)
    if target_layer is None:
        raise RuntimeError("Grad-CAM requires a U-Net with an output_norm layer.")

    device = condition.device
    timesteps = torch.full(
        (condition.shape[0],),
        int(timestep),
        device=device,
        dtype=torch.long,
    )
    if x_t is None:
        clean = torch.zeros(
            (condition.shape[0], 1, condition.shape[-2], condition.shape[-1]),
            device=device,
            dtype=condition.dtype,
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        noise = torch.randn(
            clean.shape,
            generator=generator,
            device=device,
            dtype=clean.dtype,
        )
        x_t = scheduler.q_sample(clean, timesteps, noise)
    else:
        x_t = x_t.to(device=device, dtype=condition.dtype).detach()

    x_t = x_t.detach().requires_grad_(True)
    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output.detach()

    def backward_hook(module, grad_input, grad_output):
        if grad_output and grad_output[0] is not None:
            gradients["value"] = grad_output[0].detach()

    previous_training = model.training
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.eval()
        with torch.enable_grad():
            with torch.autocast(device_type=device.type, enabled=False):
                predicted_noise = model(x_t, condition.detach(), timesteps)
                predicted_x0 = scheduler.predict_x0(
                    x_t,
                    timesteps,
                    predicted_noise,
                ).clamp(0.0, 1.0)
                target_mask = predicted_x0.detach() > 0.5
                if not target_mask.any():
                    raise RuntimeError("No predicted tumor region; Grad-CAM skipped.")
                score = predicted_x0[target_mask].mean()
                model.zero_grad(set_to_none=True)
                if x_t.grad is not None:
                    x_t.grad = None
                score.backward()
    finally:
        if previous_training:
            model.train()
        forward_handle.remove()
        backward_handle.remove()

    if "value" not in activations or "value" not in gradients:
        raise RuntimeError("Grad-CAM hooks did not capture feature maps and gradients.")

    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    heatmap = (activations["value"] * weights).sum(dim=1, keepdim=True)
    heatmap = F.relu(heatmap)
    heatmap = F.interpolate(
        heatmap,
        size=(condition.shape[-2], condition.shape[-1]),
        mode="bilinear",
        align_corners=False,
    )
    minimum = heatmap.amin(dim=(2, 3), keepdim=True)
    maximum = heatmap.amax(dim=(2, 3), keepdim=True)
    heatmap = (heatmap - minimum) / (maximum - minimum + 1.0e-8)
    return heatmap.detach()
