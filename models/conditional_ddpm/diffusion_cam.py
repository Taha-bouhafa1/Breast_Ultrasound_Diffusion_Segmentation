from __future__ import annotations

import torch
import torch.nn.functional as F


def _capture_activations_gradients(model, target_layer):
    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output.detach()

    def backward_hook(module, grad_input, grad_output):
        if grad_output and grad_output[0] is not None:
            gradients["value"] = grad_output[0].detach()

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)
    return activations, gradients, forward_handle, backward_handle


def _normalize_heatmap(heatmap):
    heatmap = F.relu(heatmap)
    heatmap = F.interpolate(
        heatmap,
        scale_factor=1.0,
        mode="bilinear",
        align_corners=False,
    )
    minimum = heatmap.amin(dim=(2, 3), keepdim=True)
    maximum = heatmap.amax(dim=(2, 3), keepdim=True)
    heatmap = (heatmap - minimum) / (maximum - minimum + 1.0e-8)
    return heatmap.detach()


def compute_tumor_grad_cam(
    model,
    scheduler,
    condition,
    timestep,
    seed=42,
    x_t=None,
    target_mask=None,
):
    
    target_layer = getattr(model, "output_norm", None)
    if target_layer is None:
        raise RuntimeError("Grad-CAM requires a U-Net with an output_norm layer.")

    device = condition.device
    batch_size = condition.shape[0]
    timesteps = torch.full(
        (batch_size,),
        int(timestep),
        device=device,
        dtype=torch.long,
    )

    if x_t is None:
        clean = torch.zeros(
            (batch_size, 1, condition.shape[-2], condition.shape[-1]),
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
        
        
        
        x_t_np = x_t.detach().cpu().numpy()
        x_t = torch.from_numpy(x_t_np).to(
            device=device, dtype=condition.dtype
        ).requires_grad_(True)

    x_t = x_t.detach().requires_grad_(True)
    activations, gradients, forward_handle, backward_handle = _capture_activations_gradients(
        model, target_layer
    )

    previous_training = model.training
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

                if target_mask is not None:
                    target_mask = target_mask.to(device=device, dtype=predicted_x0.dtype)
                    target_mask = target_mask > 0.5
                    if target_mask.any():
                        score = predicted_x0[target_mask].mean()
                    else:
                        score = predicted_x0.mean()
                else:
                    score = predicted_x0.mean()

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
        heatmap = torch.zeros(
            (batch_size, 1, condition.shape[-2], condition.shape[-1]),
            device=device,
            dtype=condition.dtype,
        )
        return _normalize_heatmap(heatmap)

    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    heatmap = (activations["value"] * weights).sum(dim=1, keepdim=True)
    heatmap = F.interpolate(
        heatmap,
        size=(condition.shape[-2], condition.shape[-1]),
        mode="bilinear",
        align_corners=False,
    )
    return _normalize_heatmap(heatmap)


def compute_diffusion_cam(
    model,
    scheduler,
    condition,
    timesteps=None,
    seed=42,
    aggregate="mean",
):
    
    device = condition.device
    batch_size = condition.shape[0]
    h, w = condition.shape[-2], condition.shape[-1]

    if timesteps is None:
        total = int(scheduler.num_timesteps)
        timesteps = [total // 4, total // 2, 3 * total // 4, total - 1]

    condition = condition.to(device=device, dtype=torch.float32).detach()
    condition.requires_grad_(True)

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    x = torch.randn(
        (batch_size, 1, h, w),
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    heatmaps = []
    for timestep in timesteps:
        t = torch.full(
            (batch_size,),
            int(timestep),
            device=device,
            dtype=torch.long,
        )
        predicted_noise = model(x, condition, t)
        predicted_x0 = scheduler.predict_x0(x, t, predicted_noise).clamp(0.0, 1.0)

        score = predicted_x0.mean()
        model.zero_grad(set_to_none=True)
        if condition.grad is not None:
            condition.grad = None
        score.backward(retain_graph=True)

        if condition.grad is not None:
            grad = condition.grad.detach().abs()
            heatmap = F.interpolate(
                grad,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            heatmaps.append(heatmap)

        
        if timestep > 0:
            prev_t = torch.full(
                (batch_size,),
                max(int(timestep) - 1, 0),
                device=device,
                dtype=torch.long,
            )
            x = scheduler.ddim_step(
                x,
                t,
                prev_t,
                predicted_noise,
                eta=0.0,
                generator=generator,
            )

    if not heatmaps:
        return torch.zeros(
            (batch_size, 1, h, w), device=device, dtype=torch.float32
        )

    if aggregate == "max":
        combined = torch.stack(heatmaps, dim=0).max(dim=0)[0]
    else:
        combined = torch.stack(heatmaps, dim=0).mean(dim=0)

    minimum = combined.amin(dim=(2, 3), keepdim=True)
    maximum = combined.amax(dim=(2, 3), keepdim=True)
    combined = (combined - minimum) / (maximum - minimum + 1.0e-8)
    return combined.detach()
