from __future__ import annotations

import torch


class DDIMSampler:
    def __init__(
        self,
        model,
        scheduler,
        num_steps=100,
        eta=0.0,
        capture_timesteps=(750, 500, 250),
    ):
        self.model = model
        self.scheduler = scheduler
        self.num_steps = int(num_steps)
        self.eta = float(eta)
        self.capture_timesteps = set(int(value) for value in capture_timesteps)

    @torch.no_grad()
    def sample(self, condition, shape=None, generator=None, capture=True):
        if shape is None:
            shape = (
                condition.shape[0],
                1,
                condition.shape[-2],
                condition.shape[-1],
            )
        x = torch.randn(
            shape,
            device=condition.device,
            dtype=condition.dtype,
            generator=generator,
        )
        sequence = self.scheduler.ddim_timesteps(self.num_steps)
        captured = {}
        final_probability = x.clamp(0.0, 1.0)
        for current, previous in zip(sequence[:-1], sequence[1:]):
            if capture and current in self.capture_timesteps:
                timesteps = torch.full(
                    (shape[0],), current, device=condition.device, dtype=torch.long
                )
                predicted_noise = self.model(x, condition, timesteps)
                captured[current] = {
                    "x_t": x.detach().clone(),
                    "x0": self.scheduler.predict_x0(
                        x, timesteps, predicted_noise
                    ).detach().clamp(0.0, 1.0).clone(),
                }
            else:
                timesteps = torch.full(
                    (shape[0],), current, device=condition.device, dtype=torch.long
                )
                predicted_noise = self.model(x, condition, timesteps)
            previous_timesteps = torch.full(
                (shape[0],), previous, device=condition.device, dtype=torch.long
            )
            x = self.scheduler.ddim_step(
                x,
                timesteps,
                previous_timesteps,
                predicted_noise,
                eta=self.eta,
                generator=generator,
            )
            final_probability = self.scheduler.predict_x0(
                x, previous_timesteps, predicted_noise
            ).clamp(0.0, 1.0)
            if capture and previous in self.capture_timesteps:
                captured[previous] = {
                    "x_t": x.detach().clone(),
                    "x0": final_probability.detach().clone(),
                }
        return final_probability, captured
