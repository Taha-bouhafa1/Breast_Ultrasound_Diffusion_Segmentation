from __future__ import annotations

import torch


class NoiseScheduler:
    def __init__(
        self,
        num_timesteps=1000,
        schedule="linear",
        beta_start=1.0e-4,
        beta_end=2.0e-2,
    ):
        if schedule != "linear":
            raise ValueError("Only linear diffusion schedule is implemented")
        self.num_timesteps = int(num_timesteps)
        self.schedule = schedule

        betas = torch.linspace(
            float(beta_start),
            float(beta_end),
            self.num_timesteps + 1,
        )
        betas[0] = 0.0
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=alphas.dtype), alphas_cumprod[:-1]]
        )

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        posterior_variance = (
            betas
            * (1.0 - alphas_cumprod_prev)
            / (1.0 - alphas_cumprod).clamp_min(1.0e-12)
        )
        posterior_variance[0] = 0.0
        self.posterior_variance = posterior_variance

    def _extract(self, values, timesteps, reference):
        return values.to(reference.device)[timesteps].reshape(
            -1, *([1] * (reference.dim() - 1))
        )

    def sample_timesteps(self, batch_size, device, generator=None):
        return torch.randint(
            1,
            self.num_timesteps + 1,
            (int(batch_size),),
            device=device,
            generator=generator,
        )

    def q_sample(self, x_start, timesteps, noise=None, generator=None):
        if noise is None:
            noise = torch.randn(
                x_start.shape,
                device=x_start.device,
                dtype=x_start.dtype,
                generator=generator,
            )
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, timesteps, x_start)
        sqrt_one_minus_alpha = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_start
        )
        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    def predict_x0(self, x_t, timesteps, predicted_noise):
        sqrt_recip_alpha = self._extract(
            self.sqrt_recip_alphas_cumprod, timesteps, x_t
        )
        sqrt_one_minus_alpha = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_t
        )
        return sqrt_recip_alpha * (x_t - sqrt_one_minus_alpha * predicted_noise)

    def ddim_step(
        self,
        x_t,
        timesteps,
        prev_timesteps,
        predicted_noise,
        eta=0.0,
        generator=None,
    ):
        alpha_t = self._extract(self.alphas_cumprod, timesteps, x_t)
        alpha_prev = self._extract(self.alphas_cumprod, prev_timesteps, x_t)
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)

        predicted_x0 = (x_t - sqrt_one_minus_alpha_t * predicted_noise) / sqrt_alpha_t

        if eta > 0.0:
            sigma = (
                eta
                * torch.sqrt((1.0 - alpha_prev) / (1.0 - alpha_t).clamp_min(1.0e-12))
                * torch.sqrt(
                    (1.0 - alpha_t / alpha_prev.clamp_min(1.0e-12)).clamp_min(0.0)
                )
            )
            noise = torch.randn(
                x_t.shape,
                device=x_t.device,
                dtype=x_t.dtype,
                generator=generator,
            )
        else:
            sigma = torch.zeros_like(alpha_prev)
            noise = torch.zeros_like(x_t)

        coefficient = torch.sqrt(
            (1.0 - alpha_prev - sigma.pow(2)).clamp_min(0.0)
        )
        return (
            torch.sqrt(alpha_prev) * predicted_x0
            + coefficient * predicted_noise
            + sigma * noise
        )

    def ddim_timesteps(self, num_steps=100):
        num_steps = int(num_steps)
        if num_steps < 1 or num_steps > self.num_timesteps:
            raise ValueError("num_steps must be between 1 and num_timesteps")
        step_ratio = max(1, self.num_timesteps // num_steps)
        timesteps = list(range(self.num_timesteps, -1, -step_ratio))
        if timesteps[-1] != 0:
            timesteps.append(0)
        return sorted(set(timesteps), reverse=True)
