from __future__ import annotations

import torch


class NoiseScheduler:
    def __init__(
        self,
        num_timesteps=2000,
        schedule="linear",
        beta_start=1.0e-4,
        beta_end=2.0e-2,
    ):
        if schedule != "linear":
            raise ValueError("Only linear diffusion schedule is implemented")
        self.num_timesteps = int(num_timesteps)
        self.schedule = schedule

        betas = torch.cat(
            [
                torch.zeros(1),
                torch.linspace(
                    float(beta_start),
                    float(beta_end),
                    self.num_timesteps,
                ),
            ]
        )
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
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        posterior_variance = (
            betas
            * (1.0 - alphas_cumprod_prev)
            / (1.0 - alphas_cumprod).clamp_min(1.0e-12)
        )
        posterior_variance[0] = 0.0
        self.posterior_variance = posterior_variance

    def _extract(self, values, timesteps, reference):
        return values.to(
            device=reference.device,
            dtype=reference.dtype,
        )[timesteps].reshape(-1, *([1] * (reference.dim() - 1)))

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

    def ddpm_step(
        self,
        x_t,
        timesteps,
        predicted_noise,
        posterior_variance=None,
        generator=None,
        eta=None,
        noise=None,
        previous_timesteps=None,
    ):
        timesteps = torch.as_tensor(
            timesteps,
            device=x_t.device,
            dtype=torch.long,
        )
        if previous_timesteps is None:
            previous_timesteps = timesteps - 1
        else:
            previous_timesteps = torch.as_tensor(
                previous_timesteps,
                device=x_t.device,
                dtype=torch.long,
            )
        if previous_timesteps.ndim == 0:
            previous_timesteps = previous_timesteps.expand(timesteps.shape)
        previous_timesteps = torch.minimum(previous_timesteps, timesteps).clamp_min(0)
        alpha_t = self._extract(self.alphas_cumprod, timesteps, x_t)
        alpha_prev = self._extract(self.alphas_cumprod, previous_timesteps, x_t)
        predicted_x0 = self.predict_x0(x_t, timesteps, predicted_noise)
        beta_t = (1.0 - alpha_t / alpha_prev.clamp_min(1.0e-12)).clamp_min(0.0)
        denominator = (1.0 - alpha_t).clamp_min(1.0e-12)
        mean = torch.sqrt(alpha_prev) * beta_t / denominator * predicted_x0
        mean = mean + torch.sqrt(alpha_t) * (1.0 - alpha_prev) / denominator * x_t
        variance = (beta_t * (1.0 - alpha_prev) / denominator).clamp_min(0.0)
        if noise is None:
            noise = torch.randn(
                x_t.shape,
                device=x_t.device,
                dtype=x_t.dtype,
                generator=generator,
            )
        sigma = torch.sqrt(variance.to(dtype=x_t.dtype))
        if eta is not None:
            sigma = sigma * float(eta)
        return mean + sigma * noise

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

    def ddpm_timesteps(self, num_steps=None):
        if num_steps is None:
            num_steps = self.num_timesteps
        num_steps = int(num_steps)
        if num_steps < 1 or num_steps > self.num_timesteps:
            raise ValueError("num_steps must be between 1 and num_timesteps")
        step_ratio = max(1, self.num_timesteps // num_steps)
        timesteps = list(range(self.num_timesteps, -1, -step_ratio))
        if timesteps[-1] != 0:
            timesteps.append(0)
        return sorted(set(timesteps), reverse=True)

    def ddim_timesteps(self, num_steps=100):
        return self.ddpm_timesteps(num_steps)
