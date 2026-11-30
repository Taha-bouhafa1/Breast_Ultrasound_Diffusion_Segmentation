from __future__ import annotations

import numbers

import torch


class _SamplerBase:
    def __init__(
        self,
        model,
        scheduler,
        num_steps=100,
        capture_timesteps=(0.75, 0.5, 0.25),
        clamp_output=False,
        amp=None,
    ):
        self.model = model
        self.scheduler = scheduler
        self.num_steps = int(num_steps)
        self.clamp_output = bool(clamp_output)
        self.amp = amp
        self.capture_timesteps = self._normalize_capture_timesteps(
            capture_timesteps,
            int(scheduler.num_timesteps),
        )

    @staticmethod
    def _normalize_capture_timesteps(values, num_timesteps):
        if values is None:
            return set()
        if isinstance(values, numbers.Real) and not isinstance(values, bool):
            values = (values,)
        normalized = set()
        for value in values:
            is_fraction = (
                isinstance(value, numbers.Real)
                and not isinstance(value, bool)
                and not isinstance(value, int)
                and 0.0 <= float(value) <= 1.0
            )
            if is_fraction:
                timestep = int(round(float(value) * num_timesteps))
            else:
                timestep = int(value)
            normalized.add(max(0, min(num_timesteps, timestep)))
        return normalized

    def _sample_device_dtype(self, condition):
        if condition is not None:
            return condition.device, condition.dtype
        parameters = getattr(self.model, "parameters", None)
        if parameters is not None:
            parameter = next(parameters(), None)
            if parameter is not None:
                return parameter.device, parameter.dtype
        buffers = getattr(self.model, "buffers", None)
        if buffers is not None:
            buffer = next(buffers(), None)
            if buffer is not None:
                return buffer.device, buffer.dtype
        return torch.device("cpu"), torch.float32

    def _amp_enabled(self, device):
        enabled = self.amp if self.amp is not None else device.type == "cuda"
        return bool(enabled) and device.type == "cuda"

    def _predict_noise(self, x, condition, timesteps, amp_enabled=False):
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=bool(amp_enabled),
        ):
            if condition is None:
                try:
                    predicted_noise = self.model(x, None, timesteps)
                except TypeError:
                    try:
                        predicted_noise = self.model(x, timesteps)
                    except TypeError:
                        predicted_noise = self.model(x, x, timesteps)
            else:
                predicted_noise = self.model(x, condition, timesteps)
        return predicted_noise.to(dtype=x.dtype)


class DDPMSampler(_SamplerBase):
    @torch.inference_mode()
    def sample(self, condition, shape=None, generator=None, capture=True, clamp=None):
        if shape is None:
            if condition is None:
                raise ValueError("shape must be provided when condition is None")
            shape = (
                condition.shape[0],
                1,
                condition.shape[-2],
                condition.shape[-1],
            )
        clamp_output = self.clamp_output if clamp is None else bool(clamp)
        device, dtype = self._sample_device_dtype(condition)
        amp_enabled = self._amp_enabled(device)
        x = torch.randn(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        sequence = sorted(
            set(self.scheduler.ddpm_timesteps(self.num_steps)) | self.capture_timesteps,
            reverse=True,
        )
        batch_size = shape[0]
        captured = {}
        final_probability = x

        current = sequence[0]
        timesteps = torch.full(
            (batch_size,),
            current,
            device=device,
            dtype=torch.long,
        )
        predicted_noise = self._predict_noise(
            x,
            condition,
            timesteps,
            amp_enabled,
        )

        for index in range(len(sequence) - 1):
            current = sequence[index]
            previous = sequence[index + 1]
            current_timesteps = torch.full(
                (batch_size,),
                current,
                device=device,
                dtype=torch.long,
            )
            if capture and current in self.capture_timesteps:
                current_x0 = self.scheduler.predict_x0(
                    x,
                    current_timesteps,
                    predicted_noise,
                )
                captured[current] = {
                    "x_t": x.detach().clone(),
                    "x0": current_x0.detach().clone(),
                }

            previous_timesteps = torch.full(
                (batch_size,),
                previous,
                device=device,
                dtype=torch.long,
            )
            x = self.scheduler.ddpm_step(
                x,
                current_timesteps,
                predicted_noise,
                generator=generator,
                previous_timesteps=previous_timesteps,
            )
            
            
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)

            if previous == 0:
                probability = x.clamp(0.0, 1.0)
                if capture and 0 in self.capture_timesteps:
                    captured[0] = {
                        "x_t": x.detach().clone(),
                        "x0": probability.detach().clone(),
                    }
                final_probability = probability
                break

            predicted_noise = self._predict_noise(
                x,
                condition,
                previous_timesteps,
                amp_enabled,
            )
            probability = self.scheduler.predict_x0(
                x,
                previous_timesteps,
                predicted_noise,
            )
            final_probability = probability
            if capture and previous in self.capture_timesteps:
                captured[previous] = {
                    "x_t": x.detach().clone(),
                    "x0": probability.detach().clone(),
                }

        return final_probability, captured


class DDIMSampler(_SamplerBase):
    @torch.inference_mode()
    def sample(self, condition, shape=None, generator=None, capture=True, clamp=None):
        if shape is None:
            if condition is None:
                raise ValueError("shape must be provided when condition is None")
            shape = (
                condition.shape[0],
                1,
                condition.shape[-2],
                condition.shape[-1],
            )
        clamp_output = self.clamp_output if clamp is None else bool(clamp)
        device, dtype = self._sample_device_dtype(condition)
        amp_enabled = self._amp_enabled(device)
        x = torch.randn(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        sequence = sorted(
            set(self.scheduler.ddim_timesteps(self.num_steps)) | self.capture_timesteps,
            reverse=True,
        )
        batch_size = shape[0]
        captured = {}
        final_probability = x

        current = sequence[0]
        timesteps = torch.full(
            (batch_size,),
            current,
            device=device,
            dtype=torch.long,
        )
        predicted_noise = self._predict_noise(
            x,
            condition,
            timesteps,
            amp_enabled,
        )

        for index in range(len(sequence) - 1):
            current = sequence[index]
            previous = sequence[index + 1]
            current_timesteps = torch.full(
                (batch_size,),
                current,
                device=device,
                dtype=torch.long,
            )
            if capture and current in self.capture_timesteps:
                current_x0 = self.scheduler.predict_x0(
                    x,
                    current_timesteps,
                    predicted_noise,
                )
                captured[current] = {
                    "x_t": x.detach().clone(),
                    "x0": current_x0.detach().clone(),
                }

            previous_timesteps = torch.full(
                (batch_size,),
                previous,
                device=device,
                dtype=torch.long,
            )
            x = self.scheduler.ddim_step(
                x,
                current_timesteps,
                previous_timesteps,
                predicted_noise,
                eta=0.0,
                generator=generator,
            )
            
            
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)

            if previous == 0:
                probability = x.clamp(0.0, 1.0)
                if capture and 0 in self.capture_timesteps:
                    captured[0] = {
                        "x_t": x.detach().clone(),
                        "x0": probability.detach().clone(),
                    }
                final_probability = probability
                break

            predicted_noise = self._predict_noise(
                x,
                condition,
                previous_timesteps,
                amp_enabled,
            )
            probability = self.scheduler.predict_x0(
                x,
                previous_timesteps,
                predicted_noise,
            )
            final_probability = probability
            if capture and previous in self.capture_timesteps:
                captured[previous] = {
                    "x_t": x.detach().clone(),
                    "x0": probability.detach().clone(),
                }

        return final_probability, captured
