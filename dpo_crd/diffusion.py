import math

import torch
from torch import Tensor, nn

from .conditioning import Condition


def sinusoidal_time_embedding(timesteps: Tensor, dim: int) -> Tensor:
    half = dim // 2
    if half == 0:
        return timesteps.float().unsqueeze(1)
    indices = torch.arange(half, device=timesteps.device, dtype=torch.float32)
    frequencies = torch.exp(-math.log(10000.0) * indices / max(half - 1, 1))
    angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=1)
    return embedding


class ConditionalResidualDenoiser(nn.Module):
    def __init__(self, x_dim: int, y_dim: int, hidden_dim: int, time_dim: int, dropout: float):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.condition_encoder = nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
        )
        self.noise_predictor = nn.Sequential(
            nn.Linear(hidden_dim + y_dim + time_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, y_dim),
        )

    def encode(self, features: Tensor, reference_z: Tensor) -> Tensor:
        return self.condition_encoder(torch.cat([features, reference_z], dim=1))

    def predict_noise(self, encoded: Tensor, noisy: Tensor, timesteps: Tensor) -> Tensor:
        embedding = sinusoidal_time_embedding(timesteps, self.time_dim).to(noisy)
        return self.noise_predictor(torch.cat([encoded, noisy, embedding], dim=1))

    def forward(self, residual_noisy, timesteps, x_features, base_mean_condition):
        encoded = self.encode(x_features, base_mean_condition)
        return self.predict_noise(encoded, residual_noisy, timesteps)


class DiffusionSchedule(nn.Module):
    def __init__(self, diffusion_steps: int, sampling_steps: int):
        super().__init__()
        self.timesteps = diffusion_steps
        scale = 1000.0 / diffusion_steps
        start = min(max(1e-4 * scale, 1e-8), 0.999)
        end = min(max(2e-2 * scale, start + 1e-8), 0.999)
        betas = torch.linspace(start, end, diffusion_steps, dtype=torch.float32)
        alpha_bars = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("alpha_bars", alpha_bars)
        grid = torch.linspace(diffusion_steps - 1, 0, sampling_steps)
        self.grid = tuple(grid.round().long().tolist())

    def q_sample(self, clean: Tensor, timesteps: Tensor, noise: Tensor) -> Tensor:
        a = self.alpha_bars[timesteps].unsqueeze(1).to(clean)
        return a.sqrt() * clean + (1.0 - a).sqrt() * noise

    def denoising_errors(self, model, condition: Condition, clean: Tensor, generator=None):
        t = torch.randint(self.timesteps, (len(clean),), device=clean.device, generator=generator)
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        noisy = self.q_sample(clean, t, noise)
        prediction = model(noisy, t, condition.features, condition.reference_z)
        return prediction - noise

    def ddim_from_noise(self, model, condition: Condition, initial_noise: Tensor, bound: Tensor):
        if model.training:
            raise ValueError("DDIM requires evaluation mode with dropout disabled")
        encoded = model.encode(condition.features, condition.reference_z)
        state = initial_noise
        for index, step in enumerate(self.grid):
            t = torch.full((len(state),), step, device=state.device, dtype=torch.long)
            epsilon = model.predict_noise(encoded, state, t)
            alpha = self.alpha_bars[step].to(state)
            signal = alpha.sqrt()
            sigma = (1.0 - alpha).sqrt()
            clean = (state - sigma * epsilon) / signal.clamp_min(1e-6)
            clean = torch.maximum(torch.minimum(clean, bound), -bound)
            epsilon = (state - signal * clean) / sigma.clamp_min(1e-8)
            if index + 1 == len(self.grid):
                return clean
            previous = self.alpha_bars[self.grid[index + 1]].to(state)
            state = previous.sqrt() * clean + (1.0 - previous).sqrt() * epsilon
