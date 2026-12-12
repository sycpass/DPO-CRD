from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .conditioning import Condition, ResidualScaler
from .config import DPOConfig
from .diffusion import ConditionalResidualDenoiser, DiffusionSchedule
from .mean_cvar import solve_mean_cvar


@dataclass(frozen=True)
class Decisions:
    scenarios: Tensor
    weights: Tensor
    thresholds: Tensor


class DPOCRD(nn.Module):
    def __init__(self, n_assets: int, config: DPOConfig = DPOConfig()):
        super().__init__()
        if type(n_assets) is not int or n_assets < 1:
            raise ValueError("n_assets must be a positive integer")
        self.n_assets = n_assets
        self.config = config
        self.scaler = ResidualScaler(n_assets, config.history_length)
        self.denoiser = ConditionalResidualDenoiser(
            n_assets * config.history_length, n_assets, config.hidden_dim,
            config.time_dim, config.dropout,
        )
        self.schedule = DiffusionSchedule(config.diffusion_steps, config.sampling_steps)
        self.register_buffer("outer_threshold", torch.zeros((), dtype=torch.float64))

    @property
    def device(self):
        return self.scaler.bound.device

    def denoising_loss(self, condition: Condition, residual_z: Tensor, generator=None):
        errors = self.schedule.denoising_errors(self.denoiser, condition, residual_z, generator)
        return errors.square().mean()

    def scenario_chunks(self, condition: Condition, noise: Tensor):
        dates = len(condition.reference)
        if noise.ndim != 3 or noise.shape[0] != dates or noise.shape[2] != self.n_assets:
            raise ValueError("Expected noise of shape [dates, scenarios, assets]")
        if noise.shape[1] == 0 or not noise.is_floating_point() or not torch.isfinite(noise).all():
            raise ValueError("Supply finite floating point noise for at least one scenario")
        count = noise.shape[1]
        flat = noise.reshape(-1, self.n_assets)
        size = self.config.scenario_chunk_size
        for start in range(0, len(flat), size):
            stop = min(start + size, len(flat))
            ids = torch.arange(start, stop, device=self.device) // count
            rows = condition[ids]
            samples = self.schedule.ddim_from_noise(
                self.denoiser, rows, flat[start:stop].to(rows.reference), self.scaler.bound
            )
            yield slice(start, stop), self.scaler.reconstruct(
                rows.reference, samples, self.config.residual_scale
            )

    def scenarios(self, condition: Condition, noise: Tensor) -> Tensor:
        parts = [values for _, values in self.scenario_chunks(condition, noise)]
        return torch.cat(parts).reshape(noise.shape)

    def forward(self, history: Tensor, initial_noise: Tensor) -> Tensor:
        return self.scenarios(self.scaler(history), initial_noise)

    @torch.no_grad()
    def decide(self, condition: Condition, noise: Tensor, initial_weights=None) -> Decisions:
        if len(noise) != len(condition.reference):
            raise ValueError("Noise and history must have the same date count")
        size = self.config.date_chunk_size
        scenarios, weights, thresholds = [], [], []
        for start in range(0, len(noise), size):
            block = slice(start, start + size)
            draws = self.scenarios(condition[block], noise[block]).cpu()
            warm = None if initial_weights is None else initial_weights[block]
            w, z = solve_mean_cvar(draws, self.config, warm)
            scenarios.append(draws)
            weights.append(w)
            thresholds.append(z)
        return Decisions(torch.cat(scenarios), torch.cat(weights), torch.cat(thresholds))

    @torch.no_grad()
    def allocate(self, history: Tensor, initial_noise: Tensor | None = None) -> Tensor:
        condition = self.scaler(history)
        if initial_noise is None:
            initial_noise = torch.randn(len(history), self.config.inference_samples, self.n_assets)
        return self.decide(condition, initial_noise).weights
