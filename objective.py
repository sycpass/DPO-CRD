from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import softplus

from .config import DPOConfig


@torch.no_grad()
def smooth_threshold(losses: Tensor, q: float, tau: float, steps: int = 12) -> Tensor:
    low = losses.min() - 40.0 * tau
    high = losses.max() + 40.0 * tau
    z = torch.quantile(losses, q)
    for _ in range(steps):
        p = torch.sigmoid((losses - z) / tau)
        error = p.mean() - (1.0 - q)
        if error.abs() < 1e-10:
            break
        slope = -(p * (1 - p)).mean() / tau
        if error > 0:
            low = z
        else:
            high = z
        proposal = z - error / slope.clamp_max(-1e-14)
        z = proposal if low < proposal < high else 0.5 * (low + high)
    return z


def task_loss(net: Tensor, config: DPOConfig, threshold: Tensor | None = None) -> Tensor:
    if threshold is None:
        threshold = smooth_threshold(-net, config.q, config.tau)
    excess = softplus((-net - threshold) / config.tau)
    cvar = threshold + config.tau / (1.0 - config.q) * excess.mean()
    return -net.mean() + config.eta * cvar


@dataclass(frozen=True)
class BatchObjective:
    realized: Tensor
    config: DPOConfig
    current: Tensor | None = None
    previous: Tensor | None = None

    def net_returns(self, weights: Tensor) -> Tensor:
        current = weights if self.current is None else weights.index_select(0, self.current)
        gross = (current * self.realized).sum(dim=1)
        if not self.config.cost_bps:
            return gross
        if self.current is None:
            changes = (weights[1:] - weights[:-1]).abs().sum(dim=1)
            turnover = torch.cat((gross.new_zeros(1), 0.5 * changes))
        else:
            if self.previous is None:
                raise ValueError("Turnover requires predecessor indices for shuffled dates")
            previous = weights.index_select(0, self.previous.clamp_min(0))
            changes = 0.5 * (current - previous).abs().sum(dim=1)
            turnover = torch.where(self.previous >= 0, changes, 0.0)
        return gross - self.config.cost_bps / 10000.0 * turnover

    def paired_losses(self, weights: Tensor, threshold: Tensor) -> tuple[Tensor, Tensor]:
        net = self.net_returns(weights)
        return task_loss(net, self.config, threshold), task_loss(net, self.config)
