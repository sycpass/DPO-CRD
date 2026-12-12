from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ReturnPanel:
    history: Tensor
    next_returns: Tensor

    def __post_init__(self):
        if self.history.ndim != 3 or min(self.history.shape) < 1:
            raise ValueError("Expected nonempty history of shape [dates, assets, lags]")
        if self.next_returns.shape != self.history.shape[:2]:
            raise ValueError("Expected next_returns of shape [dates, assets]")
        for tensor in (self.history, self.next_returns):
            if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError("Returns must be finite floating point values")


@dataclass(frozen=True)
class Condition:
    features: Tensor
    reference_z: Tensor
    reference: Tensor

    def __getitem__(self, index):
        return Condition(self.features[index], self.reference_z[index], self.reference[index])


@dataclass(frozen=True)
class TrainingInputs:
    condition: Condition
    residual_z: Tensor
    realized: Tensor

    def __len__(self):
        return len(self.realized)


def _location_scale(values):
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, ddof=1, keepdims=True)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


class ResidualScaler(nn.Module):
    def __init__(self, n_assets: int, history_length: int):
        super().__init__()
        self.shape = (n_assets, history_length)
        self.register_buffer("lag_mean", torch.zeros(1, 1, history_length))
        self.register_buffer("lag_std", torch.ones(1, 1, history_length))
        self.register_buffer("reference_mean", torch.zeros(1, n_assets))
        self.register_buffer("reference_std", torch.ones(1, n_assets))
        self.register_buffer("residual_mean", torch.zeros(1, n_assets))
        self.register_buffer("residual_std", torch.ones(1, n_assets))
        self.register_buffer("bound", torch.ones(1, n_assets))
        self.register_buffer("fitted", torch.tensor(False))

    def _history(self, history: Tensor):
        if history.ndim != 3 or history.shape[1:] != self.shape or len(history) == 0:
            raise ValueError(f"Expected nonempty [dates, {self.shape[0]}, {self.shape[1]}] history")
        if not history.is_floating_point() or not torch.isfinite(history).all():
            raise ValueError("History must contain finite floating point returns")
        reference = history.double().mean(dim=-1).to(self.reference_mean)
        return history.to(self.lag_mean), reference

    @torch.no_grad()
    def fit(self, train: ReturnPanel, quantile: float):
        history, reference = self._history(train.history)
        if len(history) < 2:
            raise ValueError("Fitting the scalers requires at least two training dates")
        x = history.cpu().numpy()
        base = reference.cpu().numpy()
        residual = train.next_returns.to(reference).cpu().numpy() - base
        xm, xs = _location_scale(x.reshape(-1, x.shape[-1]))
        bm, bs = _location_scale(base)
        em, es = _location_scale(residual)
        support = np.quantile(np.abs((residual - em) / es), quantile, axis=0)
        for buffer, value in (
            (self.lag_mean, xm), (self.lag_std, xs),
            (self.reference_mean, bm), (self.reference_std, bs),
            (self.residual_mean, em), (self.residual_std, es),
            (self.bound, np.clip(support, 2.5, 8.0)),
        ):
            buffer.copy_(torch.as_tensor(value).reshape_as(buffer))
        self.fitted.fill_(True)

    def forward(self, history: Tensor) -> Condition:
        if not self.fitted.item():
            raise RuntimeError("Fit the training scalers before conditioning")
        history, base = self._history(history)
        x = (history - self.lag_mean) / self.lag_std
        b = (base - self.reference_mean) / self.reference_std
        return Condition(x.clamp(-10, 10).flatten(1), b.clamp(-10, 10), base)

    @torch.no_grad()
    def prepare(self, panel: ReturnPanel) -> TrainingInputs:
        condition = self(panel.history)
        targets = panel.next_returns.detach().to(condition.reference)
        residual = targets - condition.reference
        z = (residual - self.residual_mean) / self.residual_std
        return TrainingInputs(condition, z, targets.cpu().double())

    def reconstruct(self, reference: Tensor, samples: Tensor, scale: float) -> Tensor:
        return reference + scale * (samples * self.residual_std + self.residual_mean)
