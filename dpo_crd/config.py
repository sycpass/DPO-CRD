from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class DPOConfig:
    history_length: int = 60
    hidden_dim: int = 64
    time_dim: int = 32
    dropout: float = 0.1
    diffusion_steps: int = 100
    sampling_steps: int = 50
    clip_quantile: float = 0.95
    residual_scale: float = 0.5

    eta: float = 0.2
    q: float = 0.5
    tau: float = 0.001
    cost_bps: float = 0.0
    solver_iterations: int = 300
    solver_tolerance: float = 1e-7
    kkt_damping: float = 1e-8

    pretrain_epochs: int = 800
    pretrain_batch_size: int = 32
    pretrain_lr: float = 1e-3
    weight_decay: float = 1e-4
    pretrain_check_every: int = 10
    pretrain_patience: int = 8

    decision_epochs: int = 50
    decision_batch_size: int = 64
    decision_lr: float = 5e-5
    threshold_lr: float = 1e-4
    warmup_epochs: int = 2
    min_epochs: int = 5
    validate_every: int = 2
    patience: int = 5
    min_improvement: float = 1e-8
    gamma: float = 0.9
    grad_clip: float = 1.0
    projection_margin: float = 0.01
    contraction: float = 0.5
    max_backtracks: int = 3
    min_gain: float = 1e-10

    decision_samples: int = 128
    inference_samples: int = 512
    scenario_chunk_size: int = 2048
    date_chunk_size: int = 64

    def __post_init__(self):
        for name, value in vars(self).items():
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
            if self.__annotations__[name] is int:
                minimum = 0 if name in {"max_backtracks", "warmup_epochs", "min_epochs"} else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{name} must be an integer >= {minimum}")
        if not 2 <= self.sampling_steps <= self.diffusion_steps:
            raise ValueError("Require 2 <= sampling_steps <= diffusion_steps")
        if not 0 <= self.dropout < 1 or not 0 < self.clip_quantile < 1:
            raise ValueError("Invalid dropout or clipping quantile")
        if not 0 < self.q < 1 or min(self.eta, self.tau, self.solver_tolerance) <= 0:
            raise ValueError("Invalid Mean-CVaR settings")
        if min(self.cost_bps, self.kkt_damping, self.weight_decay, self.min_improvement) < 0:
            raise ValueError("Costs, damping, decay and validation margin must be nonnegative")
        if min(self.pretrain_lr, self.decision_lr, self.threshold_lr, self.grad_clip) <= 0:
            raise ValueError("Learning rates and gradient bound must be positive")
        if not 0.5 <= self.gamma <= 1 or not 0 < self.contraction < 1:
            raise ValueError("Invalid gradient mixing or backtracking factor")
        if min(self.residual_scale, self.projection_margin, self.min_gain) <= 0:
            raise ValueError("Residual scale and update margins must be positive")
