from collections.abc import Callable
from copy import deepcopy

import torch
from torch import Tensor, nn

from .config import DPOConfig
from .model import Decisions
from .objective import BatchObjective, task_loss


def _norm(vectors: list[Tensor]) -> Tensor:
    return torch.sqrt(sum(vector.double().square().sum() for vector in vectors))


def mix_gradients(task: list[Tensor], denoising: list[Tensor], gamma: float):
    task_norm = float(_norm(task))
    diff_norm = float(_norm(denoising))
    if task_norm <= 1e-14:
        return None
    if gamma >= 1.0 or diff_norm <= 1e-14:
        return [g.clone() for g in task]
    ratio = diff_norm / task_norm
    return [gamma * ratio * t + (1 - gamma) * d for t, d in zip(task, denoising)]


def project_task_descent(displacement: list[Tensor], task: list[Tensor], margin: float):
    dot = sum((delta.double() * g.double()).sum() for delta, g in zip(displacement, task))
    squared_norm = sum(g.double().square().sum() for g in task)
    target = margin * squared_norm.sqrt() * _norm(displacement)
    if squared_norm > 1e-28 and dot > -target:
        coefficient = ((dot + target) / squared_norm).to(task[0])
        return [delta - coefficient * g for delta, g in zip(displacement, task)]
    return displacement


class TaskGuidedUpdate:
    def __init__(self, parameters, initial_threshold: Tensor, config: DPOConfig):
        self.parameters = [p for p in parameters if p.requires_grad]
        self.config = config
        self.threshold = nn.Parameter(initial_threshold.detach().clone())
        self.optimizer = torch.optim.Adam(self.parameters, lr=config.decision_lr)
        self.threshold_optimizer = torch.optim.Adam([self.threshold], lr=config.threshold_lr)

    def set_epoch(self, epoch: int):
        factor = min(1.0, epoch / max(1, self.config.warmup_epochs))
        for group in self.optimizer.param_groups:
            group["lr"] = max(1e-8, self.config.decision_lr * factor)

    def update_threshold(self, net: Tensor):
        previous = self.threshold.detach().clone()
        state = deepcopy(self.threshold_optimizer.state_dict())
        before = task_loss(net.detach(), self.config, self.threshold)
        self.threshold_optimizer.zero_grad(set_to_none=True)
        self.threshold.grad = torch.autograd.grad(before, self.threshold)[0]
        self.threshold_optimizer.step()
        with torch.no_grad():
            delta = self.threshold - previous
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
                self.threshold.copy_(previous + scale * delta)
                value = task_loss(net, self.config, self.threshold)
                if torch.isfinite(value) and value <= before + 1e-14:
                    return
            self.threshold.copy_(previous)
            self.threshold_optimizer.load_state_dict(state)

    @torch.no_grad()
    def step(
        self,
        task: list[Tensor],
        denoising: list[Tensor],
        objective: BatchObjective,
        current: Decisions,
        evaluate: Callable[[Tensor], Decisions],
    ) -> Decisions:
        cfg = self.config
        mixed = mix_gradients(task, denoising, cfg.gamma)
        if mixed is None:
            return current
        before_phi, before_task = objective.paired_losses(current.weights, self.threshold)
        old = [p.detach().clone() for p in self.parameters]
        state = deepcopy(self.optimizer.state_dict())
        accepted = False
        try:
            self.optimizer.zero_grad(set_to_none=True)
            for p, gradient in zip(self.parameters, mixed):
                p.grad = gradient
            nn.utils.clip_grad_norm_(self.parameters, cfg.grad_clip, error_if_nonfinite=True)
            self.optimizer.step()
            displacement = [p - saved for p, saved in zip(self.parameters, old)]
            direction = project_task_descent(displacement, task, cfg.projection_margin)
            trial = current
            for attempt in range(cfg.max_backtracks + 1):
                scale = cfg.contraction ** attempt
                for p, saved, delta in zip(self.parameters, old, direction):
                    p.copy_(saved + scale * delta)
                trial = evaluate(trial.weights)
                phi, loss = objective.paired_losses(trial.weights, self.threshold)
                if (
                    torch.isfinite(phi) and torch.isfinite(loss)
                    and phi < before_phi - cfg.min_gain
                    and loss < before_task - cfg.min_gain
                ):
                    accepted = True
                    return trial
            return current
        finally:
            if not accepted:
                for p, saved in zip(self.parameters, old):
                    p.copy_(saved)
                self.optimizer.load_state_dict(state)
            self.optimizer.zero_grad(set_to_none=True)
