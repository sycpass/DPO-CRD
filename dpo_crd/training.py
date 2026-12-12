from copy import deepcopy
from math import isfinite

import numpy as np
import torch
from torch.utils.data import DataLoader

from .conditioning import ReturnPanel, TrainingInputs
from .model import DPOCRD
from .objective import BatchObjective, smooth_threshold, task_loss
from .pspg import pathwise_gradients
from .tgu import TaskGuidedUpdate


def _noise(dates: int, model: DPOCRD, seed: int):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (dates, model.config.decision_samples, model.n_assets)
    return torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)


@torch.no_grad()
def _validation_mse(model: DPOCRD, inputs: TrainingInputs, seed: int) -> float:
    model.eval()
    generator = torch.Generator(device=model.device).manual_seed(seed)
    total = 0.0
    for start in range(0, len(inputs), 256):
        block = slice(start, start + 256)
        clean = inputs.residual_z[block]
        errors = model.schedule.denoising_errors(
            model.denoiser, inputs.condition[block], clean, generator
        )
        total += float(errors.square().sum())
    return total / inputs.residual_z.numel()


def pretrain(
    model: DPOCRD, train: ReturnPanel, validation: ReturnPanel, *, seed: int
) -> DPOCRD:
    cfg = model.config
    model.scaler.fit(train, cfg.clip_quantile)
    model.outer_threshold.zero_()
    inputs = model.scaler.prepare(train)
    valid = model.scaler.prepare(validation)
    optimizer = torch.optim.AdamW(
        model.denoiser.parameters(), lr=cfg.pretrain_lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )
    order = torch.Generator(device="cpu").manual_seed(seed + 100)
    batches = DataLoader(
        range(len(inputs)), batch_size=cfg.pretrain_batch_size, shuffle=True, generator=order
    )
    best_value = float("inf")
    best_state = None
    best_epoch = last_check = stale = 0
    for epoch in range(1, cfg.pretrain_epochs + 1):
        model.train()
        for batch in batches:
            ids = batch.to(model.device)
            loss = model.denoising_loss(inputs.condition[ids], inputs.residual_z[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.denoiser.parameters(), cfg.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()

        value = _validation_mse(model, valid, seed + 115000)
        if not isfinite(value):
            raise FloatingPointError("Nonfinite validation denoising loss")
        if value < best_value:
            best_value = value
            best_epoch = epoch
            best_state = deepcopy(model.denoiser.state_dict())
        if epoch == 1 or epoch % cfg.pretrain_check_every == 0 or epoch == cfg.pretrain_epochs:
            scheduler.step(value)
            stale = 0 if best_epoch > last_check else stale + 1
            last_check = epoch
            if stale >= cfg.pretrain_patience:
                break

    model.denoiser.load_state_dict(best_state)
    model.zero_grad(set_to_none=True)
    return model.eval()


def _batch_objective(inputs, current, config):
    if not config.cost_bps:
        return current, BatchObjective(inputs.realized[current], config)
    prior = current[current > 0] - 1
    dates = torch.unique(torch.cat((current, prior)), sorted=True)
    positions = torch.searchsorted(dates, current)
    previous = torch.where(current > 0, torch.searchsorted(dates, current - 1), -1)
    return dates, BatchObjective(inputs.realized[current], config, positions, previous)


def _decision_step(model, inputs, update, current, warm, seed, iteration):
    cfg = model.config
    dates, objective = _batch_objective(inputs, current, cfg)
    condition = inputs.condition[dates.to(model.device)]
    noise = _noise(len(dates), model, seed + 300000 + iteration + 1)

    def evaluate(initial):
        return model.decide(condition, noise, initial)

    decisions = evaluate(warm[dates])
    update.update_threshold(objective.net_returns(decisions.weights))
    weights = decisions.weights.detach().requires_grad_(True)
    net = objective.net_returns(weights)
    phi = task_loss(net, cfg, update.threshold.detach())
    grad_weights = torch.autograd.grad(phi, weights)[0]
    task = pathwise_gradients(model, condition, noise, decisions, grad_weights)
    if cfg.gamma < 1.0:
        generator = torch.Generator(device=model.device).manual_seed(seed + 600000 + iteration)
        ids = current.to(model.device)
        loss = model.denoising_loss(inputs.condition[ids], inputs.residual_z[ids], generator)
        denoising = list(torch.autograd.grad(loss, update.parameters))
    else:
        denoising = [torch.zeros_like(g) for g in task]
    selected = update.step(task, denoising, objective, decisions, evaluate)
    warm[dates] = selected.weights


@torch.no_grad()
def _initial_threshold(model, inputs, seed):
    cfg = model.config
    count = len(inputs)
    if cfg.cost_bps:
        indices = torch.arange(count)
    else:
        indices = torch.from_numpy(np.linspace(0, count - 1, min(128, count), dtype=np.int64))
    condition = inputs.condition[indices.to(model.device)]
    noise = _noise(len(indices), model, seed + 930000)
    weights = model.decide(condition, noise).weights
    net = BatchObjective(inputs.realized[indices], cfg).net_returns(weights)
    return smooth_threshold(-net, cfg.q, cfg.tau, steps=40)


def fine_tune(
    model: DPOCRD, train: ReturnPanel, validation: ReturnPanel, *, seed: int
) -> DPOCRD:
    model.eval()
    cfg = model.config
    inputs = model.scaler.prepare(train)
    valid = model.scaler.prepare(validation)
    initial = _initial_threshold(model, inputs, seed)
    update = TaskGuidedUpdate(model.denoiser.parameters(), initial, cfg)
    warm = torch.full((len(inputs), model.n_assets), 1 / model.n_assets, dtype=torch.float64)
    validation_noise = _noise(len(valid), model, seed + 910001)
    validation_objective = BatchObjective(valid.realized, cfg)

    def validate(previous):
        weights = model.decide(valid.condition, validation_noise, previous).weights
        value = float(task_loss(validation_objective.net_returns(weights), cfg))
        if not isfinite(value):
            raise FloatingPointError("Nonfinite validation task loss")
        return value, weights

    best_value, validation_warm = validate(None)
    best_state = deepcopy(model.denoiser.state_dict())
    best_threshold = initial.clone()
    order = np.random.default_rng(seed + 200000)
    stale = iteration = 0
    for epoch in range(1, cfg.decision_epochs + 1):
        update.set_epoch(epoch)
        permutation = torch.from_numpy(order.permutation(len(inputs)))
        for batch in permutation.split(cfg.decision_batch_size):
            current = batch.sort().values
            _decision_step(model, inputs, update, current, warm, seed, iteration)
            iteration += 1

        if epoch % cfg.validate_every and epoch != cfg.decision_epochs:
            continue
        value, validation_warm = validate(validation_warm)
        if value < best_value - cfg.min_improvement:
            best_value = value
            best_state = deepcopy(model.denoiser.state_dict())
            best_threshold = update.threshold.detach().clone()
            stale = 0
        elif epoch >= cfg.min_epochs:
            stale += 1
        if epoch >= cfg.min_epochs and stale >= cfg.patience:
            break

    model.denoiser.load_state_dict(best_state)
    model.outer_threshold.copy_(best_threshold)
    model.zero_grad(set_to_none=True)
    return model.eval()
