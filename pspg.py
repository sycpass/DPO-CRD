import torch
from torch import Tensor

from .conditioning import Condition
from .config import DPOConfig
from .mean_cvar import ACTIVE_TOL
from .model import DPOCRD, Decisions


@torch.no_grad()
def solution_vjp(
    scenarios: Tensor,
    weights: Tensor,
    thresholds: Tensor,
    grad_weights: Tensor,
    config: DPOConfig,
) -> Tensor:
    returns, w, z, grad = (
        value.to(dtype=torch.float64) for value in (scenarios, weights, thresholds, grad_weights)
    )
    batch, count, assets = returns.shape
    active = w > ACTIVE_TOL
    empty = ~active.any(dim=1)
    active = active | (empty[:, None] & torch.nn.functional.one_hot(w.argmax(dim=1), assets).bool())
    mask = active.to(returns.dtype)
    losses = -torch.einsum("bmn,bn->bm", returns, w)
    p = torch.sigmoid((losses - z[:, None]) / config.tau)
    d = p * (1 - p)
    c = config.eta / ((1 - config.q) * count)
    factor = c / config.tau
    restricted = returns * mask[:, None, :]
    hessian = factor * torch.bmm(restricted.transpose(1, 2), d[:, :, None] * restricted)
    hessian = hessian + torch.diag_embed((1 - mask) + config.kkt_damping * mask)
    cross = factor * torch.einsum("bmn,bm->bn", restricted, d)

    system = returns.new_zeros(batch, assets + 2, assets + 2)
    system[:, :assets, :assets] = hessian
    system[:, :assets, assets] = cross
    system[:, assets, :assets] = cross
    system[:, assets, assets] = factor * d.sum(dim=1) + config.kkt_damping
    system[:, :assets, assets + 1] = mask
    system[:, assets + 1, :assets] = mask
    rhs = returns.new_zeros(batch, assets + 2, 1)
    rhs[:, :assets, 0] = grad * mask
    transpose = system.transpose(1, 2)
    try:
        adjoint = torch.linalg.solve(transpose, rhs).squeeze(-1)
    except torch.linalg.LinAlgError:
        adjoint = torch.linalg.lstsq(transpose, rhs).solution.squeeze(-1)

    aw = adjoint[:, :assets] * mask
    az = adjoint[:, assets]
    dot = torch.einsum("bmn,bn->bm", returns, aw) + az[:, None]
    sensitivity = (
        (1.0 / count + c * p)[:, :, None] * aw[:, None, :]
        - (factor * d * dot)[:, :, None] * (w * mask)[:, None, :]
    )
    sensitivity = sensitivity * mask[:, None, :]
    sensitivity = torch.where((active.sum(1) == 1)[:, None, None], 0.0, sensitivity)
    if not torch.isfinite(sensitivity).all():
        raise FloatingPointError("Nonfinite scenario adjoint")
    return sensitivity.to(scenarios.dtype)


def pathwise_gradients(
    model: DPOCRD,
    condition: Condition,
    noise: Tensor,
    decisions: Decisions,
    grad_weights: Tensor,
) -> list[Tensor]:
    if grad_weights.shape != decisions.weights.shape or noise.shape != decisions.scenarios.shape:
        raise ValueError("Adjoints and initial noise must match the decision batch")
    model.eval()
    parameters = [p for p in model.denoiser.parameters() if p.requires_grad]
    gradients = [torch.zeros_like(p) for p in parameters]
    size = model.config.date_chunk_size
    for start in range(0, len(noise), size):
        block = slice(start, start + size)
        adjoint = solution_vjp(
            decisions.scenarios[block].to(model.device, torch.float64),
            decisions.weights[block].to(model.device),
            decisions.thresholds[block].to(model.device),
            grad_weights[block].to(model.device),
            model.config,
        ).float().reshape(-1, model.n_assets)
        for chunk, scenarios in model.scenario_chunks(condition[block], noise[block]):
            updates = torch.autograd.grad(scenarios, parameters, grad_outputs=adjoint[chunk])
            for total, update in zip(gradients, updates):
                total.add_(update)
    if not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError("Nonfinite pathwise gradient")
    return gradients
