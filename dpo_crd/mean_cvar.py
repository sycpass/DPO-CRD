import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from torch import Tensor

from .config import DPOConfig


ACTIVE_TOL = 1e-5


def _threshold(loss, q, tau, initial=None):
    lo, hi = float(loss.min() - 40 * tau), float(loss.max() + 40 * tau)
    z = float(np.quantile(loss, q) if initial is None else np.clip(initial, lo, hi))
    for _ in range(60):
        p = expit((loss - z) / tau)
        error = float(p.mean() - (1 - q))
        if abs(error) < 1e-13:
            break
        if error > 0:
            lo = z
        else:
            hi = z
        derivative = -float(np.mean(p * (1 - p))) / tau
        proposal = z - error / derivative if derivative < -1e-16 else np.nan
        z = proposal if np.isfinite(proposal) and lo < proposal < hi else 0.5 * (lo + hi)
    return z


def _joint_value_gradient(x, returns, eta, q, tau):
    weights, z = x[:-1], x[-1]
    logits = (-returns @ weights - z) / tau
    p = expit(logits)
    c = eta / ((1 - q) * len(returns))
    mean = returns.mean(axis=0)
    value = -mean @ weights + eta * z + c * tau * np.logaddexp(0.0, logits).sum()
    gradient = np.r_[-mean - c * (p @ returns), eta - c * p.sum()]
    return float(value), gradient


def _stationarity(returns, weights, z, eta, q, tau):
    _, gradient = _joint_value_gradient(np.r_[weights, z], returns, eta, q, tau)
    active = weights > ACTIVE_TOL
    if not active.any():
        active[np.argmax(weights)] = True
    reduced = gradient[:-1] - gradient[:-1][active].mean()
    active_error = np.abs(reduced[active]).max()
    inactive_error = np.maximum(-reduced[~active], 0.0).max(initial=0.0)
    return max(active_error, inactive_error), abs(gradient[-1])


def _normalize(weights):
    positive = np.maximum(weights, 0.0)
    total = positive.sum()
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("Infeasible portfolio in the Mean-CVaR solve")
    return positive / total


def _polish(returns, weights, z, eta, q, tau, tolerance):
    weights = _normalize(weights)
    weights[weights < 1e-10] = 0
    weights /= weights.sum()
    active = weights > 1e-9
    c = eta / ((1 - q) * len(returns))
    for _ in range(25):
        z = _threshold(-returns @ weights, q, tau, z)
        value, gradient = _joint_value_gradient(np.r_[weights, z], returns, eta, q, tau)
        reduced = gradient[:-1] - gradient[:-1][active].mean()
        if ((~active) & (reduced < -tolerance)).any():
            active[np.argmin(np.where(~active, reduced, np.inf))] = True
        residual, z_residual = _stationarity(returns, weights, z, eta, q, tau)
        if residual <= tolerance and z_residual <= 1e-9:
            return weights, z

        ids = np.flatnonzero(active)
        k = len(ids)
        p = expit((-returns @ weights - z) / tau)
        curvature = p * (1 - p)
        design = np.c_[returns[:, ids], np.ones(len(returns))]
        hessian = (c / tau) * (design.T @ (curvature[:, None] * design))
        system = np.zeros((k + 2, k + 2))
        system[:k + 1, :k + 1] = hessian
        system[:k, k + 1] = 1.0
        system[k + 1, :k] = 1.0
        rhs = np.r_[-gradient[ids], -gradient[-1], 0.0]
        try:
            direction = np.linalg.solve(system, rhs)[:k + 1]
        except np.linalg.LinAlgError:
            direction = np.linalg.lstsq(system, rhs, rcond=1e-12)[0][:k + 1]

        dw = np.zeros_like(weights)
        dw[ids] = direction[:k]
        slope = gradient[:-1] @ dw + gradient[-1] * direction[k]
        if not np.isfinite(direction).all() or slope >= 0:
            break
        negative = dw < -1e-14
        alpha = min(1.0, float(np.min(-weights[negative] / dw[negative]))) if negative.any() else 1.0
        if alpha < 1e-12:
            drop = active & (weights < 1e-9) & (dw < 0)
            if drop.any():
                active[drop] = False
                continue
            break
        for _ in range(25):
            trial = _normalize(weights + alpha * dw)
            trial_z = z + alpha * direction[k]
            objective, _ = _joint_value_gradient(np.r_[trial, trial_z], returns, eta, q, tau)
            if objective <= value + 1e-4 * alpha * slope + 1e-15:
                weights, z = trial, trial_z
                active = weights > 1e-9
                break
            alpha *= 0.5
        else:
            break
    return weights, _threshold(-returns @ weights, q, tau, z)


def _solve_one(returns, config, initial):
    eta, q, tau = config.eta, config.q, config.tau
    n = returns.shape[1]
    scale = max(float(np.std(returns)), float(np.mean(np.abs(returns))), 1e-4)
    scaled = returns / scale
    temperature = tau / scale
    tolerance = config.solver_tolerance / scale
    weights = np.ones(n) / n if initial is None else _normalize(initial)
    z = _threshold(-scaled @ weights, q, temperature)
    _, gradient = _joint_value_gradient(np.r_[weights, z], scaled, eta, q, temperature)
    pool = np.zeros(n, dtype=bool)
    pool[np.argsort(gradient[:-1])[:min(12, n)]] = True
    support = weights > ACTIVE_TOL
    if support.sum() <= 24:
        pool |= support

    for _ in range(1 + n):
        ids = np.flatnonzero(pool)
        columns = scaled[:, ids]
        k = len(ids)
        start = weights[ids]
        start = start / start.sum() if start.sum() > 0 else np.ones(k) / k
        threshold = _threshold(-columns @ start, q, temperature, z)
        budget = {
            "type": "eq",
            "fun": lambda x: x[:-1].sum() - 1.0,
            "jac": lambda x: np.r_[np.ones(len(x) - 1), 0.0],
        }
        result = minimize(
            _joint_value_gradient,
            np.r_[start, threshold],
            args=(columns, eta, q, temperature),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k + [(None, None)],
            constraints=[budget],
            options={"ftol": 1e-11, "maxiter": max(80, config.solver_iterations), "disp": False},
        )
        restricted, z = _polish(
            columns, _normalize(result.x[:-1]), float(result.x[-1]), eta, q, temperature, tolerance
        )
        weights = np.zeros(n)
        weights[ids] = restricted
        _, gradient = _joint_value_gradient(np.r_[weights, z], scaled, eta, q, temperature)
        active = weights > ACTIVE_TOL
        reduced = gradient[:-1] - gradient[:-1][active].mean()
        violating = np.flatnonzero((~pool) & (reduced < -tolerance))
        if not len(violating):
            break
        pool[violating[np.argsort(reduced[violating])[:8]]] = True

    z *= scale
    residual, z_residual = _stationarity(returns, weights, z, eta, q, tau)
    if not np.isfinite([residual, z_residual, z]).all():
        raise FloatingPointError("Nonfinite Mean-CVaR solution")
    if residual > config.solver_tolerance or z_residual > 1e-8:
        raise RuntimeError(f"Mean-CVaR KKT residuals {residual:.3e}, {z_residual:.3e}")
    return weights, z


@torch.no_grad()
def solve_mean_cvar(
    scenarios: Tensor, config: DPOConfig, initial_weights: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    returns = scenarios.detach().cpu().double().numpy()
    if returns.ndim != 3 or min(returns.shape) < 1 or not np.isfinite(returns).all():
        raise ValueError("Expected finite, nonempty [dates, scenarios, assets] returns")
    initial = None
    if initial_weights is not None:
        if initial_weights.shape != (len(returns), returns.shape[2]):
            raise ValueError("Invalid warm-start shape")
        initial = initial_weights.detach().cpu().double().numpy()
    weights, thresholds = [], []
    with threadpool_limits(limits=1):
        for index, matrix in enumerate(returns):
            warm = None if initial is None else initial[index]
            w, z = _solve_one(matrix, config, warm)
            weights.append(w)
            thresholds.append(z)
    return torch.from_numpy(np.stack(weights)), torch.tensor(thresholds, dtype=torch.float64)
