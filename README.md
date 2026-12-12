# DPO-CRD

**Decision-focused portfolio optimization via conditional residual diffusion**

DPO-CRD learns a joint distribution of next-day asset returns around a rolling historical mean. A conditional diffusion model generates residual scenarios. A smoothed Mean-CVaR optimizer converts the reconstructed return scenarios into long-only, fully invested portfolios. Realized portfolio losses then guide updates to the diffusion model.

This repository contains the method as an importable Python package. Applications supply their own aligned return tensors, chronological splits and training environment. The package has no command-line entry point or file I/O.

## Method

| Paper | Module | Role |
| --- | --- | --- |
| Section 3.1 | `conditioning.py` | Historical reference, residual targets, training statistics and support bounds |
| Sections 3.2–3.3 | `diffusion.py` | Conditional encoder, noise prediction, forward diffusion and deterministic DDIM |
| Algorithm 1 | `model.py` | Scenario reconstruction, batched sampling and allocation |
| Section 4.1 | `mean_cvar.py` | Column generation and active-set Mean-CVaR optimization (CGAS-MC) |
| Section 4.1 | `objective.py` | Realized returns, turnover, smooth tail risk and the shared outer threshold |
| Section 4.2 | `pspg.py` | Portfolio-Sensitivity Pathwise Gradient (PSPG) |
| Section 4.3 | `tgu.py` | Task-Guided Update (TGU) |
| Algorithms 1–2 | `training.py` | Denoising pretraining, decision-focused fine-tuning and validation selection |
| Section 5.1 | `config.py` | Model, optimization and numerical settings |

For each decision date, the model averages the observed returns over the history window. It standardizes lag features across training dates and assets, and standardizes the reference and residuals separately for each asset. Only the training panel determines these statistics. During each DDIM step, the model clips the reconstructed clean residual to its fitted support and recomputes the noise estimate before advancing.

CGAS-MC jointly optimizes portfolio weights and a separate tail threshold for each date. It solves a restricted problem with SLSQP, refines the solution on the active face with Newton steps and checks the KKT conditions across all assets. The candidate set can expand during optimization.

PSPG solves the active-set adjoint system in double precision. It replays DDIM with the original Gaussian draws and differentiates through the clipping and reconstruction operations. Damping is confined to the adjoint system. The local derivative can change when the active set or clipping regime changes.

TGU updates a shared threshold for realized losses, balances the task and denoising gradients by norm and projects the Adam displacement onto a task-descent half-space. Each trial uses the same dates, noise and shared threshold. A trial must reduce both the fixed-threshold objective and the batch loss with its own optimized threshold. If every trial fails, TGU restores the model parameters and Adam state while retaining the separate threshold update.

## Tensor interface

Let `B` denote the number of decision dates, `N` the number of assets, `L` the history length and `M` the number of joint scenarios per date. Use finite simple returns in decimal units and keep asset order fixed across all tensors.

| Tensor | Shape | Convention |
| --- | --- | --- |
| `history` | `[B, N, L]` | Dates in chronological order. Lag 0 is the return observed on date t, followed by t−1 through t−L+1. |
| `next_returns` | `[B, N]` | Realized returns on t+1, used only for training and validation objectives |
| `initial_noise` | `[B, M, N]` | Independent standard Gaussian draws, one joint vector per scenario |
| Return scenarios | `[B, M, N]` | Historical reference plus scaled residuals in return units |
| Portfolio weights | `[B, N]` | Nonnegative weights summing to one on each date |
| Inner thresholds | `[B]` | One scenario-level threshold per date |

## Python interface

| Object | Contract |
| --- | --- |
| `DPOConfig` | Immutable method settings. The defaults are listed below. |
| `DPOCRD(n_assets, config)` | PyTorch module for a fixed asset universe. The fitted scaling statistics are registered buffers. |
| `ReturnPanel(history, next_returns)` | In-memory tensor pair for one chronological split. Each training panel needs at least two dates. |
| `pretrain(model, train, validation, *, seed)` | Fits training statistics and restores the network with the lowest fixed-noise validation denoising loss. |
| `fine_tune(model, train, validation, *, seed)` | Uses the pretrained model and frozen scaling statistics. The pretrained state remains eligible during full-validation task selection. |
| `model(history, initial_noise)` | Returns joint return scenarios in evaluation mode. Gradients can propagate through the sampler. |
| `model.allocate(history, initial_noise=None)` | Returns portfolio weights in evaluation mode. Omitting the noise requests fresh Gaussian draws. |
| `solve_mean_cvar(scenarios, config, initial_weights=None)` | Returns weights and inner thresholds. The primal solve runs on the CPU. |

Both training stages update the supplied model in memory and return it in evaluation mode. Use separate training and validation panels. For reproducible sampling, control PyTorch initialization and dropout in the calling application and reuse the same noise for paired evaluations. Validation-selected parameters are kept in memory.

## Default settings

| Component | Settings |
| --- | --- |
| Conditioning | 60 daily returns per asset, 60-day mean reference, standardized input bounds ±10 |
| Network | Hidden width 64, time embedding width 32, SiLU activations, dropout 0.1 |
| Diffusion | 100 scaled-linear variance steps, epsilon prediction, 50 deterministic DDIM steps |
| Reconstruction | Residual scale 0.5, absolute standardized residual quantile 0.95, support bounds restricted to [2.5, 8] |
| Scenario counts | 128 per date for fine-tuning and validation, 512 for allocation with fresh noise |
| Risk | Risk aversion 0.2, confidence level 0.5, smoothing temperature 0.001, transaction cost 0 basis points |
| CGAS-MC and PSPG | Solver tolerance 1e−7, active-weight cutoff 1e−5, adjoint damping 1e−8 |
| Pretraining | AdamW, learning rate 1e−3, weight decay 1e−4, batch size 32, up to 800 epochs |
| Pretraining selection | Validation every epoch, scheduler and patience checks at epoch 1, every 10 epochs and the last epoch, patience 8 checks |
| Fine-tuning | Adam, learning rate 5e−5, threshold learning rate 1e−4, 2 warmup epochs, 64 dates per batch, up to 50 epochs |
| TGU | Mixing coefficient 0.9, gradient norm cap 1, projection margin 0.01, up to 3 halvings, minimum gain 1e−10 |
| Fine-tuning selection | Full validation every 2 epochs and at the final epoch, minimum 5 epochs, patience 5 checks, improvement margin 1e−8 |

## Dependencies

Python 3.10 or later. Runtime requirements are listed in [requirements.txt](requirements.txt). PyTorch handles the neural network, DDIM and pathwise derivatives. NumPy and SciPy implement the primal optimization, and threadpoolctl limits nested CPU parallelism during portfolio solves. Use float32 for the network. The solver returns float64 CPU tensors.
