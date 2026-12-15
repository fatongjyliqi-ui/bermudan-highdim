"""Deep optimal stopping (Becker, Cheridito, Jentzen 2019, JMLR 20).

One small feed-forward network per exercise index n = 1..N-1 maps the state to a
stopping probability F_n in (0, 1). The networks are trained backwards in time: with
the hard decisions of the later dates fixed, network n maximizes the expected reward

    E[ g_n F_n(X_n) + g_{tau_{n+1}} (1 - F_n(X_n)) ]              (paper eq. (15), p. 8-9)

where tau_{n+1} is the stopping index produced by the already trained later networks.
After training the decision is hard: stop iff F_n >= 1/2. Conventions (grid, exercise
index, discounting to t = 0): see ``evaluate.py``.

Taken from the paper:

- network form affine -> ReLU -> ... -> affine -> logistic (eq. (8), p. 5-6);
- hidden width d + 40 (Sec. 4.1, p. 14);
- input (X_n, payoff(X_n)) (Sec. 4.1, p. 14); the paper appends the discounted payoff,
  we append the undiscounted one: equivalent up to floating-point rounding, since
  per-date standardization removes the constant discount factor;
- Xavier initialization, batch normalization, Adam (Sec. 2.3, p. 9);
- 3000 + d training steps with batches of 8192 paths (Sec. 4.1, p. 14);
- soft decision in training, hard decision afterwards (Sec. 2.2-2.3).

Not specified in the paper and therefore our choice (reasons and measurements in
``docs/notes.md``, M4.3, M4.5, M4.6): two hidden layers, learning rate and its
schedule, position of the batch-norm layers, input scaling, a FIXED training set in
``fit_dos`` (fresh paths in ``fit_dos_fresh``), stopping only in the money.

This module needs PyTorch; nothing else in the package does.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields

import numpy as np
import torch
from torch import nn

from bermudan.evaluate import (
    Payoff,
    StoppingRule,
    _check_grid,
    exercise_cashflows,
    initial_exercise_value,
)
from bermudan.models import stream

__all__ = ["DOSConfig", "DOSRule", "fit_dos", "fit_dos_fresh", "fit_dos_joint"]


@dataclass
class DOSConfig:
    """Training configuration. ``None`` means "paper value depending on d"."""

    hidden_layers: int = 2
    hidden_width: int | None = None  # None -> d + 40
    steps: int | None = None  # None -> 3000 + d training steps per exercise date
    batch_size: int = 8192
    lr: float = 0.01
    #: the learning rate is multiplied by ``lr_decay`` after each fraction in ``lr_milestones``
    lr_decay: float = 0.1
    lr_milestones: tuple[float, ...] = (0.5, 0.8)
    batch_norm: bool = True
    #: additional batch normalization of the input and of the output logit (layout of the
    #: deep BSDE solver); off by default (docs/notes.md, M4.6)
    batch_norm_io: bool = False
    seed: int = 0
    #: number of states per forward pass when the rule is applied
    eval_batch: int = 500_000

    @classmethod
    def from_any(cls, config: DOSConfig | dict | None) -> DOSConfig:
        if config is None:
            return cls()

        if isinstance(config, cls):
            return config

        unknown = set(config) - {f.name for f in fields(cls)}

        if unknown:
            raise ValueError(f"unknown DOS config keys: {sorted(unknown)}")

        values = dict(config)

        if "lr_milestones" in values:
            values["lr_milestones"] = tuple(values["lr_milestones"])

        return cls(**values)


class _StopNet(nn.Module):
    """Standardize -> [Linear -> BatchNorm -> ReLU] x hidden_layers -> Linear (logit)."""

    def __init__(
        self,
        num_inputs: int,
        width: int,
        hidden_layers: int,
        batch_norm: bool,
        batch_norm_io: bool = False,
    ):
        super().__init__()
        self.register_buffer("shift", torch.zeros(num_inputs))
        self.register_buffer("scale", torch.ones(num_inputs))

        # Layers in order (creation order fixes the initialization draws)
        layers: list[nn.Module] = [nn.BatchNorm1d(num_inputs)] if batch_norm_io else []
        size = num_inputs

        for _ in range(hidden_layers):
            layers.append(nn.Linear(size, width))

            if batch_norm:
                layers.append(nn.BatchNorm1d(width))

            layers.append(nn.ReLU())
            size = width

        layers.append(nn.Linear(size, 1))

        if batch_norm_io:
            layers.append(nn.BatchNorm1d(1))

        self.body = nn.Sequential(*layers)

        # Xavier initialization of the affine maps
        for module in self.body:

            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body((x - self.shift) / self.scale).squeeze(-1)


def _features(s: np.ndarray, g: np.ndarray) -> torch.Tensor:
    """Network input (X_n, payoff) as float32, shape (m, d + 1)."""
    return torch.from_numpy(np.column_stack([s, g]).astype(np.float32))


@dataclass
class DOSRule(StoppingRule):
    """Stopping rule given by one network per exercise index n = 1..N-1."""

    times: np.ndarray
    payoff: Payoff
    r: float
    #: nets[n] for n = 1..N-1; entries 0 and N are None
    nets: list[_StopNet | None]
    config: DOSConfig
    #: in-sample estimate (mean, se) on the training paths; NOT a lower bound
    in_sample: tuple[float, float] = field(default=(math.nan, math.nan))
    #: constant decision at t = 0 (paper, Remark 6), fixed at fitting time from training
    #: data: stop iff payoff(s0) >= estimated value C_0 of following the networks
    stop_at_zero: bool = False
    #: the estimate (mean, se) of C_0 behind ``stop_at_zero``
    continuation_at_zero: tuple[float, float] = field(default=(math.nan, math.nan))

    @property
    def n_steps(self) -> int:  # type: ignore[override]
        return len(self.times) - 1

    def stop_probability(self, n: int, s: np.ndarray) -> np.ndarray:
        """Network output F_n(s) in (0, 1); NaN at indices without a network."""
        s = np.asarray(s, dtype=float)
        net = self.nets[n] if 1 <= n < self.n_steps else None

        if net is None:
            return np.full(s.shape[0], np.nan)

        logits = _logits(net, _features(s, self.payoff(s)), self.config.eval_batch)

        return _sigmoid(logits)

    def should_stop(self, n: int, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        m = s.shape[0]

        if n >= self.n_steps:
            return np.ones(m, dtype=bool)

        if n == 0:
            return np.full(m, self.stop_at_zero, dtype=bool)

        net = self.nets[n]

        if net is None:
            return np.zeros(m, dtype=bool)

        current_payoff = self.payoff(s)
        stop = np.zeros(m, dtype=bool)

        # Hard decision F_n >= 1/2 (logit >= 0), in-the-money paths only
        itm = current_payoff > 0.0

        if itm.any():
            logits = _logits(
                net,
                _features(s[itm], current_payoff[itm]),
                self.config.eval_batch,
            )
            stop[itm] = logits >= 0.0

        return stop


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _logits(net: _StopNet, features: torch.Tensor, batch_size: int) -> np.ndarray:
    net.eval()
    logit_batches = []

    with torch.no_grad():

        for start in range(0, features.shape[0], batch_size):
            logit_batches.append(net(features[start : start + batch_size]))

    if not logit_batches:
        return np.empty(0)

    return torch.cat(logit_batches).numpy().astype(float)


def fit_dos(
    paths: np.ndarray,
    times: np.ndarray,
    payoff: Payoff,
    r: float,
    config: DOSConfig | dict | None = None,
) -> DOSRule:
    """Train a deep-optimal-stopping rule on training paths.

    Parameters are as in ``lsm.fit_lsm``; ``config`` is a ``DOSConfig``, a dict of its
    fields, or None for the defaults. Evaluate the returned rule with
    ``evaluate.lower_bound`` on INDEPENDENT paths.
    """
    config = DOSConfig.from_any(config)
    paths = np.asarray(paths, dtype=float)
    times = np.asarray(times, dtype=float)

    # Validate input (shape of paths, grid)
    _check_grid(paths, times)

    m, _, d = paths.shape
    N = times.size - 1
    width = config.hidden_width if config.hidden_width is not None else d + 40
    steps = config.steps if config.steps is not None else 3000 + d
    batch_size = min(config.batch_size, m)

    # Seeds for the network initialization and the mini-batch indices
    torch.manual_seed(_torch_seed(config.seed, "init"))
    batch_generator = torch.Generator().manual_seed(_torch_seed(config.seed, "train"))

    # Cash flow of each path under the current rule, discounted to t = 0
    cashflows = math.exp(-r * times[N]) * payoff(paths[:, N, :])
    nets: list[_StopNet | None] = [None] * (N + 1)

    # Backward induction
    for n in range(N - 1, 0, -1):

        states = paths[:, n, :]
        current_payoff = payoff(states)
        exercise_value = math.exp(-r * times[n]) * current_payoff
        features = _features(states, current_payoff)

        # Reward of stopping minus reward of continuing, per path
        advantage = torch.from_numpy((exercise_value - cashflows).astype(np.float32))
        reward_scale = float(advantage.abs().mean()) + 1e-12

        # Network with fixed input standardization
        net = _StopNet(
            d + 1,
            width,
            config.hidden_layers,
            config.batch_norm,
            config.batch_norm_io,
        )
        net.shift.copy_(features.mean(dim=0))
        net.scale.copy_(features.std(dim=0).clamp_min(1e-6))

        def draw_batch(features=features, advantage=advantage):
            indices = torch.randint(m, (batch_size,), generator=batch_generator)
            return features[indices], advantage[indices]

        _train(net, draw_batch, reward_scale, steps, config)
        nets[n] = net

        # Hard decision (evaluation mode) on the training paths, as used out of sample
        itm_indices = np.flatnonzero(current_payoff > 0.0)

        if itm_indices.size:
            stop = _logits(net, features[itm_indices], config.eval_batch) >= 0.0
            cashflows[itm_indices[stop]] = exercise_value[itm_indices[stop]]

    # In-sample estimate and decision at t = 0 (both from the training paths)
    se = float(cashflows.std(ddof=1) / math.sqrt(m)) if m > 1 else math.nan
    in_sample = (float(cashflows.mean()), se)

    return DOSRule(
        times=times,
        payoff=payoff,
        r=r,
        nets=nets,
        config=config,
        in_sample=in_sample,
        stop_at_zero=bool(initial_exercise_value(paths, payoff) >= in_sample[0]),
        continuation_at_zero=in_sample,
    )


def _torch_seed(seed: int, role: str) -> int:
    """63-bit integer seed for PyTorch derived from the role stream (``models.stream``)."""
    return int(stream(seed, role).generate_state(1, np.uint64)[0] >> np.uint64(1))


def _optimizer(net: _StopNet, steps: int, config: DOSConfig):
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(fraction * steps) for fraction in config.lr_milestones],
        gamma=config.lr_decay,
    )
    return optimizer, scheduler


def _gradient_step(net, optimizer, scheduler, features, advantage, reward_scale: float) -> None:
    """One step of gradient ascent on E[(g_n - g_tau_{n+1}) F_n(X_n)] (soft decision)."""
    net.train()
    stop_probability = torch.sigmoid(net(features))

    # Maximize E[g F + cash (1 - F)] = E[cash] + E[(g - cash) F]
    loss = -(stop_probability * advantage).mean() / reward_scale

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()


def _train(net: _StopNet, draw_batch, reward_scale: float, steps: int, config: DOSConfig) -> None:
    """Stochastic gradient ascent on E[(g_n - g_tau_{n+1}) F_n(X_n)] with Adam.

    ``draw_batch()`` returns (features, advantage) with advantage = exercise value minus
    realized continuation cash flow, both discounted to t = 0.
    """
    optimizer, scheduler = _optimizer(net, steps, config)

    for _ in range(steps):
        features, advantage = draw_batch()
        _gradient_step(net, optimizer, scheduler, features, advantage, reward_scale)

    net.eval()


def fit_dos_fresh(
    simulate: Callable[[int, np.random.SeedSequence], np.ndarray],
    times: np.ndarray,
    payoff: Payoff,
    r: float,
    config: DOSConfig | dict | None = None,
) -> DOSRule:
    """Train as in the paper: a FRESH batch of paths for every training step.

    ``simulate(n_paths, seed)`` must return paths of shape (n_paths, N + 1, d) on the
    grid ``times``, e.g. ``lambda n, seed: simulate_gbm(s0, r, delta, sigma, corr, times,
    n, seed)``. ``seed`` is the seed sequence ``stream(config.seed, "train", n, step)``
    for exercise index n and training step ``step`` (pass it on to ``default_rng``).
    ``in_sample`` is NaN.
    """
    config = DOSConfig.from_any(config)
    times = np.asarray(times, dtype=float)
    N = times.size - 1
    torch.manual_seed(_torch_seed(config.seed, "init"))

    def fresh_paths(n: int, step: int, n_paths: int) -> np.ndarray:
        return simulate(n_paths, stream(config.seed, "train", n, step))

    # Validate the simulator's grid on a probe batch
    probe = fresh_paths(0, 0, 2)
    _check_grid(probe, times)

    d = probe.shape[2]
    width = config.hidden_width if config.hidden_width is not None else d + 40
    steps = config.steps if config.steps is not None else 3000 + d
    rule = DOSRule(times=times, payoff=payoff, r=r, nets=[None] * (N + 1), config=config)

    # Backward induction
    for n in range(N - 1, 0, -1):

        def sample(step: int, n_paths: int, n=n):
            paths = fresh_paths(n, step, n_paths)
            states = paths[:, n, :]
            current_payoff = payoff(states)

            # Realized cash flow when continuing at n and following the later networks
            cashflows, _ = exercise_cashflows(rule, paths, times, payoff, r, start=n + 1)
            advantage = math.exp(-r * times[n]) * current_payoff - cashflows

            return (
                _features(states, current_payoff),
                torch.from_numpy(advantage.astype(np.float32)),
            )

        # Pilot batch for input and reward scaling (step index ``steps`` is never trained on)
        pilot_features, pilot_advantage = sample(steps, 4 * config.batch_size)

        net = _StopNet(
            d + 1,
            width,
            config.hidden_layers,
            config.batch_norm,
            config.batch_norm_io,
        )
        net.shift.copy_(pilot_features.mean(dim=0))
        net.scale.copy_(pilot_features.std(dim=0).clamp_min(1e-6))

        step_counter = iter(range(steps))

        _train(
            net,
            lambda sample=sample, step_counter=step_counter: sample(
                next(step_counter), config.batch_size
            ),
            float(pilot_advantage.abs().mean()) + 1e-12,
            steps,
            config,
        )
        rule.nets[n] = net

    _decide_at_zero(rule, simulate, steps)

    return rule


def _decide_at_zero(rule: DOSRule, simulate, steps: int) -> None:
    """Fix the decision at t = 0 from one fresh TRAINING batch of 16 x batch_size paths.

    The batch comes from ``stream(seed, "train", 0, steps + 1)``, an index used by no
    training step; evaluation paths are never used.
    """
    config = rule.config
    paths = simulate(16 * config.batch_size, stream(config.seed, "train", 0, steps + 1))

    cashflows, _ = exercise_cashflows(rule, paths, rule.times, rule.payoff, rule.r, start=1)
    estimate = (float(cashflows.mean()), float(cashflows.std(ddof=1) / math.sqrt(cashflows.size)))

    rule.continuation_at_zero = estimate
    rule.stop_at_zero = bool(initial_exercise_value(paths, rule.payoff) >= estimate[0])


def fit_dos_joint(
    simulate: Callable[[int, np.random.SeedSequence], np.ndarray],
    times: np.ndarray,
    payoff: Payoff,
    r: float,
    config: DOSConfig | dict | None = None,
) -> DOSRule:
    """Train all networks in ONE loop on shared batches: one simulation per training step.

    The paper remarks (Sec. 2.3, p. 9) that the same simulations can be used to train the
    stopping decisions at all dates. Here every training step simulates one batch and
    walks backwards through the dates: network n takes one gradient step against the cash
    flows produced by the CURRENT hard decisions of the networks n + 1, ..., N - 1, then
    its own hard decision (evaluation mode) updates the cash flows for network n - 1.
    ``simulate(n_paths, seed)`` receives ``stream(config.seed, "train", 0, step)``.
    """
    config = DOSConfig.from_any(config)
    times = np.asarray(times, dtype=float)
    N = times.size - 1
    torch.manual_seed(_torch_seed(config.seed, "init"))

    # Validate the simulator's grid on a probe batch
    probe = simulate(2, stream(config.seed, "train", 0, 0))
    _check_grid(probe, times)

    d = probe.shape[2]
    width = config.hidden_width if config.hidden_width is not None else d + 40
    steps = config.steps if config.steps is not None else 3000 + d
    discount = np.exp(-r * times)
    rule = DOSRule(times=times, payoff=payoff, r=r, nets=[None] * (N + 1), config=config)

    # Pilot batch (step index ``steps`` is never trained on): input scaling, and the
    # reward scale of each date measured against holding to maturity
    pilot = simulate(4 * config.batch_size, stream(config.seed, "train", 0, steps))
    terminal_cashflows = discount[N] * payoff(pilot[:, N, :])
    training_state = {}

    for n in range(N - 1, 0, -1):

        current_payoff = payoff(pilot[:, n, :])
        features = _features(pilot[:, n, :], current_payoff)

        net = _StopNet(
            d + 1,
            width,
            config.hidden_layers,
            config.batch_norm,
            config.batch_norm_io,
        )
        net.shift.copy_(features.mean(dim=0))
        net.scale.copy_(features.std(dim=0).clamp_min(1e-6))

        reward_scale = (
            float(np.abs(discount[n] * current_payoff - terminal_cashflows).mean()) + 1e-12
        )
        training_state[n] = (net, *_optimizer(net, steps, config), reward_scale)
        rule.nets[n] = net

    # Joint training: one batch per step, backwards through the dates
    for step in range(steps):

        paths = simulate(config.batch_size, stream(config.seed, "train", 0, step))
        cashflows = discount[N] * payoff(paths[:, N, :])

        for n in range(N - 1, 0, -1):

            net, optimizer, scheduler, reward_scale = training_state[n]
            current_payoff = payoff(paths[:, n, :])
            exercise_value = discount[n] * current_payoff
            features = _features(paths[:, n, :], current_payoff)

            advantage = torch.from_numpy((exercise_value - cashflows).astype(np.float32))
            _gradient_step(net, optimizer, scheduler, features, advantage, reward_scale)

            # Hard decision of the updated network sets the cash flows for n - 1
            itm_indices = np.flatnonzero(current_payoff > 0.0)

            if itm_indices.size:
                stop = _logits(net, features[itm_indices], config.eval_batch) >= 0.0
                cashflows[itm_indices[stop]] = exercise_value[itm_indices[stop]]

    for net, *_ in training_state.values():
        net.eval()

    _decide_at_zero(rule, simulate, steps)

    return rule
