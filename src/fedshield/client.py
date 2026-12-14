"""Client-side local training: plain SGD or DP-SGD with Poisson subsampling.

DP-SGD step (Abadi et al., 2016), implemented exactly as the RDP accountant
assumes:

1. every local example is included independently with probability
   ``q = min(1, B / n)`` (Poisson subsampling, ``B`` = expected batch size);
2. per-example gradients are clipped to L2 norm ``C``;
3. ``g = (Σ clip(g_i) + N(0, σ²C² I)) / B`` — the denominator is the *fixed*
   protocol constant ``B``, never the realised batch size, so the noise scale
   is data-independent and **publicly known**.

Consequence used by :class:`fedshield.aggregators.NoiseConsistencyFilter`:
after ``K`` local steps with learning rate ``η`` the model delta is

    Δ = S + N,   N ~ N(0, s² I),   s = η √K σ C / B,   ||S|| ≤ η K C · (|B_t| / B)

i.e. every honest update carries Gaussian noise of exactly known energy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .models import MLP
from .privacy import RDPAccountant


@dataclass(frozen=True)
class DPConfig:
    noise_multiplier: float
    clip_norm: float = 1.0
    delta: float = 1e-5

    def __post_init__(self) -> None:
        if self.noise_multiplier < 0 or self.clip_norm <= 0:
            raise ValueError("need noise_multiplier >= 0 and clip_norm > 0")
        if not 0 < self.delta < 1:
            raise ValueError("delta must be in (0, 1)")


@dataclass(frozen=True)
class LocalTrainingConfig:
    lr: float = 0.1
    local_steps: int = 10
    batch_size: int = 32
    dp: DPConfig | None = None

    def __post_init__(self) -> None:
        if self.lr <= 0 or self.local_steps < 1 or self.batch_size < 1:
            raise ValueError("invalid local training configuration")

    # ---- public protocol constants the server can derive (used by NCF) ----
    def update_noise_std(self) -> float:
        """Per-coordinate std ``s`` of the DP noise contained in one model delta."""
        if self.dp is None:
            return 0.0
        return self.lr * math.sqrt(self.local_steps) * self.dp.noise_multiplier * self.dp.clip_norm / self.batch_size

    def update_signal_bound(self, tail_sigmas: float = 5.0) -> float:
        """High-probability bound on ``||S||``, the non-noise part of a DP update.

        Each step contributes at most ``η · |B_t| · C / B``; the Poisson batch
        size ``|B_t|`` has mean ``≤ B`` and std ``≤ √B``, so we use
        ``|B_t| ≤ B + tail_sigmas·√B`` (fails with negligible probability).
        """
        if self.dp is None:
            return math.inf
        ratio = 1.0 + tail_sigmas / math.sqrt(self.batch_size)
        return self.lr * self.local_steps * self.dp.clip_norm * ratio


class Client:
    """A data silo that trains locally and returns a model delta."""

    def __init__(self, cid: int, X: np.ndarray, y: np.ndarray, model: MLP,
                 config: LocalTrainingConfig, rng: np.random.Generator) -> None:
        if len(y) == 0:
            raise ValueError(f"client {cid} has no data")
        self.cid = cid
        self.X, self.y = X, y
        self.model = model
        self.config = config
        self.rng = rng
        self.accountant = RDPAccountant() if config.dp is not None else None

    @property
    def num_samples(self) -> int:
        return len(self.y)

    @property
    def sampling_rate(self) -> float:
        return min(1.0, self.config.batch_size / self.num_samples)

    def local_update(self, global_params: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
        """Run ``K`` local steps from ``global_params`` and return ``θ_K - θ_0``.

        ``labels`` overrides the client's labels (used by data-poisoning attackers).
        """
        y = self.y if labels is None else labels
        cfg = self.config
        params = global_params.copy()
        n = self.num_samples
        if cfg.dp is None:
            for _ in range(cfg.local_steps):
                idx = self.rng.choice(n, size=min(cfg.batch_size, n), replace=False)
                _, grad = self.model.loss_and_grad(params, self.X[idx], y[idx])
                params -= cfg.lr * grad
        else:
            q = self.sampling_rate
            sigma_c = cfg.dp.noise_multiplier * cfg.dp.clip_norm
            for _ in range(cfg.local_steps):
                idx = np.flatnonzero(self.rng.random(n) < q)
                clipped_sum, _ = self.model.clipped_gradient_sum(params, self.X[idx], y[idx], cfg.dp.clip_norm)
                noise = self.rng.normal(0.0, sigma_c, size=params.shape)
                params -= cfg.lr * (clipped_sum + noise) / cfg.batch_size
            self.accountant.step(q, cfg.dp.noise_multiplier, cfg.local_steps)
        return params - global_params

    def epsilon(self) -> float:
        if self.accountant is None:
            return math.inf
        return self.accountant.get_epsilon(self.config.dp.delta)
