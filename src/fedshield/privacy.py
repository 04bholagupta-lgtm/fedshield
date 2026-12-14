"""Rényi-DP accounting for DP-SGD (Poisson-subsampled Gaussian mechanism).

For integer orders ``α ≥ 2`` the RDP of the sampled Gaussian mechanism with
sampling rate ``q`` and noise multiplier ``σ`` (add/remove-one adjacency) is
(Mironov, Talwar & Zhang, 2019, "Rényi Differential Privacy of the Sampled
Gaussian Mechanism", Sec. 3.3)::

    ε_α = 1/(α-1) · log A_α,
    A_α = Σ_{k=0}^{α} C(α,k) (1-q)^{α-k} q^k exp((k² - k) / (2σ²)).

RDP composes additively over steps.  Conversion to (ε, δ)-DP uses the tighter
bound of Balle et al. (2020, "Hypothesis testing interpretations and Rényi
differential privacy", Thm. 21)::

    ε = ε_α + log((α-1)/α) - (log δ + log α) / (α - 1).

Everything is computed in log-space, so large orders and small σ are safe.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import gammaln, logsumexp

DEFAULT_ORDERS: tuple[int, ...] = tuple(range(2, 65)) + (80, 96, 128, 160, 192, 256, 384, 512)


def _check_orders(orders: Sequence[int]) -> np.ndarray:
    arr = np.asarray(orders)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("orders must be a non-empty 1-D sequence")
    if np.any(arr < 2) or np.any(arr != np.round(arr)):
        raise ValueError("only integer orders >= 2 are supported")
    return arr.astype(np.int64)


def _log_a_integer(q: float, sigma: float, alpha: int) -> float:
    k = np.arange(alpha + 1, dtype=np.float64)
    log_binom = gammaln(alpha + 1.0) - gammaln(k + 1.0) - gammaln(alpha - k + 1.0)
    log_terms = (log_binom + k * np.log(q) + (alpha - k) * np.log1p(-q)
                 + (k * k - k) / (2.0 * sigma * sigma))
    return float(logsumexp(log_terms))


def rdp_sampled_gaussian(q: float, noise_multiplier: float,
                         orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
    """RDP ``ε_α`` of **one** step of the sampled Gaussian mechanism, per order."""
    orders_arr = _check_orders(orders)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"sampling rate must be in [0, 1], got {q}")
    if noise_multiplier < 0:
        raise ValueError("noise_multiplier must be non-negative")
    if q == 0.0:
        return np.zeros(len(orders_arr))
    if noise_multiplier == 0.0:
        return np.full(len(orders_arr), np.inf)
    if q == 1.0:  # plain Gaussian mechanism: ε_α = α / (2σ²)
        return orders_arr / (2.0 * noise_multiplier ** 2)
    return np.array([_log_a_integer(q, noise_multiplier, int(a)) / (a - 1) for a in orders_arr])


def rdp_to_epsilon(rdp: np.ndarray, orders: Sequence[int], delta: float) -> tuple[float, int]:
    """Convert an RDP curve to ``(ε, optimal order)`` for the given ``δ``."""
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    orders_arr = _check_orders(orders).astype(np.float64)
    rdp = np.asarray(rdp, dtype=np.float64)
    if np.all(rdp == 0.0):  # a mechanism that never touches the data is (0, 0)-DP
        return 0.0, int(orders_arr[-1])
    with np.errstate(invalid="ignore"):
        eps = rdp + np.log1p(-1.0 / orders_arr) - (np.log(delta) + np.log(orders_arr)) / (orders_arr - 1.0)
    eps = np.where(np.isnan(eps), np.inf, eps)
    idx = int(np.argmin(eps))
    return max(0.0, float(eps[idx])), int(orders_arr[idx])


def compute_epsilon(q: float, noise_multiplier: float, steps: int, delta: float,
                    orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    """(ε, δ) after ``steps`` compositions of the sampled Gaussian mechanism."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if steps == 0:
        return 0.0
    rdp = steps * rdp_sampled_gaussian(q, noise_multiplier, orders)
    return rdp_to_epsilon(rdp, orders, delta)[0]


def calibrate_noise_multiplier(target_epsilon: float, delta: float, q: float, steps: int,
                               orders: Sequence[int] = DEFAULT_ORDERS,
                               tol: float = 1e-4, max_sigma: float = 1e3) -> float:
    """Smallest noise multiplier achieving ``ε ≤ target_epsilon`` (bisection).

    ``ε`` is monotonically decreasing in σ, so bisection is exact up to ``tol``.
    """
    if target_epsilon <= 0:
        raise ValueError("target_epsilon must be positive")
    lo, hi = 1e-3, 1.0
    while compute_epsilon(q, hi, steps, delta, orders) > target_epsilon:
        hi *= 2.0
        if hi > max_sigma:
            raise ValueError("target epsilon unreachable with sigma <= max_sigma")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if compute_epsilon(q, mid, steps, delta, orders) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi


class RDPAccountant:
    """Accumulates RDP across heterogeneous steps (different q / σ allowed)."""

    def __init__(self, orders: Sequence[int] = DEFAULT_ORDERS) -> None:
        self.orders = tuple(int(a) for a in _check_orders(orders))
        self._rdp = np.zeros(len(self.orders))
        self._cache: dict[tuple[float, float], np.ndarray] = {}
        self.steps = 0

    def step(self, q: float, noise_multiplier: float, num_steps: int = 1) -> None:
        key = (float(q), float(noise_multiplier))
        if key not in self._cache:
            self._cache[key] = rdp_sampled_gaussian(q, noise_multiplier, self.orders)
        self._rdp = self._rdp + num_steps * self._cache[key]
        self.steps += num_steps

    def get_epsilon(self, delta: float) -> float:
        if self.steps == 0:
            return 0.0
        return rdp_to_epsilon(self._rdp, self.orders, delta)[0]
