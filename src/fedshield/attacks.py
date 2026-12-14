"""Byzantine attacks.

Threat model (standard, worst-case): the ``f`` Byzantine clients **collude**
and are **omniscient** — in every round they observe all honest updates
before crafting theirs, and know the aggregation rule's parameters.

Implemented attacks

=============  ==============================================================
``none``       Byzantine clients behave honestly (sanity baseline).
``signflip``   Send ``-λ · Δ_own`` (reversed own update).
``gaussian``   Send ``N(0, (λ·σ̄)² I)``, ``σ̄`` = mean coordinate std of honest updates.
``labelflip``  Data poisoning: train honestly on labels ``y -> C-1-y``.
``alie``       "A Little Is Enough" (Baruch et al., NeurIPS 2019): ``μ - z·σ``.
``ipm``        Inner-Product Manipulation (Xie et al., UAI 2020): ``-ε · μ``.
``minmax``     Min-Max (Shejwalkar & Houmansadr, NDSS 2021).
``minsum``     Min-Sum (Shejwalkar & Houmansadr, NDSS 2021).
=============  ==============================================================

:class:`NoiseMimicry` turns any crafted attack into an **adaptive** one
against :class:`~fedshield.aggregators.NoiseConsistencyFilter`: each
malicious vector receives fresh Gaussian noise of exactly the DP scale, so its
noise "fingerprint" matches that of an honest DP client.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class AttackContext:
    num_clients: int            # total participants this round (honest + Byzantine)
    num_byzantine: int          # number of Byzantine participants this round
    num_classes: int
    dp_noise_std: float = 0.0   # public per-coordinate DP noise std of an honest update


def pairwise_sq_dists(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Squared Euclidean distances via the Gram trick (clipped at 0)."""
    Y = X if Y is None else Y
    xx = np.einsum("ij,ij->i", X, X)[:, None]
    yy = np.einsum("ij,ij->i", Y, Y)[None, :]
    return np.maximum(xx + yy - 2.0 * X @ Y.T, 0.0)


class Attack(ABC):
    name = "attack"
    needs_own_update = False   # do Byzantine clients need their own honest update?
    poisons_labels = False     # data poisoning: own update trained on poisoned labels

    def poison_labels(self, y: np.ndarray, num_classes: int) -> np.ndarray:
        return y

    @abstractmethod
    def craft(self, honest: np.ndarray, own: np.ndarray | None, ctx: AttackContext,
              rng: np.random.Generator) -> np.ndarray:
        """Return the ``(f, d)`` malicious updates."""


class NoAttack(Attack):
    name = "none"
    needs_own_update = True

    def craft(self, honest, own, ctx, rng):
        return own


class SignFlip(Attack):
    name = "signflip"
    needs_own_update = True

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def craft(self, honest, own, ctx, rng):
        return -self.scale * own


class GaussianAttack(Attack):
    name = "gaussian"

    def __init__(self, scale: float = 10.0) -> None:
        self.scale = scale

    def craft(self, honest, own, ctx, rng):
        sigma_bar = float(honest.std(axis=0).mean()) if len(honest) > 1 else 1.0
        return rng.normal(0.0, self.scale * max(sigma_bar, 1e-12), size=(ctx.num_byzantine, honest.shape[1]))


class LabelFlip(Attack):
    name = "labelflip"
    needs_own_update = True
    poisons_labels = True

    def poison_labels(self, y, num_classes):
        return num_classes - 1 - y

    def craft(self, honest, own, ctx, rng):
        return own


class ALIE(Attack):
    """``μ - z·σ`` with Baruch et al.'s ``z_max`` unless ``z`` is given."""

    name = "alie"

    def __init__(self, z: float | None = None) -> None:
        self.z = z

    @staticmethod
    def z_max(n: int, f: int) -> float:
        s = n // 2 + 1 - f
        p = (n - s) / n
        return float(norm.ppf(p)) if 0 < p < 1 else 1.0

    def craft(self, honest, own, ctx, rng):
        z = self.z if self.z is not None else self.z_max(ctx.num_clients, ctx.num_byzantine)
        mal = honest.mean(axis=0) - z * honest.std(axis=0)
        return np.tile(mal, (ctx.num_byzantine, 1))


class IPM(Attack):
    name = "ipm"

    def __init__(self, epsilon: float = 0.1) -> None:
        self.epsilon = epsilon

    def craft(self, honest, own, ctx, rng):
        return np.tile(-self.epsilon * honest.mean(axis=0), (ctx.num_byzantine, 1))


class _OptimizedAttack(Attack):
    """Shared machinery of Min-Max / Min-Sum: ``μ + γ·p`` with the largest feasible ``γ``."""

    def __init__(self, perturbation: str = "std", iters: int = 60) -> None:
        if perturbation not in ("std", "unit", "sign"):
            raise ValueError("perturbation must be 'std', 'unit' or 'sign'")
        self.perturbation = perturbation
        self.iters = iters

    def _direction(self, honest: np.ndarray) -> np.ndarray:
        mu = honest.mean(axis=0)
        if self.perturbation == "std":
            return -honest.std(axis=0)
        if self.perturbation == "sign":
            return -np.sign(mu)
        return -mu / max(np.linalg.norm(mu), 1e-12)

    @abstractmethod
    def _feasible(self, mal: np.ndarray, honest: np.ndarray, budget: float) -> bool: ...

    @abstractmethod
    def _budget(self, honest: np.ndarray) -> float: ...

    def craft(self, honest, own, ctx, rng):
        mu = honest.mean(axis=0)
        p = self._direction(honest)
        if not np.any(p):
            return np.tile(mu, (ctx.num_byzantine, 1))
        budget = self._budget(honest)
        lo, hi = 0.0, 1.0
        while self._feasible(mu + hi * p, honest, budget) and hi < 1e8:
            lo, hi = hi, 2.0 * hi
        for _ in range(self.iters):
            mid = 0.5 * (lo + hi)
            if self._feasible(mu + mid * p, honest, budget):
                lo = mid
            else:
                hi = mid
        return np.tile(mu + lo * p, (ctx.num_byzantine, 1))


class MinMax(_OptimizedAttack):
    """``max_i ||m - g_i|| ≤ max_{i,j} ||g_i - g_j||``."""

    name = "minmax"

    def _budget(self, honest):
        return float(pairwise_sq_dists(honest).max())

    def _feasible(self, mal, honest, budget):
        return float(pairwise_sq_dists(mal[None, :], honest).max()) <= budget


class MinSum(_OptimizedAttack):
    """``Σ_i ||m - g_i||² ≤ max_i Σ_j ||g_i - g_j||²``."""

    name = "minsum"

    def _budget(self, honest):
        return float(pairwise_sq_dists(honest).sum(axis=1).max())

    def _feasible(self, mal, honest, budget):
        return float(pairwise_sq_dists(mal[None, :], honest).sum()) <= budget


class NoiseMimicry(Attack):
    """Adaptive wrapper: add fresh ``N(0, s² I)`` (the public DP scale) to each malicious vector."""

    def __init__(self, base: Attack) -> None:
        self.base = base
        self.name = f"{base.name}+mimic"
        self.needs_own_update = base.needs_own_update
        self.poisons_labels = base.poisons_labels

    def poison_labels(self, y, num_classes):
        return self.base.poison_labels(y, num_classes)

    def craft(self, honest, own, ctx, rng):
        mal = self.base.craft(honest, own, ctx, rng)
        if ctx.dp_noise_std > 0:
            mal = mal + rng.normal(0.0, ctx.dp_noise_std, size=mal.shape)
        return mal


ATTACKS: dict[str, type[Attack]] = {
    cls.name: cls for cls in (NoAttack, SignFlip, GaussianAttack, LabelFlip, ALIE, IPM, MinMax, MinSum)
}


def make_attack(name: str, **kwargs) -> Attack:
    """Build an attack by name; suffix ``+mimic`` makes it noise-adaptive."""
    adaptive = name.endswith("+mimic")
    base_name = name.removesuffix("+mimic")
    if base_name not in ATTACKS:
        raise ValueError(f"unknown attack {name!r}; choose from {sorted(ATTACKS)} (optionally +mimic)")
    attack = ATTACKS[base_name](**kwargs)
    return NoiseMimicry(attack) if adaptive else attack
