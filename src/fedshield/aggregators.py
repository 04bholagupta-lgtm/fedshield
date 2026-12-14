"""Server-side aggregation rules, including the proposed Noise-Consistency Filter.

Every aggregator maps an ``(n, d)`` matrix of client updates to one ``d``-vector
given an :class:`AggregationContext` (assumed number of Byzantine clients ``f``,
RNG, optional root-data update for FLTrust, public DP noise parameters).

Baselines
---------
``mean``        FedAvg (McMahan et al., 2017) — not robust.
``median``      Coordinate-wise median (Yin et al., ICML 2018).
``trimmed_mean`` Coordinate-wise β-trimmed mean (Yin et al., ICML 2018).
``krum`` / ``multikrum``  (Blanchard et al., NeurIPS 2017).
``bulyan``      (El Mhamdi et al., ICML 2018).
``geomed``      Geometric median via smoothed Weiszfeld / RFA (Pillutla et al., 2022).
``cclip``       Centered clipping (Karimireddy, He & Jaggi, ICML 2021).
``fltrust``     Trust bootstrapping from a server root set (Cao et al., NDSS 2021).
``bucketing``   Wrapper: random bucketing for non-IID data (Karimireddy et al., ICLR 2022).

Proposed
--------
:class:`NoiseConsistencyFilter` (``ncf+<inner>``) — exploits the fact that,
under client-side DP-SGD, every honest update ``Δ = S + N`` contains Gaussian
noise ``N ~ N(0, s²I)`` whose scale ``s`` is a *public protocol constant*.
Attacks assembled from averages of honest updates (ALIE, IPM, Min-Max,
Min-Sum) carry far too little noise energy, and colluding attackers that
submit identical vectors are pairwise far too close; both are statistically
impossible for honest DP clients.  See ``docs/REPORT.md`` for the analysis.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from .attacks import pairwise_sq_dists


@dataclass
class AggregationContext:
    num_byzantine: int
    rng: np.random.Generator
    server_update: np.ndarray | None = None   # FLTrust root-data update
    dp_noise_std: float = 0.0                  # public per-coordinate noise std s of an honest update
    dp_signal_bound: float = math.inf          # public bound R on the non-noise part ||S||
    info: dict = field(default_factory=dict)   # diagnostics written by aggregators


class Aggregator(ABC):
    name = "aggregator"

    def max_byzantine(self, n: int) -> int:
        """Largest ``f`` this rule is defined for with ``n`` inputs."""
        return max(n - 1, 0)

    def reset(self) -> None:  # noqa: B027 - optional hook, intentionally a no-op
        """Clear any cross-round state."""

    @abstractmethod
    def aggregate(self, updates: np.ndarray, f: int, ctx: AggregationContext) -> np.ndarray: ...

    def __call__(self, updates: np.ndarray, ctx: AggregationContext) -> np.ndarray:
        updates = np.asarray(updates, dtype=np.float64)
        if updates.ndim != 2 or len(updates) == 0:
            raise ValueError("updates must be a non-empty (n, d) array")
        finite = np.all(np.isfinite(updates), axis=1)
        if not finite.all():  # input validation: a server never accepts NaN/Inf
            ctx.info["nonfinite_rejected"] = np.flatnonzero(~finite).tolist()
            ctx.info["index_map"] = np.flatnonzero(finite).tolist()  # filtered row -> input row
            updates = updates[finite]
            if len(updates) == 0:
                return np.zeros(updates.shape[1])
        f = min(ctx.num_byzantine, self.max_byzantine(len(updates)))
        if f < ctx.num_byzantine:
            ctx.info.setdefault("f_clamped", []).append((self.name, ctx.num_byzantine, f))
        return self.aggregate(updates, f, ctx)


# --------------------------------------------------------------- baselines
class Mean(Aggregator):
    name = "mean"

    def aggregate(self, updates, f, ctx):
        return updates.mean(axis=0)


class CoordinateMedian(Aggregator):
    name = "median"

    def max_byzantine(self, n):
        return max((n - 1) // 2, 0)

    def aggregate(self, updates, f, ctx):
        return np.median(updates, axis=0)


class TrimmedMean(Aggregator):
    """Drop the ``k`` largest and ``k`` smallest values per coordinate (``k = f`` or ``⌈βn⌉``)."""

    name = "trimmed_mean"

    def __init__(self, beta: float | None = None) -> None:
        if beta is not None and not 0 <= beta < 0.5:
            raise ValueError("beta must be in [0, 0.5)")
        self.beta = beta

    def max_byzantine(self, n):
        return max((n - 1) // 2, 0)

    def aggregate(self, updates, f, ctx):
        n = len(updates)
        k = f if self.beta is None else int(math.ceil(self.beta * n))
        k = min(k, (n - 1) // 2)
        if k == 0:
            return updates.mean(axis=0)
        srt = np.sort(updates, axis=0)
        return srt[k:n - k].mean(axis=0)


def krum_scores(updates: np.ndarray, f: int) -> np.ndarray:
    """Sum of squared distances to the ``n - f - 2`` nearest neighbours."""
    n = len(updates)
    k = max(n - f - 2, 1)
    d2 = pairwise_sq_dists(updates)
    np.fill_diagonal(d2, np.inf)
    return np.sort(d2, axis=1)[:, :min(k, n - 1)].sum(axis=1)


class Krum(Aggregator):
    name = "krum"

    def max_byzantine(self, n):
        return max((n - 3) // 2, 0)

    def aggregate(self, updates, f, ctx):
        if len(updates) == 1:
            return updates[0].copy()
        idx = int(np.argmin(krum_scores(updates, f)))
        ctx.info["krum_selected"] = idx
        return updates[idx].copy()


class MultiKrum(Aggregator):
    name = "multikrum"

    def __init__(self, m: int | None = None) -> None:
        self.m = m

    def max_byzantine(self, n):
        return max((n - 3) // 2, 0)

    def aggregate(self, updates, f, ctx):
        n = len(updates)
        if n == 1:
            return updates[0].copy()
        m = self.m if self.m is not None else n - f
        m = int(np.clip(m, 1, n))
        chosen = np.argsort(krum_scores(updates, f))[:m]
        return updates[chosen].mean(axis=0)


class Bulyan(Aggregator):
    """Iterated Krum selection of ``θ = n - 2f`` updates, then a ``β = θ - 2f`` trimmed mean around the median."""

    name = "bulyan"

    def max_byzantine(self, n):
        return max((n - 3) // 4, 0)

    def aggregate(self, updates, f, ctx):
        n = len(updates)
        theta = n - 2 * f
        remaining = list(range(n))
        selected: list[int] = []
        while len(selected) < theta:
            if len(remaining) == 1:
                selected.append(remaining.pop())
                break
            scores = krum_scores(updates[remaining], f)
            selected.append(remaining.pop(int(np.argmin(scores))))
        sel = updates[selected]
        beta = max(theta - 2 * f, 1)
        med = np.median(sel, axis=0)
        order = np.argsort(np.abs(sel - med), axis=0)[:beta]
        return np.take_along_axis(sel, order, axis=0).mean(axis=0)


class GeometricMedian(Aggregator):
    """Smoothed Weiszfeld iterations (RFA)."""

    name = "geomed"

    def __init__(self, max_iter: int = 100, tol: float = 1e-7, nu: float = 1e-8) -> None:
        self.max_iter, self.tol, self.nu = max_iter, tol, nu

    def max_byzantine(self, n):
        return max((n - 1) // 2, 0)

    def aggregate(self, updates, f, ctx):
        z = np.median(updates, axis=0)
        for it in range(self.max_iter):  # noqa: B007 - read after the loop
            dist = np.linalg.norm(updates - z, axis=1)
            w = 1.0 / np.maximum(dist, self.nu)
            z_new = (w @ updates) / w.sum()
            moved = np.linalg.norm(z_new - z)
            z = z_new
            if moved <= self.tol * max(np.linalg.norm(z), 1e-12):
                break
        ctx.info["geomed_iters"] = it + 1
        return z


class CenteredClipping(Aggregator):
    """``v ← v + mean_i clip(x_i − v, τ)`` started from the previous round's aggregate.

    ``tau=None`` uses an adaptive radius: the median distance of the inputs to
    ``v`` (honest majority ⇒ at least half of the honest updates are unclipped).
    This avoids hand-tuning ``τ`` across DP / non-DP regimes whose update
    scales differ by orders of magnitude.
    """

    name = "cclip"

    def __init__(self, tau: float | None = None, iters: int = 3) -> None:
        self.tau, self.iters = tau, iters
        self._prev: np.ndarray | None = None

    def max_byzantine(self, n):
        return max((n - 1) // 2, 0)

    def reset(self):
        self._prev = None

    def aggregate(self, updates, f, ctx):
        v = np.zeros(updates.shape[1]) if self._prev is None else self._prev.copy()
        for _ in range(self.iters):
            diff = updates - v
            dist = np.linalg.norm(diff, axis=1)
            tau = self.tau if self.tau is not None else float(np.median(dist))
            scale = np.minimum(1.0, tau / np.maximum(dist, 1e-12))
            v = v + (diff * scale[:, None]).mean(axis=0)
        self._prev = v.copy()
        return v


class FLTrust(Aggregator):
    """ReLU-cosine trust scores w.r.t. a server update computed on clean root data."""

    name = "fltrust"

    def aggregate(self, updates, f, ctx):
        g0 = ctx.server_update
        if g0 is None:
            raise ValueError("FLTrust needs ctx.server_update (root dataset update)")
        n0 = np.linalg.norm(g0)
        if n0 == 0:
            return np.zeros_like(g0)
        norms = np.maximum(np.linalg.norm(updates, axis=1), 1e-12)
        trust = np.maximum(updates @ g0 / (norms * n0), 0.0)
        ctx.info["fltrust_trust"] = trust.tolist()
        if trust.sum() == 0:
            return np.zeros_like(g0)
        return (trust[:, None] * updates * (n0 / norms)[:, None]).sum(axis=0) / trust.sum()


class Bucketing(Aggregator):
    """Average random buckets of size ``s`` before applying ``inner`` (reduces non-IID variance)."""

    def __init__(self, inner: Aggregator, bucket_size: int = 2) -> None:
        if bucket_size < 1:
            raise ValueError("bucket_size must be >= 1")
        self.inner, self.bucket_size = inner, bucket_size
        self.name = f"bucket{bucket_size}+{inner.name}"

    def max_byzantine(self, n):
        return self.inner.max_byzantine(math.ceil(n / self.bucket_size))

    def reset(self):
        self.inner.reset()

    def aggregate(self, updates, f, ctx):
        perm = ctx.rng.permutation(len(updates))
        buckets = np.stack([updates[b].mean(axis=0)
                            for b in np.array_split(perm, math.ceil(len(updates) / self.bucket_size))])
        return self.inner.aggregate(buckets, min(f, self.inner.max_byzantine(len(buckets))), ctx)


# ------------------------------------------------------------- proposed rule
def closest_first_maximal_matching(edges: list[tuple[int, int]], lengths: np.ndarray,
                                   rng: np.random.Generator) -> list[tuple[int, int]]:
    """Greedy maximal matching that takes edges in order of increasing length (random tie-break).

    Any maximal matching gives NCF's "≤ 1 honest per Byzantine" guarantee; taking the closest
    pairs first additionally pairs identical colluders (distance 0) with each other before any
    of them can be paired with an honest update.
    """
    matched: set[int] = set()
    matching = []
    order = np.lexsort((rng.random(len(edges)), np.asarray(lengths, dtype=float)))
    for k in order:
        i, j = edges[k]
        if i not in matched and j not in matched:
            matched.update((i, j))
            matching.append((i, j))
    return matching


class NoiseConsistencyFilter(Aggregator):
    """Reject updates whose DP-noise fingerprint is inconsistent with honest DP-SGD, then apply ``inner``.

    Honest model: ``Δ_i = S_i + N_i`` with ``N_i ~ N(0, s²I_d)`` (public ``s``)
    and ``||S_i|| ≤ R`` (public high-probability bound).  With
    ``χ_lo = sqrt(χ²_d quantile(a))``, ``χ_hi = sqrt(χ²_d quantile(1-a))``:

    1. **Energy test (upper)** — ``||Δ_i|| ≤ s·χ_hi + R``. Rigorous (triangle
       inequality); bounds every scaling/noise attack.
    2. **Energy test (lower)** — ``||Δ_i|| ≥ s·χ_lo − R`` (``rigorous``) or
       ``≥ s·χ_lo`` (``heuristic``: exact under ``S ⟂ N`` by Anderson's
       inequality, since a centred Gaussian puts maximal mass on centred
       balls).  Catches vectors built from *averages* of honest updates,
       whose noise was averaged away.
    3. **Collusion test** — honest pairs satisfy
       ``||Δ_i − Δ_j|| ≥ √2·s·χ_lo' − 2R`` (same rigorous/heuristic split), so
       w.h.p. every edge of the *too-close graph* has at least one Byzantine
       endpoint.  A maximal matching of that graph (closest pairs first) is computed and
       **both endpoints of every matched edge are removed**.  Each removal
       pair therefore costs the adversary at least one vote for at most one
       honest vote: the Byzantine fraction among survivors can never exceed
       the original one, identical colluders are eliminated in pairs, and a
       "bridge" vector placed close to many honest updates removes at most one
       of them (a transitive merge — e.g. union-find clustering — would let a
       single bridge collapse the whole federation into one vote).

    Tests (1)–(2) depend only on the client's own vector, so Byzantine clients
    cannot cause an honest update to fail them.  Bonferroni corrections make
    the per-round probability that the filter touches an honest update without
    adversarial involvement at most ``2·alpha``.  After filtering, the inner
    rule's Byzantine budget is reduced by the number of updates that are
    provably (w.h.p.) Byzantine: energy rejections plus matched pairs.
    Without DP (``s = 0``) the filter is the identity.
    """

    def __init__(self, inner: Aggregator, alpha: float = 1e-3, lower_test: str = "heuristic",
                 collusion_test: bool = True, update_budget: bool = True) -> None:
        if lower_test not in ("heuristic", "rigorous", "off"):
            raise ValueError("lower_test must be 'heuristic', 'rigorous' or 'off'")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.inner, self.alpha = inner, alpha
        self.lower_test, self.collusion_test = lower_test, collusion_test
        self.update_budget = update_budget
        self.name = f"ncf+{inner.name}"

    def max_byzantine(self, n):
        return max(n - 1, 0)  # the inner rule clamps after filtering

    def reset(self):
        self.inner.reset()

    def thresholds(self, n: int, d: int, s: float, R: float) -> dict[str, float]:
        a = self.alpha / (2 * n)
        chi_lo, chi_hi = math.sqrt(chi2.ppf(a, d)), math.sqrt(chi2.isf(a, d))
        slack = R if self.lower_test == "rigorous" else 0.0
        upper = s * chi_hi + R
        lower = -math.inf if self.lower_test == "off" else s * chi_lo - slack
        a_pair = self.alpha / max(1, n * (n - 1) // 2)
        pair = math.sqrt(2.0) * s * math.sqrt(chi2.ppf(a_pair, d)) - 2.0 * slack
        return {"upper": upper, "lower": lower, "pair": pair}

    def aggregate(self, updates, f, ctx):
        n, d = updates.shape
        s, R = ctx.dp_noise_std, ctx.dp_signal_bound
        if s <= 0:
            return self.inner.aggregate(updates, min(f, self.inner.max_byzantine(n)), ctx)
        th = self.thresholds(n, d, s, R if math.isfinite(R) else 0.0)
        norms = np.linalg.norm(updates, axis=1)
        energy_ok = (norms <= th["upper"]) & (norms >= th["lower"])
        rejected_energy = np.flatnonzero(~energy_ok)
        survivors = np.flatnonzero(energy_ok)

        rejected_dup: list[int] = []
        matching: list[tuple[int, int]] = []
        if self.collusion_test and len(survivors) > 1 and th["pair"] > 0:
            d2 = pairwise_sq_dists(updates[survivors])
            close_i, close_j = np.nonzero(np.triu(d2 < th["pair"] ** 2, k=1))
            edges = [(int(i), int(j)) for i, j in zip(close_i, close_j)]
            matching = closest_first_maximal_matching(edges, d2[close_i, close_j], ctx.rng)
            removed = {v for edge in matching for v in edge}
            rejected_dup = sorted(int(survivors[v]) for v in removed)
            survivors = np.array([survivors[v] for v in range(len(survivors)) if v not in removed], dtype=int)

        ctx.info["ncf_rejected_energy"] = rejected_energy.tolist()
        ctx.info["ncf_rejected_duplicate"] = rejected_dup
        ctx.info["ncf_thresholds"] = th
        if len(survivors) == 0:
            return np.zeros(d)
        kept = updates[survivors]
        f_left = max(0, f - len(rejected_energy) - len(matching)) if self.update_budget else f
        return self.inner.aggregate(kept, min(f_left, self.inner.max_byzantine(len(kept))), ctx)


# ----------------------------------------------------------------- factory
AGGREGATORS: dict[str, type[Aggregator]] = {
    cls.name: cls for cls in (Mean, CoordinateMedian, TrimmedMean, Krum, MultiKrum, Bulyan,
                              GeometricMedian, CenteredClipping, FLTrust)
}


def make_aggregator(spec: str, **kwargs) -> Aggregator:
    """Parse ``[ncf+][bucketS+]<base>``, e.g. ``"ncf+bucket2+cclip"``.

    ``kwargs`` go to the base rule; NCF options may be passed as
    ``ncf_alpha``, ``ncf_lower_test``, ``ncf_collusion_test``.
    """
    ncf_opts = {k.removeprefix("ncf_"): kwargs.pop(k) for k in list(kwargs) if k.startswith("ncf_")}
    parts = spec.split("+")
    if "ncf" in parts[1:]:
        raise ValueError("ncf must be the outermost wrapper: it needs the raw (un-averaged) updates")
    base = parts[-1]
    if base not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {base!r}; choose from {sorted(AGGREGATORS)}")
    agg: Aggregator = AGGREGATORS[base](**kwargs)
    for wrapper in reversed(parts[:-1]):
        if wrapper.startswith("bucket"):
            agg = Bucketing(agg, int(wrapper.removeprefix("bucket") or 2))
        elif wrapper == "ncf":
            agg = NoiseConsistencyFilter(agg, **ncf_opts)
        else:
            raise ValueError(f"unknown wrapper {wrapper!r} in {spec!r}")
    return agg
