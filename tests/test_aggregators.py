import math

import numpy as np
import pytest
from scipy import optimize

from fedshield.aggregators import (
    AggregationContext,
    Bucketing,
    CoordinateMedian,
    FLTrust,
    GeometricMedian,
    Krum,
    Mean,
    NoiseConsistencyFilter,
    TrimmedMean,
    make_aggregator,
)
from fedshield.attacks import ALIE, IPM, AttackContext, MinMax, NoiseMimicry


def ctx(f=0, seed=0, **kw):
    return AggregationContext(num_byzantine=f, rng=np.random.default_rng(seed), **kw)


def test_mean_median_trimmed_mean_on_known_values():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [100.0, -1000.0]])
    np.testing.assert_allclose(Mean()(X, ctx()), X.mean(axis=0))
    np.testing.assert_allclose(CoordinateMedian()(X, ctx()), [3.0, 20.0])
    # trim f=1 on each side per coordinate
    np.testing.assert_allclose(TrimmedMean()(X, ctx(f=1)), [3.0, 20.0])
    np.testing.assert_allclose(TrimmedMean(beta=0.0)(X, ctx(f=1)), X.mean(axis=0))


ROBUST = ["median", "trimmed_mean", "krum", "multikrum", "bulyan", "geomed", "cclip",
          "bucket2+median", "bucket2+trimmed_mean"]


@pytest.mark.parametrize("spec", ROBUST)
def test_robust_rules_resist_far_outliers(spec):
    rng = np.random.default_rng(0)
    center = rng.normal(size=50)
    honest = center + 0.1 * rng.normal(size=(16, 50))
    byz = np.full((4, 50), 1e6)
    agg = make_aggregator(spec)
    out = agg(np.vstack([honest, byz])[rng.permutation(20)], ctx(f=4))
    assert np.linalg.norm(out - center) < 1.0


def test_mean_is_not_robust():
    X = np.vstack([np.zeros((9, 3)), np.full((1, 3), 1e6)])
    assert np.linalg.norm(Mean()(X, ctx(f=1))) > 1e4


def test_krum_selects_an_honest_point():
    rng = np.random.default_rng(1)
    honest = rng.normal(size=(8, 10))
    byz = rng.normal(loc=50.0, size=(3, 10))
    X = np.vstack([honest, byz])
    c = ctx(f=3)
    out = Krum()(X, c)
    assert c.info["krum_selected"] < 8 and np.any(np.all(out == honest, axis=1))


def test_geometric_median_minimises_sum_of_distances():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(15, 4)) * np.array([1.0, 5.0, 0.2, 3.0])
    z = GeometricMedian(max_iter=1000, tol=1e-12)(X, ctx())
    obj = lambda p: np.linalg.norm(X - p, axis=1).sum()  # noqa: E731
    ref = optimize.minimize(obj, X.mean(axis=0), method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
    assert obj(z) <= ref.fun + 1e-6


def test_fltrust_zero_trust_for_opposite_updates():
    g0 = np.array([1.0, 0.0])
    X = np.array([[2.0, 0.1], [-5.0, 0.0], [3.0, -0.1]])
    c = ctx(server_update=g0)
    out = FLTrust()(X, c)
    assert c.info["fltrust_trust"][1] == 0.0
    assert out[0] > 0 and np.linalg.norm(out) <= np.linalg.norm(g0) + 1e-12


def test_bucketing_preserves_consensus():
    X = np.tile(np.arange(5.0), (10, 1))
    np.testing.assert_allclose(Bucketing(CoordinateMedian(), 3)(X, ctx(f=2)), np.arange(5.0))


def test_nonfinite_updates_are_dropped():
    X = np.array([[1.0, 1.0], [np.nan, 0.0], [3.0, 3.0]])
    c = ctx()
    np.testing.assert_allclose(Mean()(X, c), [2.0, 2.0])
    assert c.info["nonfinite_rejected"] == [1] and c.info["index_map"] == [0, 2]


def test_factory_parsing_and_validation():
    assert make_aggregator("ncf+bucket2+cclip").name == "ncf+bucket2+cclip"
    with pytest.raises(ValueError):
        make_aggregator("bucket2+ncf+mean")
    with pytest.raises(ValueError):
        make_aggregator("nonsense")
    with pytest.raises(ValueError):
        make_aggregator("foo+mean")


# ----------------------------------------------------------- noise filter
D, S, R = 20_000, 0.01, 0.3


def dp_updates(rng, n, signal_scale=0.2):
    """Honest DP updates: shared signal + heterogeneity (norm ≤ R) + N(0, S²I)."""
    common = rng.normal(size=D)
    common *= signal_scale / np.linalg.norm(common)
    het = rng.normal(size=(n, D))
    het *= (0.5 * (R - signal_scale)) / np.linalg.norm(het, axis=1, keepdims=True)
    return common + het + rng.normal(0.0, S, size=(n, D))


def ncf_ctx(f=4, seed=0):
    return ctx(f=f, seed=seed, dp_noise_std=S, dp_signal_bound=R)


def test_ncf_is_identity_without_dp():
    X = np.random.default_rng(0).normal(size=(10, 5))
    np.testing.assert_allclose(NoiseConsistencyFilter(Mean())(X, ctx()), X.mean(axis=0))


@pytest.mark.parametrize("mode", ["heuristic", "rigorous"])
def test_ncf_never_rejects_honest_dp_updates(mode):
    rng = np.random.default_rng(3)
    rejected = 0
    for trial in range(30):
        c = ncf_ctx(seed=trial)
        NoiseConsistencyFilter(Mean(), lower_test=mode)(dp_updates(rng, 20), c)
        rejected += len(c.info["ncf_rejected_energy"]) + len(c.info["ncf_rejected_duplicate"])
    assert rejected == 0


@pytest.mark.parametrize("attack", [ALIE(), IPM(0.1), MinMax()])
def test_ncf_neutralises_average_based_attacks(attack):
    rng = np.random.default_rng(4)
    honest = dp_updates(rng, 16)
    mal = attack.craft(honest, None, AttackContext(20, 4, 10, S), rng)
    X = np.vstack([honest, mal])
    c = ncf_ctx()
    NoiseConsistencyFilter(Mean())(X, c)
    rejected = set(c.info["ncf_rejected_energy"]) | set(c.info["ncf_rejected_duplicate"])
    assert not rejected & set(range(16)), "an honest client was rejected"
    assert len(set(range(16, 20)) - rejected) <= 1, "more than one colluding vote survived"


def test_ncf_upper_test_rejects_scaled_updates():
    rng = np.random.default_rng(5)
    honest = dp_updates(rng, 16)
    X = np.vstack([honest, 10.0 * honest[:4]])
    c = ncf_ctx()
    NoiseConsistencyFilter(Mean())(X, c)
    assert sorted(c.info["ncf_rejected_energy"]) == [16, 17, 18, 19]


def test_exact_copies_cannot_suppress_an_honest_client():
    rng = np.random.default_rng(6)
    honest = dp_updates(rng, 16)
    X = np.vstack([honest, np.tile(honest[0], (4, 1))])  # attackers copy client 0
    c = ncf_ctx()
    out = NoiseConsistencyFilter(Mean())(X, c)
    # the 5-clique {0,16,17,18,19} loses two matched pairs; the survivor equals x_0 either way
    assert len(c.info["ncf_rejected_duplicate"]) == 4
    np.testing.assert_allclose(out, honest.mean(axis=0), atol=1e-12)


def test_bridge_vector_cannot_collapse_the_federation():
    """A vector near *every* honest update (mean + 0.92·noise) is a hub of the too-close graph.

    Transitive merging would collapse all 17 updates into one vote; matching removes the
    bridge plus at most one honest update.
    """
    rng = np.random.default_rng(8)
    honest = dp_updates(rng, 16)
    bridge = honest.mean(axis=0) + rng.normal(0.0, S * np.sqrt(0.92), size=D)
    X = np.vstack([honest, bridge])
    flt = NoiseConsistencyFilter(Mean())
    th = flt.thresholds(17, D, S, R)
    hub_degree = int((np.linalg.norm(honest - bridge, axis=1) < th["pair"]).sum())
    assert hub_degree >= 12, "test setup: the bridge should be close to most honest updates"
    c = ncf_ctx(f=1)
    flt(X, c)
    rejected = set(c.info["ncf_rejected_energy"]) | set(c.info["ncf_rejected_duplicate"])
    assert 16 in rejected and len(rejected - {16}) <= 1


@pytest.mark.parametrize("seed", range(5))
def test_collusion_step_removes_at_most_one_honest_per_byzantine(seed):
    """Random mixtures of exact copies, near copies and bridges: honest removals ≤ Byzantine removals."""
    rng = np.random.default_rng(100 + seed)
    honest = dp_updates(rng, 14)
    byz = []
    for _ in range(6):
        kind = rng.integers(3)
        if kind == 0:
            byz.append(honest[rng.integers(14)].copy())
        elif kind == 1:
            byz.append(0.5 * honest[rng.integers(14)] + rng.normal(0, S * np.sqrt(0.75), D))
        else:
            byz.append(honest.mean(0) + rng.normal(0, S * np.sqrt(0.92), D))
    X = np.vstack([honest, np.array(byz)])
    c = ncf_ctx(f=6, seed=seed)
    NoiseConsistencyFilter(Mean())(X, c)
    dup = set(c.info["ncf_rejected_duplicate"])
    assert len({i for i in dup if i < 14}) <= len({i for i in dup if i >= 14})
    assert not {i for i in c.info["ncf_rejected_energy"] if i < 14}


def test_closest_first_matching_is_maximal_and_pairs_twins_first():
    from fedshield.aggregators import closest_first_maximal_matching
    rng = np.random.default_rng(0)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if rng.random() < 0.4]
    m = closest_first_maximal_matching(edges, rng.random(len(edges)), rng)
    used = [v for e in m for v in e]
    assert len(used) == len(set(used))                      # a matching
    assert all(i in used or j in used for i, j in edges)    # maximal
    # star around honest 0 plus an identical twin pair (1, 2) at distance 0: the twins are matched together
    edges = [(0, 1), (0, 2), (1, 2)]
    assert closest_first_maximal_matching(edges, np.array([1.0, 1.0, 0.0]), rng) == [(1, 2)]


def test_identical_colluders_near_honest_updates_cost_no_honest_vote():
    """Min-Sum-like colluders (identical, close to many honest updates) are removed among themselves."""
    rng = np.random.default_rng(9)
    honest = dp_updates(rng, 16)
    mal = honest.mean(0) + rng.normal(0.0, S * np.sqrt(0.92), size=D)   # close to most honest updates
    X = np.vstack([honest, np.tile(mal, (4, 1))])
    c = ncf_ctx()
    NoiseConsistencyFilter(Mean())(X, c)
    assert sorted(c.info["ncf_rejected_duplicate"]) == [16, 17, 18, 19]


def test_noise_mimicry_evades_the_filter_documented_limitation():
    rng = np.random.default_rng(7)
    honest = dp_updates(rng, 16)
    mal = NoiseMimicry(ALIE()).craft(honest, None, AttackContext(20, 4, 10, S), rng)
    c = ncf_ctx()
    NoiseConsistencyFilter(Mean())(np.vstack([honest, mal]), c)
    assert not set(c.info["ncf_rejected_energy"]) and not set(c.info["ncf_rejected_duplicate"])


def test_ncf_thresholds_order():
    th = NoiseConsistencyFilter(Mean(), lower_test="rigorous").thresholds(20, D, S, R)
    th_h = NoiseConsistencyFilter(Mean(), lower_test="heuristic").thresholds(20, D, S, R)
    assert th["lower"] < th_h["lower"] < S * math.sqrt(D) < th["upper"]
    assert th["pair"] < th_h["pair"] < math.sqrt(2 * D) * S
