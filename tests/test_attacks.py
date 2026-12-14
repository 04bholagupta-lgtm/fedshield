import numpy as np
import pytest
from scipy.stats import norm

from fedshield.attacks import (
    ALIE,
    IPM,
    AttackContext,
    GaussianAttack,
    LabelFlip,
    MinMax,
    MinSum,
    NoiseMimicry,
    SignFlip,
    make_attack,
    pairwise_sq_dists,
)

CTX = AttackContext(num_clients=20, num_byzantine=4, num_classes=10, dp_noise_std=0.05)


@pytest.fixture
def honest():
    return np.random.default_rng(0).normal(loc=0.3, size=(16, 40))


def test_pairwise_sq_dists(honest):
    brute = ((honest[:, None, :] - honest[None, :, :]) ** 2).sum(-1)
    np.testing.assert_allclose(pairwise_sq_dists(honest), brute, atol=1e-9)


def test_alie_matches_paper_formula(honest):
    assert ALIE.z_max(20, 4) == pytest.approx(norm.ppf(13 / 20))
    mal = ALIE().craft(honest, None, CTX, np.random.default_rng(0))
    assert mal.shape == (4, 40)
    np.testing.assert_allclose(mal[0], honest.mean(0) - norm.ppf(0.65) * honest.std(0))
    assert np.all(mal == mal[0])


def test_ipm_signflip_labelflip(honest):
    np.testing.assert_allclose(IPM(0.5).craft(honest, None, CTX, None)[0], -0.5 * honest.mean(0))
    own = honest[:4]
    np.testing.assert_allclose(SignFlip(2.0).craft(honest, own, CTX, None), -2.0 * own)
    np.testing.assert_array_equal(LabelFlip().poison_labels(np.arange(10), 10), np.arange(10)[::-1])


def test_gaussian_attack_scale(honest):
    mal = GaussianAttack(scale=10.0).craft(honest, None, CTX, np.random.default_rng(1))
    assert mal.shape == (4, 40)
    assert mal.std() == pytest.approx(10 * honest.std(0).mean(), rel=0.2)


@pytest.mark.parametrize("perturbation", ["std", "unit", "sign"])
def test_minmax_is_feasible_and_maximal(honest, perturbation):
    atk = MinMax(perturbation)
    m = atk.craft(honest, None, CTX, None)[0]
    budget = pairwise_sq_dists(honest).max()
    assert pairwise_sq_dists(m[None], honest).max() <= budget * (1 + 1e-9)
    # pushing a bit further along the same direction must violate the constraint
    mu = honest.mean(0)
    p = atk._direction(honest)
    gamma = np.dot(m - mu, p) / np.dot(p, p)
    assert gamma > 0
    assert pairwise_sq_dists((mu + 1.01 * gamma * p)[None], honest).max() > budget


def test_minsum_is_feasible(honest):
    m = MinSum().craft(honest, None, CTX, None)[0]
    assert pairwise_sq_dists(m[None], honest).sum() <= pairwise_sq_dists(honest).sum(1).max() * (1 + 1e-9)


def test_noise_mimicry_adds_exact_scale(honest):
    rng = np.random.default_rng(2)
    big = np.random.default_rng(3).normal(size=(16, 50_000))
    base = ALIE().craft(big, None, CTX, rng)
    mim = NoiseMimicry(ALIE()).craft(big, None, CTX, np.random.default_rng(2))
    assert (mim - base).std() == pytest.approx(CTX.dp_noise_std, rel=0.02)
    assert not np.allclose(mim[0], mim[1])


def test_factory():
    assert make_attack("alie+mimic").name == "alie+mimic"
    assert make_attack("ipm", epsilon=0.2).epsilon == 0.2
    with pytest.raises(ValueError):
        make_attack("nope")
