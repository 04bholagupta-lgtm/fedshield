import math

import numpy as np
import pytest
from scipy import integrate, optimize
from scipy.stats import norm

from fedshield.privacy import (
    DEFAULT_ORDERS,
    RDPAccountant,
    calibrate_noise_multiplier,
    compute_epsilon,
    rdp_sampled_gaussian,
)


@pytest.mark.parametrize("sigma", [0.5, 1.0, 3.0])
def test_full_batch_reduces_to_gaussian_mechanism(sigma):
    orders = [2, 3, 10, 50]
    np.testing.assert_allclose(rdp_sampled_gaussian(1.0, sigma, orders), np.array(orders) / (2 * sigma ** 2))


@pytest.mark.parametrize("q,sigma,alpha", [(0.01, 1.0, 2), (0.1, 0.8, 5), (0.3, 2.0, 12), (0.05, 1.5, 32)])
def test_closed_form_matches_numerical_integration(q, sigma, alpha):
    """A_α = E_{z~N(0,σ²)}[((1-q) + q·μ1(z)/μ0(z))^α] with μ1 = N(1, σ²)."""
    def integrand(z):  # evaluated in log-space: the mass of the k=α term sits near z ≈ α
        log_mix = np.logaddexp(np.log1p(-q), np.log(q) + (2 * z - 1) / (2 * sigma ** 2))
        return np.exp(norm.logpdf(z, scale=sigma) + alpha * log_mix)

    lo, hi = -40 * sigma, alpha + 40 * sigma
    a_num, _ = integrate.quad(integrand, lo, hi, limit=1000, points=[0.0, 0.5, 1.0, alpha / 2, alpha],
                              epsabs=0, epsrel=1e-10)
    expected = math.log(a_num) / (alpha - 1)
    got = rdp_sampled_gaussian(q, sigma, [alpha])[0]
    assert got == pytest.approx(expected, rel=1e-6)


def test_monotonicity():
    base = compute_epsilon(0.01, 1.0, 1000, 1e-5)
    assert compute_epsilon(0.01, 1.5, 1000, 1e-5) < base       # more noise
    assert compute_epsilon(0.01, 1.0, 2000, 1e-5) > base       # more steps
    assert compute_epsilon(0.02, 1.0, 1000, 1e-5) > base       # higher sampling rate
    assert compute_epsilon(0.01, 1.0, 1000, 1e-3) < base       # looser delta


def _exact_gaussian_epsilon(sigma, delta):
    """Tight (ε, δ) of the Gaussian mechanism with sensitivity 1 (Balle & Wang, 2018)."""
    def delta_of_eps(eps):
        return norm.cdf(-eps * sigma + 1 / (2 * sigma)) - math.exp(eps) * norm.cdf(-eps * sigma - 1 / (2 * sigma))
    return optimize.brentq(lambda e: delta_of_eps(e) - delta, 0.0, 500.0)


@pytest.mark.parametrize("sigma", [0.7, 1.0, 2.0, 5.0])
def test_rdp_bound_is_sound_and_reasonably_tight(sigma):
    delta = 1e-5
    exact = _exact_gaussian_epsilon(sigma, delta)
    rdp_eps = compute_epsilon(1.0, sigma, 1, delta)
    assert rdp_eps >= exact - 1e-9          # a valid upper bound
    assert rdp_eps <= 1.5 * exact           # and not vacuous


def test_accountant_composes_additively():
    acc = RDPAccountant()
    acc.step(0.02, 1.1, 300)
    acc.step(0.02, 1.1, 700)
    assert acc.steps == 1000
    assert acc.get_epsilon(1e-5) == pytest.approx(compute_epsilon(0.02, 1.1, 1000, 1e-5))
    assert RDPAccountant().get_epsilon(1e-5) == 0.0


@pytest.mark.parametrize("target", [0.5, 2.0, 8.0])
def test_calibration_hits_target(target):
    q, steps, delta = 0.01, 2000, 1e-5
    sigma = calibrate_noise_multiplier(target, delta, q, steps)
    assert compute_epsilon(q, sigma, steps, delta) <= target
    assert compute_epsilon(q, sigma * 0.98, steps, delta) > target * 0.97


def test_edge_cases_and_validation():
    assert compute_epsilon(0.0, 1.0, 100, 1e-5) == 0.0
    assert compute_epsilon(0.5, 1.0, 0, 1e-5) == 0.0
    assert np.all(np.isinf(rdp_sampled_gaussian(0.5, 0.0, [2, 3])))
    # very small noise and large orders must not overflow to NaN
    assert np.all(np.isfinite(rdp_sampled_gaussian(0.1, 0.3, DEFAULT_ORDERS)))
    with pytest.raises(ValueError):
        rdp_sampled_gaussian(1.5, 1.0)
    with pytest.raises(ValueError):
        rdp_sampled_gaussian(0.1, 1.0, [1.5])
    with pytest.raises(ValueError):
        compute_epsilon(0.1, 1.0, 10, 0.0)
