import numpy as np
import pytest

from fedshield.models import MLP


def _numerical_grad(model, params, X, y, eps=1e-6):
    g = np.zeros_like(params)
    for i in range(len(params)):
        p_plus, p_minus = params.copy(), params.copy()
        p_plus[i] += eps
        p_minus[i] -= eps
        g[i] = (model.evaluate(p_plus, X, y)[0] - model.evaluate(p_minus, X, y)[0]) / (2 * eps)
    return g


@pytest.mark.parametrize("activation", ["relu", "tanh"])
@pytest.mark.parametrize("sizes", [(5, 3), (5, 7, 3), (4, 6, 5, 3)])
def test_gradient_matches_finite_differences(activation, sizes):
    rng = np.random.default_rng(0)
    model = MLP(sizes, activation)
    # random (non-zero) biases keep ReLU pre-activations away from the kink at exactly 0,
    # where finite differences measure the average of the one-sided derivatives
    params = model.init_params(rng) + 0.1 * rng.normal(size=model.num_params)
    X = rng.normal(size=(9, sizes[0]))
    y = rng.integers(0, sizes[-1], size=9)
    _, grad = model.loss_and_grad(params, X, y)
    np.testing.assert_allclose(grad, _numerical_grad(model, params, X, y), rtol=1e-4, atol=1e-7)


def test_per_example_norm_trick_matches_explicit_gradients():
    rng = np.random.default_rng(1)
    model = MLP((6, 8, 4), "relu")
    params = model.init_params(rng)
    X, y = rng.normal(size=(12, 6)), rng.integers(0, 4, size=12)
    explicit = model.per_example_gradients(params, X, y)
    _, inputs, deltas = model._per_example_terms(params, X, y)
    np.testing.assert_allclose(model.per_example_grad_norms(inputs, deltas),
                               np.linalg.norm(explicit, axis=1), rtol=1e-10)
    # mean of per-example gradients == batch gradient
    np.testing.assert_allclose(explicit.mean(axis=0), model.loss_and_grad(params, X, y)[1], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("clip", [1e-3, 0.5, 1e3])
def test_clipped_gradient_sum_matches_explicit_clipping(clip):
    rng = np.random.default_rng(2)
    model = MLP((6, 8, 4), "tanh")
    params = model.init_params(rng)
    X, y = rng.normal(size=(10, 6)), rng.integers(0, 4, size=10)
    explicit = model.per_example_gradients(params, X, y)
    norms = np.linalg.norm(explicit, axis=1, keepdims=True)
    expected = (explicit * np.minimum(1.0, clip / norms)).sum(axis=0)
    got, got_norms = model.clipped_gradient_sum(params, X, y, clip)
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)
    assert np.all(np.linalg.norm(explicit * np.minimum(1.0, clip / norms), axis=1) <= clip * (1 + 1e-9))
    np.testing.assert_allclose(got_norms, norms.ravel())


def test_empty_batch_and_shape_validation():
    model = MLP((3, 2))
    params = np.zeros(model.num_params)
    s, norms = model.clipped_gradient_sum(params, np.zeros((0, 3)), np.zeros(0, dtype=int), 1.0)
    assert np.all(s == 0) and norms.size == 0
    with pytest.raises(ValueError):
        model.layers(np.zeros(model.num_params + 1))
    with pytest.raises(ValueError):
        MLP((3,))
    with pytest.raises(ValueError):
        MLP((3, 2), activation="sigmoid")


def test_gradient_descent_learns_separable_problem():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)  # XOR-like: needs the hidden layer
    model = MLP((2, 16, 2), "tanh")
    params = model.init_params(rng)
    for _ in range(1500):
        params -= 0.5 * model.loss_and_grad(params, X, y)[1]
    assert model.evaluate(params, X, y)[1] > 0.95
