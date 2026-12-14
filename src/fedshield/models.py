"""Pure-NumPy multilayer perceptron with a flat parameter vector.

Federated learning and DP-SGD both operate naturally on *flat* parameter
vectors (aggregation, clipping, noise), so the model stores nothing: every
method receives the flat ``params`` array explicitly.

The key primitive for differential privacy is :meth:`MLP.clipped_gradient_sum`,
which computes the sum of *per-example* clipped gradients **without
materialising one gradient per example**.  For a dense layer the per-example
weight gradient is the outer product ``a_i ⊗ δ_i`` of the layer input and the
back-propagated error, so its squared Frobenius norm factorises as
``||a_i||² · ||δ_i||²`` (Goodfellow, 2015, "Efficient per-example gradient
computations").  Clipping then reduces to re-weighting the rows of the error
matrices before the usual batched matrix products.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_ACTIVATIONS = ("relu", "tanh")


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise log-softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class MLP:
    """Fully connected network ``d -> h_1 -> ... -> h_k -> C`` with softmax output.

    ``layer_sizes=(d, C)`` gives multinomial logistic regression.
    """

    def __init__(self, layer_sizes: Sequence[int], activation: str = "relu") -> None:
        sizes = tuple(int(s) for s in layer_sizes)
        if len(sizes) < 2 or any(s <= 0 for s in sizes):
            raise ValueError(f"layer_sizes must have >= 2 positive entries, got {layer_sizes}")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {_ACTIVATIONS}, got {activation!r}")
        self.layer_sizes = sizes
        self.activation = activation
        self._slices: list[tuple[slice, tuple[int, int], slice]] = []
        offset = 0
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            w = slice(offset, offset + fan_in * fan_out)
            offset += fan_in * fan_out
            b = slice(offset, offset + fan_out)
            offset += fan_out
            self._slices.append((w, (fan_in, fan_out), b))
        self.num_params = offset

    # ------------------------------------------------------------------ params
    @property
    def num_layers(self) -> int:
        return len(self._slices)

    @property
    def num_classes(self) -> int:
        return self.layer_sizes[-1]

    def init_params(self, rng: np.random.Generator) -> np.ndarray:
        """He (ReLU) / Glorot (tanh) initialisation, zero biases."""
        params = np.zeros(self.num_params)
        for w, (fan_in, fan_out), _ in self._slices:
            if self.activation == "relu":
                std = np.sqrt(2.0 / fan_in)
            else:
                std = np.sqrt(2.0 / (fan_in + fan_out))
            params[w] = rng.normal(0.0, std, size=fan_in * fan_out)
        return params

    def layers(self, params: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Views ``(W, b)`` into the flat parameter vector (no copies)."""
        if params.shape != (self.num_params,):
            raise ValueError(f"expected params of shape ({self.num_params},), got {params.shape}")
        return [(params[w].reshape(shape), params[b]) for w, shape, b in self._slices]

    # ----------------------------------------------------------------- forward
    def _act(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(z, 0.0) if self.activation == "relu" else np.tanh(z)

    def _act_grad(self, z: np.ndarray, h: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0.0).astype(z.dtype)
        return 1.0 - h * h

    def _forward(self, params: np.ndarray, X: np.ndarray):
        layers = self.layers(params)
        inputs: list[np.ndarray] = []
        preacts: list[np.ndarray] = []
        h = X
        for idx, (W, b) in enumerate(layers):
            inputs.append(h)
            z = h @ W + b
            if idx < len(layers) - 1:
                preacts.append(z)
                h = self._act(z)
            else:
                h = z
        return h, inputs, preacts, layers

    def logits(self, params: np.ndarray, X: np.ndarray) -> np.ndarray:
        return self._forward(params, X)[0]

    def predict(self, params: np.ndarray, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.logits(params, X), axis=1)

    def evaluate(self, params: np.ndarray, X: np.ndarray, y: np.ndarray,
                 batch_size: int = 4096) -> tuple[float, float]:
        """Return ``(mean cross-entropy, accuracy)``; non-finite params give (inf, acc)."""
        total_loss, correct = 0.0, 0
        with np.errstate(all="ignore"):
            for start in range(0, len(y), batch_size):
                xb, yb = X[start:start + batch_size], y[start:start + batch_size]
                logp = log_softmax(self.logits(params, xb))
                total_loss += -logp[np.arange(len(yb)), yb].sum()
                correct += int((np.argmax(logp, axis=1) == yb).sum())
        loss = total_loss / len(y)
        return (float(loss) if np.isfinite(loss) else float("inf")), correct / len(y)

    # ---------------------------------------------------------------- backward
    def _per_example_terms(self, params: np.ndarray, X: np.ndarray, y: np.ndarray):
        """Back-propagate the *per-example* (unaveraged) loss.

        Returns ``(losses, inputs, deltas)`` where, for layer ``l`` and example
        ``i``, the gradient of ``loss_i`` is ``outer(inputs[l][i], deltas[l][i])``
        for the weights and ``deltas[l][i]`` for the bias.
        """
        y = np.asarray(y)
        logits, inputs, preacts, layers = self._forward(params, X)
        logp = log_softmax(logits)
        losses = -logp[np.arange(len(y)), y]
        delta = np.exp(logp)
        delta[np.arange(len(y)), y] -= 1.0
        deltas: list[np.ndarray] = [delta]
        for l in range(len(layers) - 1, 0, -1):
            W = layers[l][0]
            z = preacts[l - 1]
            h = inputs[l]
            delta = (delta @ W.T) * self._act_grad(z, h)
            deltas.append(delta)
        deltas.reverse()
        return losses, inputs, deltas

    def _weighted_grad(self, inputs, deltas, coeffs: np.ndarray) -> np.ndarray:
        """Assemble ``sum_i coeffs[i] * grad(loss_i)`` as a flat vector."""
        grad = np.empty(self.num_params)
        for (w, _shape, b), a, d in zip(self._slices, inputs, deltas):
            scaled = d * coeffs[:, None]
            grad[w] = (a.T @ scaled).ravel()
            grad[b] = scaled.sum(axis=0)
        return grad

    def per_example_grad_norms(self, inputs, deltas) -> np.ndarray:
        """L2 norm of every per-example gradient, via ``||a⊗δ||² = ||a||²||δ||²``."""
        sq = np.zeros(deltas[0].shape[0])
        for a, d in zip(inputs, deltas):
            sq += (np.einsum("ij,ij->i", a, a) + 1.0) * np.einsum("ij,ij->i", d, d)
        return np.sqrt(sq)

    def loss_and_grad(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        """Mean cross-entropy and its gradient."""
        if len(y) == 0:
            return 0.0, np.zeros(self.num_params)
        losses, inputs, deltas = self._per_example_terms(params, X, y)
        coeffs = np.full(len(y), 1.0 / len(y))
        return float(losses.mean()), self._weighted_grad(inputs, deltas, coeffs)

    def clipped_gradient_sum(self, params: np.ndarray, X: np.ndarray, y: np.ndarray,
                             clip_norm: float) -> tuple[np.ndarray, np.ndarray]:
        """``sum_i clip(grad_i, clip_norm)`` and the unclipped per-example norms.

        ``clip(g, C) = g * min(1, C / ||g||)``, as in DP-SGD (Abadi et al., 2016).
        """
        if clip_norm <= 0:
            raise ValueError("clip_norm must be positive")
        if len(y) == 0:
            return np.zeros(self.num_params), np.zeros(0)
        _, inputs, deltas = self._per_example_terms(params, X, y)
        norms = self.per_example_grad_norms(inputs, deltas)
        coeffs = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
        return self._weighted_grad(inputs, deltas, coeffs), norms

    def per_example_gradients(self, params: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Explicit ``(B, num_params)`` per-example gradients (testing / small batches only)."""
        _, inputs, deltas = self._per_example_terms(params, X, y)
        out = np.empty((len(y), self.num_params))
        for i in range(len(y)):
            e = np.zeros(len(y))
            e[i] = 1.0
            out[i] = self._weighted_grad(inputs, deltas, e)
        return out
