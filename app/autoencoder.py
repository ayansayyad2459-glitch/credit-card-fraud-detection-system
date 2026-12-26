"""A small autoencoder written in NumPy.

Why not PyTorch? The network is tiny (input -> hidden -> bottleneck ->
hidden -> output), so NumPy is enough, training takes seconds on a CPU, and
the project stays light enough for an old laptop. The maths is the same
either way: compress the input through a narrow bottleneck and try to
reconstruct it. Standardised inputs are clipped to +/-5 sigma so rare
one-hot categories do not dominate the reconstruction error.

The autoencoder is trained ONLY on normal transactions. It learns what
"normal" looks like, so a fraudulent transaction reconstructs badly and gets
a high reconstruction error. That makes it an unsupervised anomaly detector:
it can flag fraud patterns it has never seen labelled examples of.
"""

from __future__ import annotations

import numpy as np


class Autoencoder:
    def __init__(self, input_dim: int, hidden_dim: int = 12,
                 bottleneck_dim: int = 5, seed: int = 42):
        rng = np.random.default_rng(seed)
        dims = [input_dim, hidden_dim, bottleneck_dim, hidden_dim, input_dim]
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))  # Xavier init
            self.weights.append(rng.uniform(-limit, limit, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.mean_ = np.zeros(input_dim)
        self.std_ = np.ones(input_dim)

    # -- forward / backward -------------------------------------------------
    def _forward(self, x: np.ndarray):
        activations = [x]
        a = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            a = np.tanh(z) if i < len(self.weights) - 1 else z
            activations.append(a)
        return activations

    def fit(self, x: np.ndarray, epochs: int = 60, batch_size: int = 256,
            lr: float = 0.005, seed: int = 42) -> list[float]:
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0) + 1e-8
        xs = np.clip((x - self.mean_) / self.std_, -5, 5)

        rng = np.random.default_rng(seed)
        # Adam state
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        step = 0
        history = []

        for _ in range(epochs):
            order = rng.permutation(len(xs))
            epoch_loss, batches = 0.0, 0
            for start in range(0, len(xs), batch_size):
                batch = xs[order[start:start + batch_size]]
                acts = self._forward(batch)
                error = acts[-1] - batch
                epoch_loss += float(np.mean(error ** 2))
                batches += 1

                grad = (2.0 / batch.size) * error
                step += 1
                for i in reversed(range(len(self.weights))):
                    grad_w = acts[i].T @ grad
                    grad_b = grad.sum(axis=0)
                    if i > 0:
                        grad_prev = (grad @ self.weights[i].T) * (1 - acts[i] ** 2)
                    # Adam update
                    for params, grads, ms, vs in (
                            (self.weights, grad_w, m_w, v_w),
                            (self.biases, grad_b, m_b, v_b)):
                        ms[i] = 0.9 * ms[i] + 0.1 * grads
                        vs[i] = 0.999 * vs[i] + 0.001 * grads ** 2
                        m_hat = ms[i] / (1 - 0.9 ** step)
                        v_hat = vs[i] / (1 - 0.999 ** step)
                        params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                    if i > 0:
                        grad = grad_prev
            history.append(epoch_loss / max(batches, 1))
        return history

    def reconstruction_error(self, x: np.ndarray) -> np.ndarray:
        xs = np.clip((x - self.mean_) / self.std_, -5, 5)
        recon = self._forward(xs)[-1]
        return np.mean((recon - xs) ** 2, axis=1)

    # -- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        data = {"mean": self.mean_, "std": self.std_}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            data[f"W{i}"] = w
            data[f"b{i}"] = b
        np.savez(path, **data)

    @classmethod
    def load(cls, path: str) -> "Autoencoder":
        data = np.load(path)
        layers = sorted(int(k[1:]) for k in data.files if k.startswith("W"))
        obj = cls.__new__(cls)
        obj.weights = [data[f"W{i}"] for i in layers]
        obj.biases = [data[f"b{i}"] for i in layers]
        obj.mean_ = data["mean"]
        obj.std_ = data["std"]
        return obj
