"""PyTorch MLPs with a scikit-learn interface (the "ANN" algorithm).

Architecture: input -> [Linear(neurons) -> activation -> Dropout] x config.ANN["hidden_layers"] -> Linear(1).
Weights and biases ~ N(0, config.ANN["init_std"]); `l2` penalises hidden-layer weights.
Training keeps an inner validation split (config.ANN["validation_fraction"]) for early stopping
with patience config.ANN["patience"] and restores the best epoch.
"""
from __future__ import annotations

import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from . import config


def _torch():
    try:
        import torch
    except ImportError as e:
        raise ImportError("the ANN needs `pip install 'pemwe-ml[ann]'`") from e
    torch.set_num_threads(1)   # small networks; searches parallelise across processes
    return torch


class _MLP(BaseEstimator):
    def __init__(self, neurons=200, dropout=0.0, l2=0.0, lr=1e-3, epochs=200, batch_size=32, activation="relu"):
        self.neurons = neurons
        self.dropout = dropout
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation

    def _build(self, n_in):
        nn = _torch().nn
        act = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "softsign": nn.Softsign}[self.activation]
        layers, d = [], n_in
        for _ in range(int(config.ANN["hidden_layers"])):
            lin = nn.Linear(d, int(self.neurons))
            nn.init.normal_(lin.weight, 0.0, config.ANN["init_std"])
            nn.init.normal_(lin.bias, 0.0, config.ANN["init_std"])
            layers += [lin, act(), nn.Dropout(self.dropout)]
            d = int(self.neurons)
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def _train(self, X, y, loss_fn, optimizer):
        torch = _torch()
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        y = torch.from_numpy(np.asarray(y, dtype=np.float32).reshape(-1, 1))
        n = len(X)
        perm = np.random.permutation(n)
        n_val = int(round(config.ANN["validation_fraction"] * n)) if n >= 20 else 0
        val, tr = perm[:n_val], perm[n_val:]
        net = self._build(X.shape[1])
        opt = optimizer(net.parameters(), lr=self.lr)
        hidden = [m for m in net if isinstance(m, torch.nn.Linear)][:-1]
        best, best_state, wait = np.inf, None, 0
        for _ in range(int(self.epochs)):
            net.train()
            order = np.random.permutation(tr)
            for i in range(0, len(order), int(self.batch_size)):
                idx = order[i:i + int(self.batch_size)]
                opt.zero_grad()
                loss = loss_fn(net(X[idx]), y[idx])
                if self.l2:
                    loss = loss + self.l2 * sum((m.weight ** 2).sum() for m in hidden)
                loss.backward()
                opt.step()
            if n_val:
                net.eval()
                with torch.no_grad():
                    v = loss_fn(net(X[val]), y[val]).item()
                if v < best:
                    best, best_state, wait = v, copy.deepcopy(net.state_dict()), 0
                else:
                    wait += 1
                    if wait >= config.ANN["patience"]:
                        break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        self.n_features_in_ = X.shape[1]
        return self

    def _forward(self, X):
        torch = _torch()
        self.net_.eval()
        with torch.no_grad():
            return self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32))).numpy().ravel()


class TorchMLPRegressor(RegressorMixin, _MLP):
    """MLP regressor: Adam(lr), MSE on the standardised target."""

    def fit(self, X, y):
        torch = _torch()
        y = np.asarray(y, dtype=float).ravel()
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std()) or 1.0
        return self._train(X, (y - self.y_mean_) / self.y_std_, torch.nn.MSELoss(), torch.optim.Adam)

    def predict(self, X):
        return self._forward(X) * self.y_std_ + self.y_mean_


class TorchMLPClassifier(ClassifierMixin, _MLP):
    """Binary MLP classifier: RMSprop(lr), binary cross-entropy, sigmoid output."""

    def fit(self, X, y):
        torch = _torch()
        y = np.asarray(y).ravel().astype(int)
        self.classes_ = np.array([0, 1])
        return self._train(X, y, torch.nn.BCEWithLogitsLoss(), torch.optim.RMSprop)

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self._forward(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
