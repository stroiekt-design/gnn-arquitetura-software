"""Redes neurais de grafos em NumPy puro (propagação direta e retropropagação escritas à mão).

`GCN` implementa Kipf & Welling (2017): Z = Â · ReLU(Â X W0) · W1, com
Â = D^-1/2 (A + I) D^-1/2. Com `adj=None`, Â = I e o modelo vira exatamente um MLP de duas
camadas: a ablação "grafo vs. sem grafo" muda só a propagação, nunca a arquitetura.
`SGC` (Wu et al., 2019) pré-computa Â^K X e treina uma regressão softmax.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def normalize_adjacency(edges: list[tuple[int, int]], n: int, directed: bool = False, self_loops: bool = True) -> sp.csr_matrix:
    """Â = D^-1/2 (A + I) D^-1/2. Por padrão trata as dependências como não direcionadas."""
    if edges:
        rows, cols = zip(*edges)
        a = sp.coo_matrix((np.ones(len(edges)), (rows, cols)), shape=(n, n)).tocsr()
    else:
        a = sp.csr_matrix((n, n))
    if not directed:
        a = a.maximum(a.T)
    a.data[:] = 1.0
    if self_loops:
        a = a + sp.eye(n, format="csr")
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, deg ** -0.5, 0.0)
    d = sp.diags(inv_sqrt)
    return (d @ a @ d).tocsr()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def glorot(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 0.01, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


class GCN:
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, dropout: float = 0.5, weight_decay: float = 5e-4,
                 lr: float = 0.01, epochs: int = 300, patience: int = 40, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w0, self.w1 = glorot(rng, in_dim, hidden), glorot(rng, hidden, n_classes)
        self.dropout, self.wd, self.lr, self.epochs, self.patience = dropout, weight_decay, lr, epochs, patience
        self.rng = np.random.default_rng(seed + 1)
        self.history: list[float] = []

    # ---- passes ----
    def _forward(self, a_hat, ax, train: bool):
        """`ax` = Â X (pré-computado, pois X e Â são fixos). Devolve cache e logits."""
        pre = ax @ self.w0
        h = np.maximum(pre, 0.0)
        if train and self.dropout > 0:
            mask = (self.rng.random(h.shape) >= self.dropout) / (1.0 - self.dropout)
            h = h * mask
        else:
            mask = None
        ah = h if a_hat is None else a_hat @ h
        logits = ah @ self.w1
        return pre, h, mask, ah, logits

    def loss_and_grads(self, a_hat, ax, y, idx, train=True):
        pre, h, mask, ah, logits = self._forward(a_hat, ax, train)
        p = softmax(logits)
        n = len(idx)
        loss = -np.log(p[idx, y[idx]] + 1e-12).mean() + 0.5 * self.wd * float((self.w0 ** 2).sum())
        dz = np.zeros_like(p)
        dz[idx] = p[idx]
        dz[idx, y[idx]] -= 1.0
        dz /= n
        dw1 = ah.T @ dz
        dah = dz @ self.w1.T
        dh = dah if a_hat is None else a_hat.T @ dah
        if mask is not None:
            dh = dh * mask
        dpre = dh * (pre > 0)
        dw0 = ax.T @ dpre + self.wd * self.w0
        return loss, [dw0, dw1]

    def fit(self, a_hat, x, y, train_idx, val_idx):
        ax = x if a_hat is None else a_hat @ x
        ax = np.asarray(ax)
        opt = Adam([self.w0, self.w1], lr=self.lr)
        best, best_w, bad = np.inf, None, 0
        for _ in range(self.epochs):
            _, grads = self.loss_and_grads(a_hat, ax, y, train_idx, train=True)
            opt.step(grads)
            *_, logits = self._forward(a_hat, ax, train=False)
            p = softmax(logits)
            val = -np.log(p[val_idx, y[val_idx]] + 1e-12).mean()
            self.history.append(float(val))
            if val < best - 1e-5:
                best, best_w, bad = val, (self.w0.copy(), self.w1.copy()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_w is not None:
            self.w0[...], self.w1[...] = best_w
        return self

    def predict_proba(self, a_hat, x) -> np.ndarray:
        ax = np.asarray(x if a_hat is None else a_hat @ x)
        *_, logits = self._forward(a_hat, ax, train=False)
        return softmax(logits)


class SoftmaxRegression:
    """Regressão logística multinomial com L2, treinada com Adam. Base do SGC e do baseline sem grafo."""

    def __init__(self, in_dim: int, n_classes: int, weight_decay: float = 5e-4, lr: float = 0.05, epochs: int = 300,
                 patience: int = 40, seed: int = 0):
        self.w = glorot(np.random.default_rng(seed), in_dim, n_classes)
        self.wd, self.lr, self.epochs, self.patience = wd_check(weight_decay), lr, epochs, patience

    def fit(self, z, y, train_idx, val_idx):
        z = np.asarray(z)
        opt = Adam([self.w], lr=self.lr)
        best, best_w, bad = np.inf, None, 0
        for _ in range(self.epochs):
            p = softmax(z @ self.w)
            d = p.copy()
            d[np.arange(len(y)), y] -= 1.0
            grad = z[train_idx].T @ d[train_idx] / len(train_idx) + self.wd * self.w
            opt.step([grad])
            pv = softmax(z[val_idx] @ self.w)
            val = -np.log(pv[np.arange(len(val_idx)), y[val_idx]] + 1e-12).mean()
            if val < best - 1e-5:
                best, best_w, bad = val, self.w.copy(), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_w is not None:
            self.w[...] = best_w
        return self

    def predict_proba(self, z) -> np.ndarray:
        return softmax(np.asarray(z) @ self.w)


def wd_check(v: float) -> float:
    if v < 0:
        raise ValueError("weight_decay deve ser >= 0")
    return v


def sgc_features(a_hat: sp.csr_matrix | None, x: np.ndarray, k: int = 2) -> np.ndarray:
    z = np.asarray(x)
    for _ in range(k if a_hat is not None else 0):
        z = a_hat @ z
    return np.asarray(z)
