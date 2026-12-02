"""Benchmark covariance models used in the paper's comparisons (Section 8.2).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

* Scalar BEKK(1,1) with variance targeting (Pedersen & Rahbek, 2014):
  ``H_t = (1 - a - b) S + a x_{t-1} x_{t-1}^T + b H_{t-1}``.
* RiskMetrics exponentially weighted moving average, ``lambda = 0.94``.
* Rolling sample covariance.
* Full (unrestricted) BEKK(1,1) is ``TensorBEKK(data, dims=(d,))`` (``m = 1``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

__all__ = ["ScalarBEKK", "scalar_bekk", "riskmetrics", "sample_cov_path"]


def _scalar_path(X, S, a, b, H0=None):
    T, d = X.shape
    out = np.empty((T + 1, d, d))
    H = S.copy() if H0 is None else H0
    xprev = None
    C = (1 - a - b) * S
    for t in range(T + 1):
        if t == 0:
            H = S.copy() if H0 is None else H0
        else:
            H = C + a * np.outer(xprev, xprev) + b * H
        out[t] = H
        if t < T:
            xprev = X[t]
    return out


@dataclass
class ScalarBEKK:
    """Scalar BEKK(1,1) with variance targeting, fitted by Gaussian QML.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.default_rng(0).normal(size=(300, 3))
    >>> sb = scalar_bekk(X)
    >>> 0 <= sb.a < 1 and 0 <= sb.b < 1
    True
    """

    a: float
    b: float
    S: np.ndarray
    llf: float

    def covariance_path(self, X) -> np.ndarray:
        """``H_1..H_{T+1}`` (last = one-step forecast); recursion starts at ``S``."""
        return _scalar_path(np.asarray(X, dtype=float), self.S, self.a, self.b)


def scalar_bekk(X, S=None) -> ScalarBEKK:
    """Fit the variance-targeted scalar BEKK by QML (parameters ``a, b >= 0``, ``a + b < 1``)."""
    X = np.asarray(X, dtype=float)
    T, d = X.shape
    S = np.cov(X.T, bias=True).reshape(d, d) if S is None else S

    def nll(z):
        a, b = z
        if a < 0 or b < 0 or a + b >= 0.9999:
            return 1e10
        Hs = _scalar_path(X, S, a, b)[:-1]
        sgn, ld = np.linalg.slogdet(Hs)
        if np.any(sgn <= 0):
            return 1e10
        q = np.einsum("ti,ti->t", X, np.linalg.solve(Hs, X[:, :, None])[:, :, 0])
        return float(np.mean(ld + q))

    best = None
    for a0, b0 in ((0.03, 0.95), (0.05, 0.90), (0.10, 0.85)):
        r = minimize(nll, [a0, b0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    a, b = best.x
    return ScalarBEKK(float(a), float(b), S, -0.5 * T * (best.fun + d * np.log(2 * np.pi)))


def riskmetrics(X, lam: float = 0.94, H0=None) -> np.ndarray:
    """RiskMetrics EWMA ``H_t = lam H_{t-1} + (1 - lam) x_{t-1} x_{t-1}^T``; returns ``(T+1, d, d)``.

    Examples
    --------
    >>> import numpy as np
    >>> riskmetrics(np.ones((5, 2))).shape
    (6, 2, 2)
    """
    X = np.asarray(X, dtype=float)
    T, d = X.shape
    out = np.empty((T + 1, d, d))
    H = np.cov(X.T, bias=True).reshape(d, d) if H0 is None else np.asarray(H0, dtype=float)
    for t in range(T + 1):
        if t > 0:
            H = lam * H + (1 - lam) * np.outer(X[t - 1], X[t - 1])
        out[t] = H
    return out


def sample_cov_path(X) -> np.ndarray:
    """Constant sample covariance (``T+1`` copies), the static benchmark."""
    X = np.asarray(X, dtype=float)
    S = np.cov(X.T, bias=True).reshape(X.shape[1], X.shape[1])
    return np.repeat(S[None], X.shape[0] + 1, axis=0)
