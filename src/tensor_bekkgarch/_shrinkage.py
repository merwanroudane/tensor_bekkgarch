"""Covariance estimators for the idiosyncratic component of TF-BEKK.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

The paper (Section 8.2) uses nonlinear shrinkage (Ledoit & Wolf, 2012) for the
idiosyncratic covariance. We implement the closed-form *analytical* nonlinear
shrinkage of Ledoit & Wolf (2020, Annals of Statistics 48(5), 3043-3065,
doi:10.1214/19-AOS1921), which approximates the 2012 numerical estimator without
its QuEST optimisation, plus linear shrinkage (Ledoit & Wolf, 2004).
"""
from __future__ import annotations

import numpy as np

__all__ = ["cov_shrink", "linear_shrinkage", "analytical_nonlinear_shrinkage"]


def linear_shrinkage(E: np.ndarray, demean: bool = True) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage towards a scaled identity.

    Examples
    --------
    >>> import numpy as np
    >>> S = linear_shrinkage(np.random.default_rng(0).normal(size=(100, 5)))
    >>> S.shape
    (5, 5)
    """
    X = np.asarray(E, dtype=float)
    if demean:
        X = X - X.mean(0)
    n, p = X.shape
    S = X.T @ X / n
    mu = np.trace(S) / p
    F = mu * np.eye(p)
    d2 = np.sum((S - F) ** 2) / p
    b_bar2 = 0.0
    for i in range(n):
        x = X[i][:, None]
        b_bar2 += np.sum((x @ x.T - S) ** 2)
    b_bar2 = b_bar2 / n ** 2 / p
    b2 = min(b_bar2, d2)
    a2 = d2 - b2
    return (b2 / d2) * F + (a2 / d2) * S if d2 > 0 else S


def analytical_nonlinear_shrinkage(E: np.ndarray, demean: bool = True) -> np.ndarray:
    """Analytical nonlinear shrinkage of Ledoit & Wolf (2020).

    Examples
    --------
    >>> import numpy as np
    >>> S = analytical_nonlinear_shrinkage(np.random.default_rng(0).normal(size=(200, 10)))
    >>> bool(np.all(np.linalg.eigvalsh(S) > 0))
    True
    """
    X = np.asarray(E, dtype=float)
    n, p = X.shape
    if demean:
        X = X - X.mean(0)
        n = n - 1
    S = X.T @ X / n
    lam, u = np.linalg.eigh(S)
    order = np.argsort(lam)
    lam, u = lam[order], u[:, order]
    lam = lam[max(0, p - n):]
    L = np.tile(lam, (min(p, n), 1)).T
    h = n ** (-1.0 / 3.0)
    H = h * L.T
    x = (L - L.T) / H
    ftilde = (3 / 4 / np.sqrt(5)) * np.mean(np.maximum(1 - x ** 2 / 5, 0) / H, axis=1)
    Hftemp = (-3 / 10 / np.pi) * x + (3 / 4 / np.sqrt(5) / np.pi) * (1 - x ** 2 / 5) * np.log(
        np.abs((np.sqrt(5) - x) / (np.sqrt(5) + x)))
    Hftemp[np.abs(x) == np.sqrt(5)] = (-3 / 10 / np.pi) * x[np.abs(x) == np.sqrt(5)]
    Hftilde = np.mean(Hftemp / H, axis=1)
    if p <= n:
        dtilde = lam / ((np.pi * (p / n) * lam * ftilde) ** 2 + (1 - (p / n) - np.pi * (p / n) * lam * Hftilde) ** 2)
    else:  # pragma: no cover - p > n branch
        Hftilde0 = (1 / np.pi) * (3 / 10 / h ** 2 + 3 / 4 / np.sqrt(5) / h * (1 - 1 / 5 / h ** 2) *
                                  np.log((1 + np.sqrt(5) * h) / (1 - np.sqrt(5) * h))) * np.mean(1 / lam)
        dtilde0 = 1 / (np.pi * (p - n) / n * Hftilde0)
        dtilde1 = lam / (np.pi ** 2 * lam ** 2 * (ftilde ** 2 + Hftilde ** 2))
        dtilde = np.concatenate([np.full(p - n, dtilde0), dtilde1])
    return (u * dtilde) @ u.T


def cov_shrink(E: np.ndarray, method: str = "nls") -> np.ndarray:
    """Idiosyncratic covariance: ``'nls'`` (analytical nonlinear shrinkage), ``'lw'`` (linear),
    ``'sample'`` or ``'diagonal'``.

    Examples
    --------
    >>> import numpy as np
    >>> cov_shrink(np.random.default_rng(0).normal(size=(50, 3)), "diagonal").shape
    (3, 3)
    """
    E = np.asarray(E, dtype=float)
    if method == "nls":
        return analytical_nonlinear_shrinkage(E)
    if method == "lw":
        return linear_shrinkage(E)
    if method == "sample":
        return np.cov(E.T, bias=True).reshape(E.shape[1], E.shape[1])
    if method == "diagonal":
        return np.diag(np.var(E, axis=0))
    raise ValueError("method must be 'nls', 'lw', 'sample' or 'diagonal'.")
