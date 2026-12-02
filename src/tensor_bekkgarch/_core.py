"""Numerical core: the T-BEKK covariance recursion, its parameter derivatives,
the Gaussian quasi-likelihood, score and information matrices.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

Step -> equation map (Gong & Jiang, 2026)
------------------------------------------
* ``H_t = Omega + A x_{t-1} x_{t-1}^T A^T + B H_{t-1} B^T``                     eq. (2.1)
* feasible recursion initialised at ``x_0 = 0``, ``H_0 = I_d``                  Section 3.1
* ``l_t = log det H_t + x_t^T H_t^{-1} x_t``  (no 1/2, no 2*pi)                  Section 3.1
* ``dH_t/dth_j = dOmega_j + (dA_j m A^T + A m dA_j^T) + (dB_j H B^T + B H dB_j^T)
  + B (dH_{t-1}/dth_j) B^T`` with ``m = x_{t-1} x_{t-1}^T``                     chain rule of (2.1)
* ``dl_t/dth_j = tr{(H^{-1} - H^{-1} x x^T H^{-1}) dH_j}``                      score
* ``J_T = T^{-1} sum_t D_t^T (H_t^{-1} (x) H_t^{-1}) D_t``, entry
  ``tr(H^{-1} dH_i H^{-1} dH_j)``                                                eq. (3.3)
* ``I_T = T^{-1} sum_t (dl_t/dth)(dl_t/dth)^T``                                 eq. (3.4)
* ``g_{t,j} = -tr(H_t^{-1} dH_t/dth_j)``                                         Section 5
"""
from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["loglik_grad", "filter_full", "covariance_path"]

_BIG = 1e10


# ---------------------------------------------------------------------------
# pure NumPy engine
# ---------------------------------------------------------------------------
def _lik_grad_numpy(X, Om, A, B, H0, dOm, dA, dB, kinds, want_grad):
    T, d = X.shape
    p = dOm.shape[0]
    iC = np.where(kinds == 0)[0]
    iA = np.where(kinds == 1)[0]
    iB = np.where(kinds == 2)[0]
    dOmC = dOm[iC]
    dAA = dA[iA]
    dBB = dB[iB]
    H = H0.copy()
    dH = np.zeros((p, d, d))
    xprev = np.zeros(d)
    tot = 0.0
    g = np.zeros(p)
    BT = B.T
    for t in range(T):
        ax = A @ xprev
        Hn = Om + np.outer(ax, ax) + B @ H @ BT
        if want_grad:
            dHn = np.matmul(np.matmul(B, dH), BT)
            if iC.size:
                dHn[iC] += dOmC
            if iA.size:
                Z = (dAA @ xprev)[:, :, None] * ax[None, None, :]
                dHn[iA] += Z + np.swapaxes(Z, 1, 2)
            if iB.size:
                Z = np.matmul(dBB, H @ BT)
                dHn[iB] += Z + np.swapaxes(Z, 1, 2)
        L = np.linalg.cholesky(Hn)
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        Hinv = np.linalg.inv(Hn)
        x = X[t]
        v = Hinv @ x
        tot += logdet + x @ v
        if want_grad:
            G = Hinv - np.outer(v, v)
            g += np.einsum("ab,pab->p", G, dHn)
            dH = dHn
        H = Hn
        xprev = x
    return tot / T, g / T


def loglik_grad(X, Om, A, B, H0, dOm, dA, dB, kinds, want_grad=True, engine="auto"):
    """Average negative quasi-log-likelihood ``L_T(theta)`` and its gradient.

    Returns ``(L, grad)``; ``L`` is ``+inf``-safe: numerical failure (non-PD
    ``H_t``, overflow) returns a large finite value with a zero gradient so that
    line-searches back off.
    """
    fn = _lik_grad_numpy
    try:
        with np.errstate(over="raise", invalid="raise"):
            L, g = fn(X, Om, A, B, H0, dOm, dA, dB, kinds, bool(want_grad))
        if not np.isfinite(L) or not np.all(np.isfinite(g)):
            raise FloatingPointError
        return float(L), g
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError):
        return _BIG, np.zeros(dOm.shape[0])


def covariance_path(X, Om, A, B, H0, x0=None) -> np.ndarray:
    """Filtered conditional covariances ``H_1, ..., H_T`` (and ``H_{T+1}``) of eq. (2.1).

    Returns an array of shape ``(T + 1, d, d)``; the last slice is the one-step-ahead
    forecast ``H_{T+1}`` built from ``x_T`` and ``H_T``.
    """
    T, d = X.shape
    out = np.empty((T + 1, d, d))
    H = np.asarray(H0, dtype=float).copy()
    xprev = np.zeros(d) if x0 is None else np.asarray(x0, dtype=float)
    BT = B.T
    for t in range(T + 1):
        ax = A @ xprev
        H = Om + np.outer(ax, ax) + B @ H @ BT
        H = 0.5 * (H + H.T)
        out[t] = H
        if t < T:
            xprev = X[t]
    return out


def filter_full(X, Om, A, B, H0, dOm, dA, dB, kinds, store_dH: bool = False):
    """One full pass returning everything inference needs.

    Returns a dict with ``ell`` (T,), ``scores`` (T, p) ``= dl_t/dth``,
    ``gtr`` (T, p) ``= -tr(H_t^{-1} dH_t)`` (Section 5), ``s`` (T,) ``= x^T H^{-1} x``,
    ``H`` (T, d, d), ``J`` (p, p) of eq. (3.3), ``I`` (p, p) of eq. (3.4) and,
    optionally, ``dH`` (T, p, d, d).
    """
    T, d = X.shape
    p = dOm.shape[0]
    iC = np.where(kinds == 0)[0]
    iA = np.where(kinds == 1)[0]
    iB = np.where(kinds == 2)[0]
    H = np.asarray(H0, dtype=float).copy()
    dH = np.zeros((p, d, d))
    xprev = np.zeros(d)
    ell = np.empty(T)
    scores = np.empty((T, p))
    gtr = np.empty((T, p))
    s = np.empty(T)
    Hs = np.empty((T, d, d))
    J = np.zeros((p, p))
    dHs = np.empty((T, p, d, d)) if store_dH else None
    BT = B.T
    for t in range(T):
        ax = A @ xprev
        Hn = Om + np.outer(ax, ax) + B @ H @ BT
        dHn = np.matmul(np.matmul(B, dH), BT)
        if iC.size:
            dHn[iC] += dOm[iC]
        if iA.size:
            Z = (dA[iA] @ xprev)[:, :, None] * ax[None, None, :]
            dHn[iA] += Z + np.swapaxes(Z, 1, 2)
        if iB.size:
            Z = np.matmul(dB[iB], H @ BT)
            dHn[iB] += Z + np.swapaxes(Z, 1, 2)
        Hn = 0.5 * (Hn + Hn.T)
        L = np.linalg.cholesky(Hn)
        Hinv = np.linalg.inv(Hn)
        x = X[t]
        v = Hinv @ x
        s[t] = x @ v
        ell[t] = 2.0 * np.sum(np.log(np.diag(L))) + s[t]
        G = Hinv - np.outer(v, v)
        scores[t] = np.einsum("ab,pab->p", G, dHn)
        Q = np.matmul(Hinv, dHn)  # (p, d, d)
        gtr[t] = -np.trace(Q, axis1=1, axis2=2)
        Qf = Q.reshape(p, -1)
        QtF = np.swapaxes(Q, 1, 2).reshape(p, -1)
        J += Qf @ QtF.T
        Hs[t] = Hn
        if store_dH:
            dHs[t] = dHn
        H = Hn
        dH = dHn
        xprev = x
    J /= T
    J = 0.5 * (J + J.T)
    I = scores.T @ scores / T
    return {"ell": ell, "scores": scores, "gtr": gtr, "s": s, "H": Hs, "J": J, "I": I, "dH": dHs}


def sym_sqrt_inv(H: np.ndarray) -> np.ndarray:
    """Symmetric inverse square root ``H^{-1/2}``."""
    w, V = np.linalg.eigh(H)
    return (V / np.sqrt(w)) @ V.T


def standardized_residuals(X: np.ndarray, H: np.ndarray, method: str = "symmetric") -> np.ndarray:
    """``eta_t = H_t^{-1/2} x_t`` (eq. 2.1) using the symmetric or Cholesky square root."""
    T, d = X.shape
    out = np.empty((T, d))
    for t in range(T):
        if method == "cholesky":
            L = np.linalg.cholesky(H[t])
            out[t] = np.linalg.solve(L, X[t])
        else:
            out[t] = sym_sqrt_inv(H[t]) @ X[t]
    return out


def correlation_from_cov(H: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diagonal(H, axis1=-2, axis2=-1))
    return H / (sd[..., :, None] * sd[..., None, :])


def initial_H(X: np.ndarray, how) -> np.ndarray:
    """Initial matrix ``H_0``: ``'identity'`` (paper, Section 3.1), ``'sample'`` or an array."""
    d = X.shape[1]
    if isinstance(how, str):
        if how == "identity":
            return np.eye(d)
        if how == "sample":
            return np.cov(X.T, bias=True).reshape(d, d)
        raise ValueError("H0 must be 'identity', 'sample' or a (d, d) array.")
    H0 = np.asarray(how, dtype=float)
    if H0.shape != (d, d):
        raise ValueError(f"H0 has shape {H0.shape}, expected {(d, d)}.")
    return H0


def kinds_array(index) -> np.ndarray:
    m = {"C": 0, "A": 1, "B": 2}
    return np.array([m[kind] for (_, kind, _, _) in index], dtype=np.int64)
