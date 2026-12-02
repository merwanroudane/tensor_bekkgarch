"""Simulation of T-BEKK / TF-BEKK processes and the paper's Monte Carlo designs.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ._params import TBEKKParams
from ._tensor import kron_modes, unvec

__all__ = [
    "simulate_tbekk",
    "simulate_tbekk22",
    "spillover_design",
    "portmanteau_design",
    "simulate_tfbekk",
]


def _innovations(rng, T, d, dist, df):
    if dist in ("normal", "gaussian"):
        return rng.standard_normal((T, d))
    if dist in ("t", "student"):
        if df <= 2:
            raise ValueError("df must exceed 2 for standardised Student-t innovations.")
        z = rng.standard_t(df, size=(T, d))
        return z / np.sqrt(df / (df - 2.0))
    raise ValueError("dist must be 'normal' or 't'.")


def simulate_tbekk(
    params: TBEKKParams,
    T: int,
    burn: int = 500,
    dist: str = "normal",
    df: float = 10.0,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    return_H: bool = False,
    as_tensor: bool = False,
):
    """Simulate ``x_t = H_t^{1/2} eta_t`` with the T-BEKK recursion (2.1)-(2.2).

    ``H_t^{1/2}`` is the symmetric square root; ``eta_t`` has i.i.d. standard normal
    or standardised Student-t components (Section 7.1). The recursion starts at the
    unconditional covariance and ``burn`` initial draws are discarded.

    Examples
    --------
    >>> X = simulate_tbekk(TBEKKParams.paper_design(), T=50, seed=1)
    >>> X.shape
    (50, 4)
    """
    rng = rng if rng is not None else np.random.default_rng(seed)
    Om, A, B = params.Omega, params.A_global, params.B_global
    d = Om.shape[0]
    try:
        H = params.unconditional_cov()
        np.linalg.cholesky(H)
    except Exception:
        H = Om.copy()
    n = T + burn
    eta = _innovations(rng, n, d, dist, df)
    X = np.empty((n, d))
    Hs = np.empty((n, d, d)) if return_H else None
    x = np.zeros(d)
    for t in range(n):
        if t > 0:
            ax = A @ x
            H = Om + np.outer(ax, ax) + B @ H @ B.T
        w, V = np.linalg.eigh(H)
        x = (V * np.sqrt(np.maximum(w, 0))) @ (V.T @ eta[t])
        X[t] = x
        if return_H:
            Hs[t] = H
    X = X[burn:]
    if as_tensor:
        X = np.stack([unvec(x, params.dims) for x in X])
    if return_H:
        return X, Hs[burn:]
    return X


def simulate_tbekk22(T: int, dist: str = "normal", df: float = 10.0, seed=None, rng=None, burn: int = 500):
    """Draw from the 2 x 2 Monte Carlo design (7.1) of Section 7.1 (19 free parameters)."""
    return simulate_tbekk(TBEKKParams.paper_design(), T, burn=burn, dist=dist, df=df, seed=seed, rng=rng)


def spillover_design(design: str = "S1", tau: float = 0.0) -> TBEKKParams:
    """True parameters of Designs S1 (ARCH spillover) and S2 (GARCH spillover), Section 7.2.

    Examples
    --------
    >>> spillover_design("S1", 0.2).A[1]
    array([[1. , 0.2],
           [0.2, 0.7]])
    """
    C1 = np.array([[0.7, 0.0], [0.5, 0.4]])
    C2 = np.array([[1.0, 0.0], [0.4, 0.8]])
    A1 = np.diag([0.35, 0.3])
    B1 = np.diag([0.45, 0.5])
    if design.upper() == "S1":
        A2 = np.array([[1.0, tau], [tau, 0.7]])
        B2 = np.diag([1.0, 0.6])
    elif design.upper() == "S2":
        A2 = np.diag([1.0, 0.7])
        B2 = np.array([[1.0, tau], [tau, 0.6]])
    else:
        raise ValueError("design must be 'S1' or 'S2'.")
    return TBEKKParams((2, 2), [C1, C2], [A1, A2], [B1, B2])


def portmanteau_design(T: int, design: str = "P1", delta: float = 0.0, seed=None, rng=None, burn: int = 500):
    """Lag-2 alternatives P1 (ARCH) and P2 (GARCH) of Section 7.3 (T-BEKK(2,2) DGP).

    ``A_extra = delta ||A||_F D``, ``B_extra = 0`` (P1) or ``A_extra = 0``,
    ``B_extra = delta ||B||_F D`` (P2), ``D = d^{-1/2} diag(1, -1, 1, -1)``.
    """
    rng = rng if rng is not None else np.random.default_rng(seed)
    P = TBEKKParams.paper_design()
    Om, A, B = P.Omega, P.A_global, P.B_global
    d = 4
    D = np.diag([1.0, -1.0, 1.0, -1.0]) / np.sqrt(d)
    if design.upper() == "P1":
        Ae, Be = delta * np.linalg.norm(A) * D, np.zeros((d, d))
    elif design.upper() == "P2":
        Ae, Be = np.zeros((d, d)), delta * np.linalg.norm(B) * D
    else:
        raise ValueError("design must be 'P1' or 'P2'.")
    n = T + burn
    eta = rng.standard_normal((n, d))
    X = np.zeros((n, d))
    H1 = H2 = P.unconditional_cov()
    x1 = x2 = np.zeros(d)
    for t in range(n):
        H = Om + A @ np.outer(x1, x1) @ A.T + B @ H1 @ B.T + Ae @ np.outer(x2, x2) @ Ae.T + Be @ H2 @ Be.T
        w, V = np.linalg.eigh(H)
        x = (V * np.sqrt(np.maximum(w, 0))) @ (V.T @ eta[t])
        X[t] = x
        x2, x1 = x1, x
        H2, H1 = H1, H
    return X[burn:]


def simulate_tfbekk(
    factor_params: TBEKKParams,
    dims: Sequence[int],
    T: int,
    noise_sd: float = 1.0,
    seed=None,
    burn: int = 500,
):
    """Simulate the TF-BEKK model (6.1)/(6.3): ``X_t = S_t x_1 R_1 ... x_m R_m + E_t``.

    Loadings ``R_k = sqrt(d_k) U_k`` with ``U_k`` Haar-orthonormal; ``E_t`` i.i.d.
    ``N(0, noise_sd^2 I)``. Returns ``(X, S, R)`` with ``X`` of shape ``(T, d)``.
    """
    rng = np.random.default_rng(seed)
    dims = tuple(int(d) for d in dims)
    ranks = factor_params.dims
    S = simulate_tbekk(factor_params, T, burn=burn, rng=rng)
    R = []
    for dk, rk in zip(dims, ranks):
        Q, _ = np.linalg.qr(rng.standard_normal((dk, rk)))
        R.append(np.sqrt(dk) * Q)
    Rg = kron_modes(R)
    E = noise_sd * rng.standard_normal((T, int(np.prod(dims))))
    X = S @ Rg.T + E
    return X, S, R
