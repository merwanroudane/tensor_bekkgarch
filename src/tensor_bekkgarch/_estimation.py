"""Gaussian QMLE of the T-BEKK model (eq. 3.1) with the normalisation of
Assumption 2.4 and the stationarity constraint (2.7).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from ._core import initial_H, kinds_array, loglik_grad
from ._params import TBEKKParams, spectral_radius_bekk
from ._tensor import unfold, unvec

__all__ = ["starting_values", "qmle", "QMLEOutput"]

_POS_LB = 1e-6


@dataclass
class QMLEOutput:
    theta: np.ndarray
    objective: float
    success: bool
    message: str
    nit: int
    nfev: int
    method: str
    spectral_radius: float
    elapsed: float


def _mode_covariances(X: np.ndarray, dims: Sequence[int]):
    """Sample mode-k second moments ``(T d_{-k})^{-1} sum_t X_t,(k) X_t,(k)^T`` (cf. eq. 6.6)."""
    T = X.shape[0]
    d = int(np.prod(dims))
    out = []
    for k, dk in enumerate(dims):
        S = np.zeros((dk, dk))
        for t in range(T):
            Xk = unfold(unvec(X[t], dims), k)
            S += Xk @ Xk.T
        out.append(S / (T * d / dk))
    return out


def starting_values(X: np.ndarray, dims: Sequence[int], a2: float = 0.05, b2: float = 0.90) -> TBEKKParams:
    """Diagonal starting values ``A = sqrt(a2) I``, ``B = sqrt(b2) I`` and a Kronecker
    intercept matched to the sample covariance, ``Omega = (1 - a2 - b2) K``, with
    ``K`` the Kronecker product of the mode-wise sample covariances rescaled to the
    trace of the sample covariance.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.random.default_rng(0).normal(size=(200, 4))
    >>> sv = starting_values(X, (2, 2))
    >>> sv.theta.size
    19
    """
    dims = tuple(int(d) for d in dims)
    S = np.cov(X.T, bias=True).reshape(X.shape[1], X.shape[1])
    Sig = _mode_covariances(X, dims)
    trK = np.prod([np.trace(s) for s in Sig])
    scale = (1.0 - a2 - b2) * np.trace(S) / trK
    C = [np.linalg.cholesky(s + 1e-8 * np.trace(s) * np.eye(s.shape[0])) for s in Sig]
    C[0] = C[0] * np.sqrt(scale)
    A = [np.eye(dk) for dk in dims]
    B = [np.eye(dk) for dk in dims]
    A[0] = np.sqrt(a2) * A[0]
    B[0] = np.sqrt(b2) * B[0]
    return TBEKKParams(dims, C, A, B).normalized()


def _bounds(index, free_pos):
    out = []
    for r in free_pos:
        k, kind, i, j = index[r]
        if (kind == "C" and i == j) or (k == 0 and kind in ("A", "B") and i == 0 and j == 0):
            out.append((_POS_LB, None))
        else:
            out.append((None, None))
    return out


def qmle(
    X: np.ndarray,
    dims: Sequence[int],
    start: Optional[TBEKKParams] = None,
    fixed: Optional[Dict[int, float]] = None,
    H0="identity",
    stationary: bool = True,
    method: str = "auto",
    maxiter: int = 2000,
    tol: float = 1e-9,
    engine: str = "auto",
    n_starts: int = 1,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> QMLEOutput:
    """Minimise the feasible criterion ``L~_T(theta)`` of eq. (3.1).

    Parameters
    ----------
    X : ndarray (T, d)
        Vectorised observations ``x_t = vec(X_t)``.
    dims : tuple of int
        Mode dimensions.
    start : TBEKKParams, optional
        Starting values; by default the best of a small grid of
        :func:`starting_values`.
    fixed : dict, optional
        ``{position in theta: value}`` held fixed (used for restricted QMLE in the
        score tests of Section 4).
    H0 : {'identity', 'sample'} or ndarray
        Initial ``H_0``; the paper uses the identity.
    stationary : bool
        Impose ``rho(A (x) A + B (x) B) < 1`` (eq. 2.7) during the search.
    method : {'auto', 'L-BFGS-B', 'SLSQP'}
        ``'auto'`` runs bounded L-BFGS-B with an infeasibility barrier and, when the
        solution is at the stationarity boundary or did not converge, polishes with
        SLSQP under the explicit nonlinear constraint.
    """
    t0 = time.perf_counter()
    dims = tuple(int(d) for d in dims)
    X = np.ascontiguousarray(X, dtype=float)
    index = TBEKKParams.free_index(dims)
    p = len(index)
    kinds = kinds_array(index)
    fixed = dict(fixed or {})
    free_pos = np.array([r for r in range(p) if r not in fixed], dtype=int)
    H0m = initial_H(X, H0)
    rng = np.random.default_rng(seed)

    def assemble(phi):
        th = np.empty(p)
        th[free_pos] = phi
        for r, v in fixed.items():
            th[r] = v
        return th

    def obj(phi):
        th = assemble(phi)
        P = TBEKKParams.from_theta(th, dims)
        Ag, Bg = P.A_global, P.B_global
        if stationary:
            rho = spectral_radius_bekk(Ag, Bg)
            if not np.isfinite(rho) or rho >= 1.0 - 1e-7:
                return 1e8 * (1.0 + rho), np.zeros(free_pos.size)
        else:
            rb = spectral_radius_bekk(Bg)
            if rb >= 1.0:
                return 1e8 * (1.0 + rb), np.zeros(free_pos.size)
        dOm, dA, dB = P.derivative_arrays()
        L, g = loglik_grad(X, P.Omega, Ag, Bg, H0m, dOm, dA, dB, kinds, True, engine)
        return L, g[free_pos]

    # ---------------- starting values
    if start is None:
        cands = [starting_values(X, dims, a2, b2) for (a2, b2) in
                 ((0.05, 0.90), (0.10, 0.85), (0.03, 0.95), (0.15, 0.75), (0.05, 0.80))]
    else:
        cands = [start]
    extra = []
    for _ in range(max(0, n_starts - 1)):
        base = cands[0].theta.copy()
        pert = base + rng.normal(scale=0.05, size=base.size) * (np.abs(base) + 0.1)
        extra.append(TBEKKParams.from_theta(pert, dims))
    cands = cands + extra
    best = None
    for c in cands:
        th = c.theta
        for r, v in fixed.items():
            th[r] = v
        f, _ = obj(th[free_pos])
        if best is None or f < best[0]:
            best = (f, th)
    phi0 = best[1][free_pos]
    bnds = _bounds(index, free_pos)

    results = []

    def run(method_, x0):
        if method_ == "L-BFGS-B":
            r = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bnds,
                         options={"maxiter": maxiter, "ftol": tol, "gtol": 1e-7, "maxcor": 30})
        elif method_ == "SLSQP":
            cons = []
            if stationary:
                def cfun(phi):
                    P = TBEKKParams.from_theta(assemble(phi), dims)
                    return 1.0 - 1e-6 - spectral_radius_bekk(P.A_global, P.B_global)
                cons = [{"type": "ineq", "fun": cfun}]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = minimize(obj, x0, jac=True, method="SLSQP", bounds=bnds, constraints=cons,
                             options={"maxiter": maxiter, "ftol": tol})
        else:
            raise ValueError("method must be 'auto', 'L-BFGS-B' or 'SLSQP'.")
        results.append((method_, r))
        if verbose:
            print(f"[{method_}] f={r.fun:.8f} nit={r.nit} success={r.success} {r.message}")
        return r

    if method == "auto":
        r1 = run("L-BFGS-B", phi0)
        P1 = TBEKKParams.from_theta(assemble(r1.x), dims)
        rho1 = P1.spectral_radius()
        if (not r1.success) or (stationary and rho1 > 0.995):
            run("SLSQP", r1.x)
    else:
        run(method, phi0)

    # pick best feasible
    best_r, best_m = None, None
    for m_, r in results:
        if r.fun >= 1e7:
            continue
        if best_r is None or r.fun < best_r.fun - 1e-12:
            best_r, best_m = r, m_
    if best_r is None:
        best_m, best_r = results[-1]
    theta = assemble(best_r.x)
    P = TBEKKParams.from_theta(theta, dims)
    # re-normalise sign conventions (bounds already enforce them)
    return QMLEOutput(
        theta=theta,
        objective=float(best_r.fun),
        success=bool(best_r.success) or any(r.success for _, r in results),
        message=str(best_r.message),
        nit=int(sum(getattr(r, "nit", 0) for _, r in results)),
        nfev=int(sum(getattr(r, "nfev", 0) for _, r in results)),
        method=best_m,
        spectral_radius=P.spectral_radius(),
        elapsed=time.perf_counter() - t0,
    )
