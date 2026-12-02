"""Inference for T-BEKK: sandwich covariance (Thm 3.6, Cor 3.7), restricted score
tests for mode-specific spillovers (eq. 4.3, Thm 4.1), delta-method spillover
intensities (eq. 4.1, 4.4, Thm 4.2) and the portmanteau test on quadratic-form
residuals (eq. 5.1-5.4, Thm 5.1).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy import linalg, stats

__all__ = [
    "sandwich",
    "lm_statistic",
    "intensity",
    "intensity_gradient",
    "portmanteau_statistic",
]


def _pinv_psd(M: np.ndarray) -> np.ndarray:
    try:
        return linalg.inv(M)
    except linalg.LinAlgError:  # pragma: no cover
        return linalg.pinv(M)


def sandwich(J: np.ndarray, I: np.ndarray) -> np.ndarray:
    """``V_T = J_T^{-1} I_T J_T^{-1}`` (Corollary 3.7): asymptotic covariance of ``sqrt(T)(theta_hat - theta_0)``."""
    Ji = _pinv_psd(J)
    V = Ji @ I @ Ji
    return 0.5 * (V + V.T)


def lm_statistic(s_bar: np.ndarray, J: np.ndarray, I: np.ndarray, R: np.ndarray, T: int):
    """Restricted score statistic of eq. (4.3).

    ``LM = T s^T J^{-1} R^T (R V R^T)^{-1} R J^{-1} s`` with ``V = J^{-1} I J^{-1}``,
    all evaluated at the restricted QMLE. Returns ``(LM, df, p-value)``.
    """
    Ji = _pinv_psd(J)
    V = Ji @ I @ Ji
    a = R @ Ji @ s_bar
    RVR = R @ V @ R.T
    stat = float(T * a @ linalg.solve(0.5 * (RVR + RVR.T), a, assume_a="sym"))
    df = R.shape[0]
    return stat, df, float(stats.chi2.sf(stat, df))


def intensity(M: np.ndarray) -> float:
    """Spillover intensity ``pi = ||off(M)||_F^2 / ||M||_F^2`` of eq. (4.1).

    Examples
    --------
    >>> import numpy as np
    >>> round(intensity(np.array([[0.294, -0.020], [0.062, 0.231]])), 4)
    0.0295
    """
    M = np.asarray(M, dtype=float)
    off = M - np.diag(np.diag(M))
    return float(np.sum(off ** 2) / np.sum(M ** 2))


def intensity_gradient(M: np.ndarray) -> np.ndarray:
    """Matrix gradient ``nabla_M g = 2{||M||^2 off(M) - ||off(M)||^2 M} / ||M||^4`` (eq. 4.4)."""
    M = np.asarray(M, dtype=float)
    off = M - np.diag(np.diag(M))
    n2 = np.sum(M ** 2)
    o2 = np.sum(off ** 2)
    return 2.0 * (n2 * off - o2 * M) / n2 ** 2


def portmanteau_statistic(
    u: np.ndarray,
    gtr: np.ndarray,
    scores: np.ndarray,
    J: np.ndarray,
    I: np.ndarray,
    h: int,
    naive: bool = False,
    psi: str = "auto",
):
    """Portmanteau statistic ``Q_T(h)`` of eq. (5.4) with the estimated ``Psi_h`` of (5.2).

    Parameters
    ----------
    u : (T,) quadratic-form residuals ``u_t = x_t^T H_t^{-1} x_t - d``.
    gtr : (T, p) ``g_t = -tr(H_t^{-1} dH_t / dtheta)``.
    scores : (T, p) ``dl_t / dtheta``.
    J, I : (p, p) matrices of eqs. (3.3)-(3.4).
    h : int, number of lags.
    naive : bool
        If True ignore parameter-estimation effects (``Psi_h = I_h``), i.e. the
        Ljung-Box / McLeod-Li-type statistic; offered for comparison only.
    psi : {'auto', 'paper', 'opg'}
        ``'paper'``: plug-in of eq. (5.2). ``'opg'``: outer product of the influence
        functions ``z_{t,l} = u_t u_{t-l} + M_l J^{-1} dl_t/dtheta`` (derived from the
        expansion behind Theorem 5.1; positive semi-definite by construction and
        asymptotically equivalent under H0). ``'auto'`` uses the paper's plug-in and
        falls back to OPG only when the plug-in is not positive definite.

    Returns
    -------
    dict with ``rho`` (h,), ``Psi`` (h, h), ``Q``, ``df``, ``pvalue``, ``se`` (h,).
    """
    u = np.asarray(u, dtype=float)
    T = u.size
    kappa = np.mean(u ** 2)                                   # kappa~ = T^{-1} sum u_t^2
    rho = np.empty(h)
    p = gtr.shape[1]
    Mh = np.zeros((h, p))
    Nh = np.zeros((h, p))
    for l in range(1, h + 1):
        # S_l = T^{-1} sum_{t=l+1}^T u_t u_{t-l}          (eq. 5.1; 0-based: t = l..T-1)
        prod = u[l:] * u[:-l]
        rho[l - 1] = np.sum(prod) / T / kappa
        # M_l = -T^{-1} sum_{t=l+1}^T g_t^T u_{t-l}
        Mh[l - 1] = -(gtr[l:] * u[:-l, None]).sum(0) / T
        # N_l = 2 T^{-1} sum_{t=l+1}^T u_t u_{t-l} dl_t/dtheta^T
        Nh[l - 1] = 2.0 * (scores[l:] * prod[:, None]).sum(0) / T
    used = "naive"
    if naive:
        Psi = np.eye(h)
    else:
        Ji = _pinv_psd(J)
        Psi = None
        if psi in ("auto", "paper"):
            cross = Nh @ Ji @ Mh.T
            Psi = (kappa ** 2 * np.eye(h) + 0.5 * (cross + cross.T) + Mh @ Ji @ I @ Ji @ Mh.T) / kappa ** 2
            Psi = 0.5 * (Psi + Psi.T)
            used = "paper"
            if psi == "auto" and np.linalg.eigvalsh(Psi).min() <= 1e-8:
                Psi = None
        if Psi is None:
            infl = scores @ Ji @ Mh.T                      # (T, h): M_l J^{-1} dl_t/dtheta
            Z = np.zeros((T, h))
            for l in range(1, h + 1):
                Z[l:, l - 1] = u[l:] * u[:-l]
            Z += infl
            Psi = (Z.T @ Z / T) / kappa ** 2
            Psi = 0.5 * (Psi + Psi.T)
            used = "opg"
    try:
        Q = float(T * rho @ linalg.solve(Psi, rho, assume_a="sym"))
    except linalg.LinAlgError:  # pragma: no cover
        Q = float(T * rho @ linalg.pinv(Psi) @ rho)
    se = np.sqrt(np.maximum(np.diag(Psi), 0) / T)
    return {"rho": rho, "Psi": Psi, "Q": Q, "df": h, "pvalue": float(stats.chi2.sf(Q, h)), "se": se,
            "kappa": kappa, "psi_method": used}
