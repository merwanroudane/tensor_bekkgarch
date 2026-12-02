"""Constrained global minimum-variance portfolios and the rolling out-of-sample
evaluation of Section 8.2 (Gong & Jiang, 2026).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

``w_t = argmin_{w: 1'w = 1, w >= 0} w' Sigma_t w`` (Markowitz, 1952), with
``Sigma_t`` a one-step-ahead covariance forecast. Parameters are re-estimated
every ``refit_every`` days on the latest ``window`` observations; forecasts are
updated daily. Performance: annualised mean (AV), volatility (SD), IR = AV/SD.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ._tables import JournalTable

__all__ = ["gmv_weights", "rolling_gmv_backtest", "performance_table", "builtin_forecasters"]


def gmv_weights(Sigma: np.ndarray, long_only: bool = True, w0: Optional[np.ndarray] = None) -> np.ndarray:
    """Global minimum-variance weights under full investment (and no short sales).

    Examples
    --------
    >>> import numpy as np
    >>> np.round(gmv_weights(np.diag([1.0, 4.0])), 3)
    array([0.8, 0.2])
    """
    S = 0.5 * (np.asarray(Sigma, dtype=float) + np.asarray(Sigma, dtype=float).T)
    d = S.shape[0]
    one = np.ones(d)
    if not long_only:
        w = np.linalg.solve(S, one)
        return w / w.sum()
    x0 = np.full(d, 1.0 / d) if w0 is None else w0
    scale = np.trace(S) / d
    Sn = S / scale
    r = minimize(lambda w: (w @ Sn @ w, 2 * Sn @ w), x0, jac=True, method="SLSQP",
                 bounds=[(0.0, 1.0)] * d, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                                        "jac": lambda w: one}],
                 options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(r.x, 0, None)
    return w / w.sum()


# ---------------------------------------------------------------------------
# forecasters: f(train (W, d), test (k, d)) -> (k, d, d) one-step forecasts
# ---------------------------------------------------------------------------
def _tfbekk_forecaster(dims, ranks, idio="nls", **fit_kw):
    def f(train, test):
        from ._factor import TensorFactorBEKK

        mu = train.mean(0)
        mod = TensorFactorBEKK(train - mu, dims=dims, ranks=ranks, idio=idio)
        res = mod.fit(**fit_kw)
        full = np.vstack([train, test[:-1]]) - mu if len(test) > 1 else train - mu
        path = res.covariance_path(full)
        W = train.shape[0]
        return path[W:W + len(test)]
    return f


def _tbekk_forecaster(dims, **fit_kw):
    def f(train, test):
        from ._model import TensorBEKK

        mu = train.mean(0)
        res = TensorBEKK(train - mu, dims=dims).fit(**fit_kw)
        full = np.vstack([train, test[:-1]]) - mu if len(test) > 1 else train - mu
        P = res.params
        from ._core import covariance_path

        path = covariance_path(full, P.Omega, P.A_global, P.B_global, res.model.H0_matrix)
        W = train.shape[0]
        return path[W:W + len(test)]
    return f


def _scalar_forecaster():
    def f(train, test):
        from ._baselines import scalar_bekk

        mu = train.mean(0)
        sb = scalar_bekk(train - mu)
        full = np.vstack([train, test[:-1]]) - mu if len(test) > 1 else train - mu
        return sb.covariance_path(full)[train.shape[0]:train.shape[0] + len(test)]
    return f


def _riskmetrics_forecaster(lam=0.94):
    def f(train, test):
        from ._baselines import riskmetrics

        mu = train.mean(0)
        full = np.vstack([train, test[:-1]]) - mu if len(test) > 1 else train - mu
        return riskmetrics(full, lam)[train.shape[0]:train.shape[0] + len(test)]
    return f


def _sample_forecaster():
    def f(train, test):
        S = np.cov(train.T, bias=True)
        return np.repeat(S[None], len(test), axis=0)
    return f


def builtin_forecasters(dims, ranks=None, include_tbekk: bool = False, idio: str = "nls", **fit_kw) -> Dict[str, Callable]:
    """Default model set: TF-BEKK, (optionally T-BEKK), scalar BEKK, RiskMetrics, sample covariance.

    Equal weighting is always added by :func:`rolling_gmv_backtest`.
    """
    out = {}
    if ranks is not None:
        out["TF-BEKK"] = _tfbekk_forecaster(dims, ranks, idio=idio, **fit_kw)
    if include_tbekk:
        out["T-BEKK"] = _tbekk_forecaster(dims, **fit_kw)
    out["Scalar BEKK"] = _scalar_forecaster()
    out["RiskMetrics"] = _riskmetrics_forecaster()
    out["Sample cov."] = _sample_forecaster()
    return out


def rolling_gmv_backtest(returns, forecasters: Dict[str, Callable], window: int = 800, refit_every: int = 50,
                         n_test: int = 250, long_only: bool = True, equal_weight: bool = True,
                         verbose: bool = False) -> pd.DataFrame:
    """Rolling out-of-sample GMV backtest (Section 8.2).

    Parameters
    ----------
    returns : DataFrame (T, d) of returns in vec order (percent).
    forecasters : dict name -> callable(train, test) returning ``(k, d, d)`` forecasts,
        where the forecast for test day ``j`` may use ``train`` and ``test[:j]`` only.
    window, refit_every, n_test : ints (paper: 800, 50, 250).

    Returns
    -------
    DataFrame of daily out-of-sample portfolio returns (one column per model);
    ``.attrs['weights']`` holds the weight paths.
    """
    R = returns if isinstance(returns, pd.DataFrame) else pd.DataFrame(np.asarray(returns))
    Y = R.to_numpy(dtype=float)
    T, d = Y.shape
    if T < window + n_test:
        raise ValueError(f"Need at least window + n_test = {window + n_test} observations, got {T}.")
    start = T - n_test
    idx = R.index[start:]
    out = {name: np.empty(n_test) for name in forecasters}
    wts = {name: np.empty((n_test, d)) for name in forecasters}
    for b0 in range(0, n_test, refit_every):
        k = min(refit_every, n_test - b0)
        t0 = start + b0
        train = Y[t0 - window:t0]
        test = Y[t0:t0 + k]
        for name, f in forecasters.items():
            Sig = f(train, test)
            w_prev = None
            for j in range(k):
                w = gmv_weights(Sig[j], long_only=long_only, w0=w_prev)
                w_prev = w
                wts[name][b0 + j] = w
                out[name][b0 + j] = w @ test[j]
        if verbose:
            print(f"block {b0 // refit_every + 1}: refit on {R.index[t0 - window]} .. {R.index[t0 - 1]}")
    df = pd.DataFrame(out, index=idx)
    if equal_weight:
        df["Equal weight"] = Y[start:].mean(1)
    df.attrs["weights"] = wts
    return df


def performance_table(port: pd.DataFrame, periods: int = 252, title: Optional[str] = None) -> JournalTable:
    """Table 5 of the paper: annualised AV (%), SD (%) and IR = AV/SD."""
    av = port.mean() * periods
    sd = port.std(ddof=1) * np.sqrt(periods)
    frame = pd.DataFrame({"AV": av, "SD": sd, "IR": av / sd})
    return JournalTable(frame, title=title or f"Constrained portfolio performance over the {len(port)}-period out-of-sample window",
                        digits=2, index_name="Model",
                        notes=["AV: annualised average return (%); SD: annualised volatility (%); IR = AV/SD.",
                               "Long-only, fully invested global minimum-variance weights from one-step covariance forecasts."])
