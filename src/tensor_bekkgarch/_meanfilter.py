"""Conditional-mean pre-filter used in Section 8.1: a VAR(p) with intercept whose
lag order is the lowest one for which every filtered series passes the
Ljung-Box test at lags 4, 8, 12 at the 5% level.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ._tables import JournalTable

__all__ = ["ljung_box", "var_filter", "select_var_order", "arch_diagnostics"]


def ljung_box(x, lags: Sequence[int] = (4, 8, 12)) -> pd.DataFrame:
    """Ljung-Box ``Q(h) = n(n+2) sum_{k<=h} r_k^2/(n-k)`` with ``chi2(h)`` p-values.

    Examples
    --------
    >>> import numpy as np
    >>> lb = ljung_box(np.random.default_rng(0).normal(size=500))
    >>> list(lb.columns)
    ['Q', 'p-value']
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.size
    den = np.sum(x ** 2)
    H = max(lags)
    r = np.array([np.sum(x[k:] * x[:-k]) / den for k in range(1, H + 1)])
    rows = []
    for h in lags:
        Q = n * (n + 2) * np.sum(r[:h] ** 2 / (n - np.arange(1, h + 1)))
        rows.append((Q, stats.chi2.sf(Q, h)))
    return pd.DataFrame(rows, index=pd.Index(list(lags), name="lag"), columns=["Q", "p-value"])


def var_filter(Y, p: int) -> pd.DataFrame:
    """OLS residuals of a VAR(p) with intercept (rows ``p..T-1``).

    Examples
    --------
    >>> import numpy as np
    >>> var_filter(np.random.default_rng(0).normal(size=(100, 2)), 2).shape
    (98, 2)
    """
    df = Y if isinstance(Y, pd.DataFrame) else pd.DataFrame(np.asarray(Y, dtype=float))
    A = df.to_numpy(dtype=float)
    T = A.shape[0]
    if p == 0:
        return df - df.mean()
    Z = np.column_stack([np.ones(T - p)] + [A[p - l:T - l] for l in range(1, p + 1)])
    coef, *_ = np.linalg.lstsq(Z, A[p:], rcond=None)
    E = A[p:] - Z @ coef
    return pd.DataFrame(E, index=df.index[p:], columns=df.columns)


def select_var_order(Y, max_p: int = 12, lags: Sequence[int] = (4, 8, 12), alpha: float = 0.05):
    """Lowest VAR order whose residuals all pass Ljung-Box at ``lags`` (Section 8.1).

    Returns ``(p, residuals, table)`` where ``table`` lists the minimum p-value per order.
    """
    rows = []
    chosen = None
    for p in range(0, max_p + 1):
        E = var_filter(Y, p)
        pv = min(ljung_box(E.iloc[:, j], lags)["p-value"].min() for j in range(E.shape[1]))
        rows.append({"p": p, "min LB p-value": pv})
        if chosen is None and pv > alpha:
            chosen = p
            break
    if chosen is None:
        chosen = max_p
    tab = pd.DataFrame(rows).set_index("p")
    return chosen, var_filter(Y, chosen), tab


def arch_diagnostics(E: pd.DataFrame, lags: Sequence[int] = (4, 8, 12)) -> JournalTable:
    """Ljung-Box tests on residuals and on squared residuals (McLeod & Li, 1983) per series."""
    rows, idx = [], []
    for c in E.columns:
        lb = ljung_box(E[c], lags)
        lb2 = ljung_box(E[c] ** 2, lags)
        row = {}
        for h in lags:
            row[f"Q({h})"] = lb.loc[h, "Q"]
            row[f"p({h})"] = lb.loc[h, "p-value"]
        for h in lags:
            row[f"Q2({h})"] = lb2.loc[h, "Q"]
            row[f"p2({h})"] = lb2.loc[h, "p-value"]
        rows.append(row)
        idx.append(str(c))
    return JournalTable(pd.DataFrame(rows, index=idx), title="Ljung-Box tests on residuals (Q) and squared residuals (Q2)",
                        digits=3, index_name="Series",
                        notes=["Q2 is the McLeod-Li test for ARCH effects; small p2 motivates a conditional covariance model."])
