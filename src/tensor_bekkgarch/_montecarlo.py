"""Monte Carlo experiments of Section 7 (Tables 1, S.1-S.2; Figures 1-2).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

All experiments thread one ``numpy.random.SeedSequence`` and spawn an
independent child stream per replication, so results are reproducible and
identical for any ``n_jobs``.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ._model import TensorBEKK
from ._params import TBEKKParams
from ._simulate import portmanteau_design, simulate_tbekk, spillover_design
from ._tables import JournalTable

__all__ = ["mc_qmle", "mc_spillover", "mc_portmanteau"]


def _run(fn, seeds, n_jobs):
    if n_jobs == 1:
        return [fn(s) for s in seeds]
    try:
        from joblib import Parallel, delayed
    except ImportError:  # pragma: no cover
        return [fn(s) for s in seeds]
    return Parallel(n_jobs=n_jobs)(delayed(fn)(s) for s in seeds)


def _qmle_rep(args):
    seed, T, dist, df, fit_kw = args
    P = TBEKKParams.paper_design()
    rng = np.random.default_rng(seed)
    X = simulate_tbekk(P, T, dist=dist, df=df, rng=rng)
    try:
        r = TensorBEKK(X, dims=(2, 2)).fit(start=P, **fit_kw)
        return r.qmle.theta, r.bse.to_numpy()
    except Exception:  # pragma: no cover
        return None


def mc_qmle(T: int = 1000, reps: int = 1000, dist: str = "normal", df: float = 10.0, seed: int = 2026,
            n_jobs: int = 1, true_start: bool = True, **fit_kw) -> JournalTable:
    """Table 1: bias, RMSE and average sandwich SE (ASE) of the QMLE in design (7.1).

    ``true_start=True`` starts the optimiser at the true values (common practice in
    simulation studies; set False to use the default data-driven starts).
    """
    P = TBEKKParams.paper_design()
    ss = np.random.SeedSequence(seed).spawn(reps)
    kw = dict(fit_kw)
    if not true_start:
        def job(s):
            rng = np.random.default_rng(s)
            X = simulate_tbekk(P, T, dist=dist, df=df, rng=rng)
            r = TensorBEKK(X, dims=(2, 2)).fit(**kw)
            return r.qmle.theta, r.bse.to_numpy()
    else:
        def job(s):
            return _qmle_rep((s, T, dist, df, kw))
    outs = [o for o in _run(job, ss, n_jobs) if o is not None]
    th = np.array([o[0] for o in outs])
    se = np.array([o[1] for o in outs])
    true = P.theta
    bias = th.mean(0) - true
    rmse = np.sqrt(np.mean((th - true) ** 2, axis=0))
    ase = np.nanmean(se, axis=0)
    frame = pd.DataFrame({"True": true, "Bias": bias, "RMSE": rmse, "ASE": ase}, index=P.names)
    return JournalTable(frame, title=f"QMLE finite-sample performance (T = {T}, {dist}, {len(outs)} replications)",
                        digits=3, index_name="Parameter",
                        notes=["Design (7.1) of Gong & Jiang (2026). ASE = mean sandwich standard error."])


def mc_spillover(design: str = "S1", taus: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6), T: int = 1000,
                 reps: int = 200, mode: int = 2, level: float = 0.05, seed: int = 2026, n_jobs: int = 1,
                 **fit_kw) -> pd.DataFrame:
    """Figure 1: empirical rejection rates of the mode-2 factor-specific and joint LM tests."""
    which = "A" if design.upper() == "S1" else "B"
    rows = []
    for tau in taus:
        P = spillover_design(design, tau)
        ss = np.random.SeedSequence([seed, int(1000 * tau)]).spawn(reps)

        def job(s):
            rng = np.random.default_rng(s)
            X = simulate_tbekk(P, T, rng=rng)
            r = TensorBEKK(X, dims=(2, 2)).fit(start=P, **fit_kw)
            return (r.spillover_test(mode, which)["pvalue"], r.spillover_test(mode, "dyn")["pvalue"])

        res = np.array(_run(job, ss, n_jobs))
        rows.append({"tau": tau, "test": f"H^{which}_0,{mode}", "rejection": float(np.mean(res[:, 0] < level)), "T": T})
        rows.append({"tau": tau, "test": f"H^dyn_0,{mode}", "rejection": float(np.mean(res[:, 1] < level)), "T": T})
    return pd.DataFrame(rows)


def mc_portmanteau(design: str = "P1", deltas: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0), T: int = 1000,
                   lags: Sequence[int] = (4, 6, 8, 10), reps: int = 200, level: float = 0.05, seed: int = 2026,
                   n_jobs: int = 1, **fit_kw) -> pd.DataFrame:
    """Figure 2: size/power of ``Q_T(h)`` against the lag-2 alternatives P1 / P2."""
    rows = []
    P0 = TBEKKParams.paper_design()
    for delta in deltas:
        ss = np.random.SeedSequence([seed, int(1000 * delta)]).spawn(reps)

        def job(s):
            rng = np.random.default_rng(s)
            X = portmanteau_design(T, design, delta, rng=rng)
            r = TensorBEKK(X, dims=(2, 2)).fit(start=P0, **fit_kw)
            tab = r.portmanteau(lags)
            return [tab.details[h]["pvalue"] for h in lags]

        pv = np.array(_run(job, ss, n_jobs))
        for j, h in enumerate(lags):
            rows.append({"delta": delta, "h": f"h = {h}", "rejection": float(np.mean(pv[:, j] < level)), "T": T})
    return pd.DataFrame(rows)
