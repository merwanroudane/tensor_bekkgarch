"""The T-BEKK estimator and its results object.

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

Reference
---------
Gong, H. and Jiang, F. (2026). Tensor-BEKK: Conditional covariance modeling and
inference for tensor-valued time series. arXiv:2609.18157 [econ.EM].
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats

from ._core import (
    correlation_from_cov,
    covariance_path,
    filter_full,
    initial_H,
    kinds_array,
    loglik_grad,
    standardized_residuals,
)
from ._estimation import QMLEOutput, qmle, starting_values
from ._inference import intensity, intensity_gradient, lm_statistic, portmanteau_statistic, sandwich
from ._params import TBEKKParams, n_free_params
from ._tables import JournalTable, fmt_num, stars
from ._tensor import partial_trace

__all__ = ["TensorBEKK", "TensorBEKKResults", "tbekk", "prepare_tensor_data"]


# ---------------------------------------------------------------------------
# data handling
# ---------------------------------------------------------------------------
def prepare_tensor_data(data, dims: Optional[Sequence[int]] = None, mode_labels=None):
    """Return ``(X (T, d), dims, index, cell_labels, mode_labels)``.

    ``data`` may be

    * an array ``(T, d_1, ..., d_m)`` of tensors (dims inferred);
    * an array or DataFrame ``(T, d)`` whose columns are already in ``vec`` order
      (mode-1 index fastest), with ``dims`` given; without ``dims`` the model is the
      classical vector BEKK(1,1) (``m = 1``).

    Examples
    --------
    >>> import numpy as np
    >>> X, dims, *_ = prepare_tensor_data(np.zeros((10, 2, 3)))
    >>> X.shape, dims
    ((10, 6), (2, 3))
    """
    index = None
    colnames = None
    if isinstance(data, pd.DataFrame):
        index = data.index
        colnames = [str(c) for c in data.columns]
        arr = data.to_numpy(dtype=float)
    elif isinstance(data, pd.Series):
        raise ValueError("`data` must be 2-D (T x d) or a stack of tensors (T x d1 x ... x dm).")
    else:
        arr = np.asarray(data, dtype=float)
    if arr.ndim < 2:
        raise ValueError("`data` must be 2-D (T x d) or a stack of tensors (T x d1 x ... x dm).")
    if arr.ndim >= 3:
        T = arr.shape[0]
        tdims = tuple(int(s) for s in arr.shape[1:])
        if dims is not None and tuple(dims) != tdims:
            raise ValueError(f"`dims`={tuple(dims)} disagrees with the tensor shape {tdims}.")
        dims = tdims
        m = len(dims)
        X = np.transpose(arr, (0,) + tuple(range(m, 0, -1))).reshape(T, -1)
    else:
        X = arr
        if dims is None:
            dims = (X.shape[1],)
        dims = tuple(int(d) for d in dims)
        if int(np.prod(dims)) != X.shape[1]:
            raise ValueError(f"`dims`={dims} implies d={int(np.prod(dims))} but data has {X.shape[1]} columns.")
    if not np.all(np.isfinite(X)):
        raise ValueError("`data` contains NaN or infinite values; remove or impute them first.")
    m = len(dims)
    if mode_labels is None:
        mode_labels = [[str(i + 1) for i in range(dk)] for dk in dims]
    else:
        mode_labels = [[str(s) for s in lab] for lab in mode_labels]
        if len(mode_labels) != m or any(len(l) != dk for l, dk in zip(mode_labels, dims)):
            raise ValueError("`mode_labels` must give one list of d_k labels per mode.")
    if colnames is not None:
        cell_labels = colnames
    else:
        cell_labels = []
        for pos in range(X.shape[1]):
            idx = np.unravel_index(pos, dims, order="F")
            cell_labels.append("|".join(mode_labels[k][i] for k, i in enumerate(idx)))
    return np.ascontiguousarray(X), dims, index, cell_labels, mode_labels


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class TensorBEKK:
    """Tensor-BEKK(1,1) model of Gong & Jiang (2026), eqs. (2.1)-(2.2).

    ``x_t = vec(X_t) = H_t^{1/2} eta_t``,
    ``H_t = Omega + A x_{t-1} x_{t-1}^T A^T + B H_{t-1} B^T`` with
    ``Omega = Omega_m (x) ... (x) Omega_1``, ``A = A_m (x) ... (x) A_1``,
    ``B = B_m (x) ... (x) B_1``.

    Parameters
    ----------
    data : array (T, d_1, ..., d_m), or array / DataFrame (T, d) in vec order
        Centred tensor-valued time series (``E(X_t | F_{t-1}) = 0``).
    dims : tuple of int, optional
        Mode dimensions when ``data`` is 2-D. ``dims=(d,)`` gives the classical
        BEKK(1,1) model (``m = 1``).
    mode_names : list of str, optional
        A name per mode (e.g. ``["Currency group", "Position"]``).
    mode_labels : list of list of str, optional
        Level labels per mode, used in tables and figures.
    demean : bool, default False
        Subtract the entrywise sample mean first (Section 8.2 centres returns this way).
    H0 : {'identity', 'sample'} or ndarray, default 'identity'
        Initial ``H_0`` of the feasible recursion (Section 3.1 uses ``I_d``).

    Examples
    --------
    >>> import tensor_bekkgarch as tb
    >>> X = tb.simulate_tbekk(tb.TBEKKParams.paper_design(), T=300, seed=0)
    >>> res = tb.TensorBEKK(X, dims=(2, 2)).fit(maxiter=30)
    >>> res.nparams
    19
    """

    def __init__(self, data, dims: Optional[Sequence[int]] = None, mode_names: Optional[Sequence[str]] = None,
                 mode_labels=None, demean: bool = False, H0: Union[str, np.ndarray] = "identity"):
        X, dims, index, cell_labels, mode_labels = prepare_tensor_data(data, dims, mode_labels)
        self.raw_mean = X.mean(0)
        if demean:
            X = X - self.raw_mean
        self.X = X
        self.dims = dims
        self.m = len(dims)
        self.d = int(np.prod(dims))
        self.T = X.shape[0]
        self.index = index
        self.cell_labels = cell_labels
        self.mode_labels = mode_labels
        self.mode_names = list(mode_names) if mode_names is not None else [f"Mode {k + 1}" for k in range(self.m)]
        if len(self.mode_names) != self.m:
            raise ValueError("`mode_names` must have one entry per mode.")
        self.H0 = H0
        self.H0_matrix = initial_H(X, H0)
        self.param_names = TBEKKParams.names_for(dims)
        self.nparams = n_free_params(dims)
        if self.T < max(50, 3 * self.nparams):
            raise ValueError(
                f"T={self.T} is too short for {self.nparams} free parameters; need at least "
                f"{max(50, 3 * self.nparams)} observations.")
        self.demean = demean

    # ------------------------------------------------------------ likelihood
    def loglike(self, params: Union[TBEKKParams, np.ndarray]) -> float:
        """Gaussian log-likelihood ``-T/2 [L~_T(theta) + d log(2 pi)]`` at ``params``."""
        P = params if isinstance(params, TBEKKParams) else TBEKKParams.from_theta(params, self.dims)
        dOm, dA, dB = P.derivative_arrays()
        L, _ = loglik_grad(self.X, P.Omega, P.A_global, P.B_global, self.H0_matrix, dOm, dA, dB,
                           kinds_array(P.index), want_grad=False)
        return -0.5 * self.T * (L + self.d * np.log(2 * np.pi))

    def starting_values(self, a2: float = 0.05, b2: float = 0.90) -> TBEKKParams:
        return starting_values(self.X, self.dims, a2, b2)

    def fit(self, start: Optional[TBEKKParams] = None, stationary: bool = True, method: str = "auto",
            maxiter: int = 2000, tol: float = 1e-9, n_starts: int = 1, seed: Optional[int] = None,
            verbose: bool = False) -> "TensorBEKKResults":
        """Gaussian QMLE (3.1) and sandwich inference (Theorem 3.6, Corollary 3.7).

        Parameters
        ----------
        start : TBEKKParams, optional
            Starting values (default: best of a grid of diagonal starts).
        stationary : bool, default True
            Impose ``rho(A (x) A + B (x) B) < 1`` (2.7) during estimation, as in Section 8.1.
        method : {'auto', 'L-BFGS-B', 'SLSQP'}
        maxiter, tol : optimiser controls.
        n_starts : int
            Additional randomly perturbed starts (``seed`` controls them).
        verbose : bool

        Returns
        -------
        TensorBEKKResults
        """
        out = qmle(self.X, self.dims, start=start, H0=self.H0_matrix, stationary=stationary, method=method,
                   maxiter=maxiter, tol=tol, n_starts=n_starts, seed=seed, verbose=verbose)
        return TensorBEKKResults(self, out)

    def filter(self, params: TBEKKParams, data=None) -> np.ndarray:
        """Conditional covariances ``H_1..H_{T+1}`` at fixed ``params`` (optionally on new ``data``)."""
        X = self.X if data is None else prepare_tensor_data(data, self.dims)[0]
        return covariance_path(X, params.Omega, params.A_global, params.B_global, self.H0_matrix)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
class TensorBEKKResults:
    """Results of a T-BEKK fit.

    Main attributes
    ---------------
    params : TBEKKParams          normalised mode-specific factors ``C_k, A_k, B_k``
    theta, bse, tvalues, pvalues : Series indexed by parameter name
    cov_params : DataFrame       ``V_T / T`` with ``V_T = J^{-1} I J^{-1}`` (Cor. 3.7)
    J, I : ndarray               eqs. (3.3)-(3.4)
    H : ndarray (T, d, d)        filtered conditional covariances ``H~_t(theta_hat)``
    llf, aic, bic                Gaussian log-likelihood and information criteria
    spectral_radius              ``rho(A (x) A + B (x) B)`` (eq. 2.7)
    """

    def __init__(self, model: TensorBEKK, qout: QMLEOutput):
        self.model = model
        self.qmle = qout
        self.dims = model.dims
        self.T = model.T
        self.d = model.d
        self.params = TBEKKParams.from_theta(qout.theta, model.dims)
        self.names = model.param_names
        self.nparams = len(self.names)
        self._full = self._filter(self.params)
        self.J = self._full["J"]
        self.I = self._full["I"]
        self.V = sandwich(self.J, self.I)
        se = np.sqrt(np.maximum(np.diag(self.V), 0) / self.T)
        th = qout.theta
        self.theta = pd.Series(th, index=self.names, name="coef")
        self.bse = pd.Series(se, index=self.names, name="std err")
        with np.errstate(divide="ignore", invalid="ignore"):
            z = th / se
        self.tvalues = pd.Series(z, index=self.names, name="z")
        self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(z)), index=self.names, name="P>|z|")
        self.cov_params = pd.DataFrame(self.V / self.T, index=self.names, columns=self.names)
        self.H = self._full["H"]
        self.llf = -0.5 * self.T * (self._full["ell"].mean() + self.d * np.log(2 * np.pi))
        self.aic = -2 * self.llf + 2 * self.nparams
        self.bic = -2 * self.llf + np.log(self.T) * self.nparams
        self.spectral_radius = qout.spectral_radius
        self.converged = qout.success
        self._restricted: Dict[str, dict] = {}

    # ---------------------------------------------------------- internals
    def _filter(self, P: TBEKKParams, store_dH: bool = False):
        dOm, dA, dB = P.derivative_arrays()
        return filter_full(self.model.X, P.Omega, P.A_global, P.B_global, self.model.H0_matrix,
                           dOm, dA, dB, kinds_array(P.index), store_dH=store_dH)

    @property
    def index(self):
        return self.model.index

    def _time_index(self):
        return self.model.index if self.model.index is not None else pd.RangeIndex(self.T)

    # ------------------------------------------------------- core outputs
    @property
    def A(self) -> List[np.ndarray]:
        return self.params.A

    @property
    def B(self) -> List[np.ndarray]:
        return self.params.B

    @property
    def C(self) -> List[np.ndarray]:
        return self.params.C

    @property
    def Omega(self) -> List[np.ndarray]:
        return self.params.Omega_modes

    def conf_int(self, level: float = 0.95) -> pd.DataFrame:
        """Wald confidence intervals from the sandwich SEs."""
        z = stats.norm.ppf(0.5 + level / 2)
        lo = self.theta - z * self.bse
        hi = self.theta + z * self.bse
        a = (1 - level) / 2
        return pd.DataFrame({f"{a:.3f}": lo, f"{1 - a:.3f}": hi})

    def std_resid(self, method: str = "symmetric") -> pd.DataFrame:
        """Standardised residuals ``eta_t = H_t^{-1/2} x_t``."""
        e = standardized_residuals(self.model.X, self.H, method)
        return pd.DataFrame(e, index=self._time_index(), columns=self.model.cell_labels)

    @property
    def quadratic_residuals(self) -> np.ndarray:
        """``u_t = x_t^T H~_t^{-1} x_t - d`` (Section 5)."""
        return self._full["s"] - self.d

    def conditional_volatility(self) -> pd.DataFrame:
        """Conditional standard deviations ``sqrt(diag H_t)``."""
        sd = np.sqrt(np.diagonal(self.H, axis1=1, axis2=2))
        return pd.DataFrame(sd, index=self._time_index(), columns=self.model.cell_labels)

    def conditional_correlation(self) -> np.ndarray:
        """Conditional correlation matrices ``(T, d, d)``."""
        return correlation_from_cov(self.H)

    def correlation_frame(self) -> pd.DataFrame:
        """All pairwise conditional correlations as a DataFrame (one column per pair)."""
        R = self.conditional_correlation()
        cols, data = [], []
        lab = self.model.cell_labels
        for i, j in itertools.combinations(range(self.d), 2):
            cols.append(f"{lab[i]} ~ {lab[j]}")
            data.append(R[:, i, j])
        return pd.DataFrame(np.column_stack(data), index=self._time_index(), columns=cols)

    def mode_covariances(self, mode: Optional[int] = None):
        """Mode-specific conditional covariances ``Sigma_{k,t}`` of eq. (2.5)-(2.6)
        (partial trace of ``H_t``). Returns a list (or one array if ``mode`` is given)
        of arrays ``(T, d_k, d_k)``."""
        out = [partial_trace(self.H, self.dims, k) for k in range(len(self.dims))]
        return out if mode is None else out[int(mode) - 1]

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """``E_T(H_{T+j})``, ``j = 1..horizon``: ``H_{T+1}`` from the recursion, then
        ``H_{T+j|T} = Omega + A H_{T+j-1|T} A^T + B H_{T+j-1|T} B^T`` for ``j >= 2``."""
        P = self.params
        Om, A, B = P.Omega, P.A_global, P.B_global
        H1 = covariance_path(self.model.X, Om, A, B, self.model.H0_matrix)[-1]
        out = [H1]
        for _ in range(1, int(horizon)):
            Hp = out[-1]
            out.append(Om + A @ Hp @ A.T + B @ Hp @ B.T)
        return np.stack(out)

    def unconditional_covariance(self) -> np.ndarray:
        return self.params.unconditional_cov()

    # -------------------------------------------------- spillover inference
    def spillover_intensity(self, mode: Optional[int] = None, level: float = 0.95) -> pd.DataFrame:
        """Spillover intensities ``pi^A_k``, ``pi^B_k`` (eq. 4.1) with delta-method SEs
        and CIs (eq. 4.4, Theorem 4.2): ``g(theta_hat) +/- z sigma_hat / sqrt(T)``.

        The CI is valid away from the zero-spillover boundary only (Theorem 4.2).
        """
        modes = range(1, len(self.dims) + 1) if mode is None else [int(mode)]
        z = stats.norm.ppf(0.5 + level / 2)
        rows = []
        for k in modes:
            for kind in ("A", "B"):
                M = (self.A if kind == "A" else self.B)[k - 1]
                g = intensity(M)
                G = intensity_gradient(M)
                grad = np.zeros(self.nparams)
                for r, (kk, kd, i, j) in enumerate(self.params.index):
                    if kk == k - 1 and kd == kind:
                        grad[r] = G[i, j]
                sig2 = float(grad @ self.V @ grad)
                se = np.sqrt(max(sig2, 0) / self.T)
                rows.append({"mode": k, "factor": kind, "intensity": g, "std err": se,
                             "ci low": max(0.0, g - z * se), "ci high": min(1.0, g + z * se)})
        df = pd.DataFrame(rows)
        df.index = [f"pi^{r['factor']}_{r['mode']}" for r in rows]
        return df

    def restricted_fit(self, mode: int, which: str = "dyn", **fit_kw):
        """Restricted QMLE over ``Theta^{j,0}_k`` (Section 4), ``which`` in {'A','B','dyn'}."""
        which = which if which == "dyn" else which.upper()
        key = f"{mode}:{which}"
        if key in self._restricted:
            return self._restricted[key]
        kinds = ("A", "B") if which == "dyn" else (which,)
        pos = np.concatenate([self.params.positions(mode, kd, "off") for kd in kinds]).astype(int)
        if pos.size == 0:
            raise ValueError(f"Mode {mode} has d_k = 1: no off-diagonal entries to test.")
        th0 = self.qmle.theta.copy()
        th0[pos] = 0.0
        start = TBEKKParams.from_theta(th0, self.dims)
        if start.spectral_radius() >= 0.999:
            start = None
        fixed = {int(r): 0.0 for r in pos}
        kw = dict(stationary=True, method="auto")
        kw.update(fit_kw)
        out = qmle(self.model.X, self.dims, start=start, fixed=fixed, H0=self.model.H0_matrix, **kw)
        Pr = TBEKKParams.from_theta(out.theta, self.dims)
        full = self._filter(Pr)
        res = {"qmle": out, "params": Pr, "positions": pos, "full": full}
        self._restricted[key] = res
        return res

    def spillover_test(self, mode: int = 1, which: str = "dyn", **fit_kw) -> dict:
        """Restricted score (LM) test of eq. (4.3) for ``H^A_{0,k}``, ``H^B_{0,k}`` or
        ``H^dyn_{0,k}`` (eq. 4.2); asymptotically ``chi2`` with ``d_k(d_k-1)`` or
        ``2 d_k(d_k-1)`` d.f. (Theorem 4.1)."""
        r = self.restricted_fit(mode, which, **fit_kw)
        pos = r["positions"]
        full = r["full"]
        R = np.zeros((pos.size, self.nparams))
        R[np.arange(pos.size), pos] = 1.0
        s_bar = full["scores"].mean(0)
        stat, df, pv = lm_statistic(s_bar, full["J"], full["I"], R, self.T)
        labels = {"A": "off(A_{k}) = 0", "B": "off(B_{k}) = 0", "dyn": "off(A_{k}) = off(B_{k}) = 0"}
        w = which if which == "dyn" else which.upper()
        return {"mode": int(mode), "hypothesis": w, "null": labels[w].format(k=mode), "df": df,
                "statistic": stat, "pvalue": pv, "restricted_llf":
                    -0.5 * self.T * (full["ell"].mean() + self.d * np.log(2 * np.pi))}

    def spillover_tests(self, modes: Optional[Sequence[int]] = None, **fit_kw) -> JournalTable:
        """Table 4 of the paper: LM tests for ``H^A``, ``H^B`` and ``H^dyn`` for each mode."""
        modes = [k + 1 for k in range(len(self.dims)) if self.dims[k] > 1] if modes is None else list(modes)
        rows, idx = [], []
        for k in modes:
            for w in ("A", "B", "dyn"):
                t = self.spillover_test(k, w, **fit_kw)
                idx.append(f"H{'^' + w if w != 'dyn' else '^dyn'}_0,{k}: {t['null']}")
                rows.append({"df": t["df"], "Statistic": t["statistic"], "p-value": t["pvalue"],
                             "": stars(t["pvalue"])})
        frame = pd.DataFrame(rows, index=idx)
        frame["df"] = frame["df"].astype(int)
        return JournalTable(frame, title="Mode-specific spillover score tests (Gong & Jiang, eq. 4.3)",
                            index_name="Null hypothesis", digits=3,
                            notes=["LM statistic evaluated at the restricted QMLE with sandwich V = J^-1 I J^-1;",
                                   "asymptotically chi2(df) under H0 (Theorem 4.1). *** p<0.01, ** p<0.05, * p<0.10."])

    # ------------------------------------------------------------ diagnostics
    def portmanteau(self, lags: Union[int, Sequence[int]] = (6, 8, 10, 12), naive: bool = False,
                    psi: str = "auto") -> JournalTable:
        """Portmanteau test ``Q_T(h)`` on quadratic-form residuals (eqs. 5.1-5.4, Theorem 5.1).

        ``naive=True`` drops the parameter-estimation correction (``Psi_h = I_h``) and is
        provided for comparison only."""
        lags = [int(lags)] if np.isscalar(lags) else [int(h) for h in lags]
        u = self.quadratic_residuals
        cols = {}
        for h in lags:
            r = portmanteau_statistic(u, self._full["gtr"], self._full["scores"], self.J, self.I, h, naive, psi)
            cols[h] = r
        frame = pd.DataFrame({f"h = {h}": [cols[h]["Q"], cols[h]["pvalue"]] for h in lags},
                             index=["Q_T(h)", "p-value"])
        notes = ["Q_T(h) = T rho_h' Psi_h^-1 rho_h on u_t = x_t' H_t^-1 x_t - d; chi2(h) under H0 (Thm 5.1)."
                 + (" Naive version (Psi_h = I)." if naive else "")]
        opg = [h for h in lags if cols[h]["psi_method"] == "opg"]
        if opg:
            notes.append("Psi_h for h in " + str(opg) + " estimated by the outer product of influence functions "
                         "(the eq. 5.2 plug-in was not positive definite).")
        tab = JournalTable(frame, title="Portmanteau diagnostic tests (Gong & Jiang, Section 5)", digits=3,
                           index_name="Lag h", notes=notes)
        tab.details = cols
        return tab

    def residual_acf(self, nlags: int = 20, psi: str = "auto") -> pd.DataFrame:
        """``rho_hat(l)`` of the quadratic-form residuals with the parameter-corrected
        standard error ``sqrt(Psi_ll / T)`` of Theorem 5.1."""
        r = portmanteau_statistic(self.quadratic_residuals, self._full["gtr"], self._full["scores"], self.J,
                                  self.I, nlags, psi="opg" if psi == "opg" else "auto")
        return pd.DataFrame({"acf": r["rho"], "se": r["se"], "se_naive": 1 / np.sqrt(self.T)},
                            index=pd.Index(range(1, nlags + 1), name="lag"))

    # ------------------------------------------------------------- tables
    def to_frame(self, level: float = 0.95) -> pd.DataFrame:
        ci = self.conf_int(level)
        df = pd.concat([self.theta, self.bse, self.tvalues, self.pvalues, ci], axis=1)
        return df

    def summary(self, level: float = 0.95, digits: int = 4) -> JournalTable:
        """Journal-style parameter table with sandwich SEs, z, p, CI and stars."""
        ci = self.conf_int(level)
        rows = []
        for nm in self.names:
            p = self.pvalues[nm]
            rows.append([fmt_num(self.theta[nm], digits) + stars(p), self.bse[nm], self.tvalues[nm], p,
                         ci.iloc[:, 0][nm], ci.iloc[:, 1][nm]])
        a = (1 - level) / 2
        frame = pd.DataFrame(rows, index=self.names,
                             columns=["Coef.", "Std.Err.", "z", "P>|z|", f"[{a:.3f}", f"{1 - a:.3f}]"])
        sections = {}
        for r, (k, kind, i, j) in enumerate(self.params.index):
            nm = self.names[r]
            prev = self.params.index[r - 1] if r else None
            if prev is None or prev[0] != k or prev[1] != kind:
                what = {"C": "intercept factor C", "A": "ARCH factor A", "B": "GARCH factor B"}[kind]
                sections[nm] = f"  {self.model.mode_names[k]} -- {what}{k + 1}"
        dims_s = " x ".join(str(d) for d in self.dims)
        header = [
            ("Model", f"T-BEKK(1,1), m = {len(self.dims)}"),
            ("Tensor dims", dims_s),
            ("Observations", self.T),
            ("Free parameters", self.nparams),
            ("Log-likelihood", f"{self.llf:.3f}"),
            ("AIC", f"{self.aic:.3f}"),
            ("BIC", f"{self.bic:.3f}"),
            ("rho(A(x)A + B(x)B)", f"{self.spectral_radius:.5f}"),
            ("Vector BEKK params", n_free_params((self.d,))),
            ("Optimiser", f"{self.qmle.method} ({'converged' if self.converged else 'NOT converged'})"),
        ]
        notes = [
            "Sandwich standard errors from V = J^-1 I J^-1 (Theorem 3.6, eqs. 3.3-3.4).",
            "Normalisation (Assumption 2.4): (C_k)11 = (A_k)11 = (B_k)11 = 1 for k >= 2; Omega_k = C_k C_k'.",
            "*** p<0.01, ** p<0.05, * p<0.10.",
        ]
        return JournalTable(frame, title="Tensor-BEKK Gaussian QMLE results", header=header, notes=notes,
                            digits=digits, index_name="Parameter", sections=sections)

    def matrices_table(self, digits: int = 3) -> JournalTable:
        """Table 2 of the paper: every factor ``C_k, A_k, B_k`` entry with its SE in parentheses."""
        dmax = max(self.dims)
        cols = [f"({i + 1},{j + 1})" for j in range(dmax) for i in range(dmax)]
        se_map = {(k, kd, i, j): self.bse.iloc[r] for r, (k, kd, i, j) in enumerate(self.params.index)}
        rows, idx = [], []
        for k, dk in enumerate(self.dims):
            for kind, mats in (("C", self.C), ("A", self.A), ("B", self.B)):
                M = mats[k]
                row = {}
                for j in range(dmax):
                    for i in range(dmax):
                        c = f"({i + 1},{j + 1})"
                        if i >= dk or j >= dk:
                            row[c] = ""
                        elif (k, kind, i, j) in se_map:
                            row[c] = f"{M[i, j]:.{digits}f} ({se_map[(k, kind, i, j)]:.{digits}f})"
                        elif kind == "C" and i < j:
                            row[c] = "0"
                        else:
                            row[c] = "1"
                rows.append(row)
                idx.append(f"{kind}{k + 1}")
        frame = pd.DataFrame(rows, index=idx, columns=cols)
        frame = frame.loc[:, (frame != "").any(axis=0)]
        return JournalTable(frame, title="QMLEs and estimated standard errors (cf. Gong & Jiang, Table 2)",
                            index_name="Component",
                            notes=["Values in parentheses are sandwich SEs. Unit entries are imposed by normalisation,",
                                   "and the zero entries in C_k arise from their Cholesky forms."])

    def to_latex(self, **kw) -> str:
        return self.summary().to_latex(**kw)

    def to_markdown(self) -> str:
        return self.summary().to_markdown()

    def __repr__(self) -> str:  # pragma: no cover
        return (f"<TensorBEKKResults dims={self.dims} T={self.T} p={self.nparams} llf={self.llf:.3f} "
                f"rho={self.spectral_radius:.4f}>")

    # ------------------------------------------------------------- plots
    def plot_volatility(self, **kw):
        from ._plots import plot_volatility
        return plot_volatility(self, **kw)

    def plot_correlations(self, **kw):
        from ._plots import plot_correlations
        return plot_correlations(self, **kw)

    def plot_coefficients(self, **kw):
        from ._plots import plot_coefficient_heatmaps
        return plot_coefficient_heatmaps(self, **kw)

    def plot_mode_covariances(self, **kw):
        from ._plots import plot_mode_covariances
        return plot_mode_covariances(self, **kw)

    def plot_residual_acf(self, **kw):
        from ._plots import plot_residual_acf
        return plot_residual_acf(self, **kw)

    def plot_spillover(self, **kw):
        from ._plots import plot_spillover_intensity
        return plot_spillover_intensity(self, **kw)

    def plot_covariance_heatmap(self, **kw):
        from ._plots import plot_covariance_heatmap
        return plot_covariance_heatmap(self, **kw)

    def plot_covariance_surface(self, **kw):
        from ._plots import plot_covariance_surface
        return plot_covariance_surface(self, **kw)

    def plot_diagnostics(self, **kw):
        from ._plots import plot_diagnostics
        return plot_diagnostics(self, **kw)


def tbekk(data, dims: Optional[Sequence[int]] = None, **kwargs) -> TensorBEKKResults:
    """One-call T-BEKK estimation: ``tbekk(X)`` = ``TensorBEKK(X, dims).fit()``.

    Model keywords (``mode_names``, ``mode_labels``, ``demean``, ``H0``) go to
    :class:`TensorBEKK`; everything else to :meth:`TensorBEKK.fit`.

    Examples
    --------
    >>> import tensor_bekkgarch as tb
    >>> X = tb.simulate_tbekk(tb.TBEKKParams.paper_design(), T=300, seed=0)
    >>> res = tb.tbekk(X, dims=(2, 2), maxiter=30)
    >>> res.theta.size
    19
    """
    model_kw = {k: kwargs.pop(k) for k in ("mode_names", "mode_labels", "demean", "H0") if k in kwargs}
    return TensorBEKK(data, dims=dims, **model_kw).fit(**kwargs)
