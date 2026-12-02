"""Tensor-Factor-BEKK (TF-BEKK): Section 6 of Gong & Jiang (2026).

Author: Dr Merwan Roudane <merwanroudane920@gmail.com>

Step -> equation map
--------------------
* modewise second moment ``M_k = (T d_{-k})^{-1} sum_t X_t,(k) X_t,(k)^T``,
  ``P_k = Proj_{r_k}(M_k)``                                              eq. (6.6)
* oriented basis ``U_k = P_k J_k (J_k^T P_k J_k)^{-1/2}``, ``R_k = sqrt(d_k) U_k``   eq. (6.7)
* factors ``S_t = X_t x_1 U_1^T/sqrt(d_1) ... x_m U_m^T/sqrt(d_m)``      eq. (6.8)
* second-step QMLE of the latent T-BEKK on ``s_t = vec(S_t)``             eq. (6.12)
* ``Sigma_{x,t} = R H_{f,t} R^T + Sigma_e``, ``R = R_m (x) ... (x) R_1``    Section 6.1
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ._core import covariance_path
from ._model import TensorBEKK, TensorBEKKResults, prepare_tensor_data
from ._shrinkage import cov_shrink
from ._tables import JournalTable
from ._tensor import kron_modes, unfold, unvec

__all__ = ["TensorFactorBEKK", "TFBEKKResults", "modewise_pca", "select_ranks", "tfbekk"]


def _sym_inv_sqrt(M):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return (V / np.sqrt(w)) @ V.T


def modewise_second_moments(X: np.ndarray, dims: Sequence[int]):
    """``M_k`` of eq. (6.6) for every mode (``X`` is ``(T, d)`` in vec order)."""
    T = X.shape[0]
    d = int(np.prod(dims))
    tens = X.reshape((T,) + tuple(dims)[::-1]).transpose((0,) + tuple(range(len(dims), 0, -1)))
    out = []
    for k, dk in enumerate(dims):
        Mk = np.zeros((dk, dk))
        for t in range(T):
            U = unfold(tens[t], k)
            Mk += U @ U.T
        out.append(Mk / (T * d / dk))
    return out


def modewise_pca(X: np.ndarray, dims: Sequence[int], ranks: Sequence[int], J=None):
    """Modewise PCA (6.6) with the orientation (6.7).

    Returns a dict with ``P`` (projectors), ``U`` (oriented orthonormal bases),
    ``R = sqrt(d_k) U``, ``eigvals`` (eigenvalues of ``M_k``, descending) and ``J``.
    ``J_k`` defaults to the first ``r_k`` columns of ``I_{d_k}`` (a prespecified
    reference matrix; Assumption S.2.4 of the supplement requires ``J_k^T P_k J_k``
    to be non-singular).
    """
    dims = tuple(int(d) for d in dims)
    ranks = tuple(int(r) for r in ranks)
    if len(ranks) != len(dims) or any(r < 1 or r > d for r, d in zip(ranks, dims)):
        raise ValueError(f"`ranks`={ranks} must satisfy 1 <= r_k <= d_k for dims={dims}.")
    Ms = modewise_second_moments(X, dims)
    P, U, R, ev, Js = [], [], [], [], []
    for k, (dk, rk) in enumerate(zip(dims, ranks)):
        w, V = np.linalg.eigh(Ms[k])
        o = np.argsort(w)[::-1]
        w, V = w[o], V[:, o]
        Vk = V[:, :rk]
        Pk = Vk @ Vk.T
        Jk = np.eye(dk)[:, :rk] if J is None or J[k] is None else np.asarray(J[k], dtype=float)
        G = Jk.T @ Pk @ Jk
        if np.linalg.cond(G) > 1e10:
            raise ValueError(f"J_{k + 1}^T P_{k + 1} J_{k + 1} is singular: choose another reference matrix J_{k + 1}.")
        Uk = Pk @ Jk @ _sym_inv_sqrt(G)
        P.append(Pk)
        U.append(Uk)
        R.append(np.sqrt(dk) * Uk)
        ev.append(w)
        Js.append(Jk)
    return {"P": P, "U": U, "R": R, "eigvals": ev, "J": Js, "M": Ms}


def select_ranks(X: np.ndarray, dims: Sequence[int], rmax: Optional[Sequence[int]] = None):
    """Eigenvalue-ratio rank choice per mode (Lam & Yao, 2012; Ahn & Horenstein, 2013) on ``M_k``.

    ``r_k = argmax_{1 <= j <= rmax_k} lambda_j / lambda_{j+1}``. An extension: the
    paper treats the ranks as known.

    Examples
    --------
    >>> import numpy as np
    >>> select_ranks(np.random.default_rng(0).normal(size=(300, 12)), (3, 4))[0]
    (1, 1)
    """
    dims = tuple(int(d) for d in dims)
    Ms = modewise_second_moments(np.asarray(X, dtype=float), dims)
    out, ratios = [], []
    for k, dk in enumerate(dims):
        w = np.sort(np.linalg.eigvalsh(Ms[k]))[::-1]
        rm = (dk - 1) if rmax is None else min(int(rmax[k]), dk - 1)
        rm = max(rm, 1)
        rr = w[:rm] / np.maximum(w[1:rm + 1], 1e-300) if dk > 1 else np.array([np.inf])
        out.append(int(np.argmax(rr)) + 1 if dk > 1 else 1)
        ratios.append(rr)
    return tuple(out), ratios


class TensorFactorBEKK:
    """TF-BEKK model (6.3)-(6.5) with the two-step estimator of Section 6.2.

    Parameters
    ----------
    data : array (T, d_1, ..., d_m) or (T, d) in vec order with ``dims``
    dims : tuple of int
    ranks : tuple of int or 'auto'
        Factor ranks ``(r_1, ..., r_m)``; ``'auto'`` uses :func:`select_ranks`.
    J : list of (d_k, r_k) arrays, optional
        Reference matrices fixing the factor orientation (6.2); default ``[I_{r_k}; 0]``.
    idio : {'nls', 'lw', 'sample', 'diagonal'}
        Estimator of the time-invariant idiosyncratic covariance ``Sigma_e``
        (the paper uses nonlinear shrinkage).
    demean : bool
        Centre each cell by its sample mean (Section 8.2 does this in every window).

    Examples
    --------
    >>> import tensor_bekkgarch as tb
    >>> fp = tb.TBEKKParams((1, 1), [[[0.5]], [[1.0]]], [[[0.3]], [[1.0]]], [[[0.9]], [[1.0]]])
    >>> X, S, R = tb.simulate_tfbekk(fp, dims=(4, 5), T=400, seed=0)
    >>> res = tb.TensorFactorBEKK(X, dims=(4, 5), ranks=(1, 1)).fit(maxiter=50)
    >>> res.factors.shape
    (400, 1)
    """

    def __init__(self, data, dims: Optional[Sequence[int]] = None, ranks="auto", J=None, idio: str = "nls",
                 demean: bool = False, mode_names=None, mode_labels=None):
        X, dims, index, cell_labels, mode_labels = prepare_tensor_data(data, dims, mode_labels)
        self.raw_mean = X.mean(0)
        self.X = X - self.raw_mean if demean else X
        self.demean = demean
        self.dims = dims
        self.T, self.d = self.X.shape
        self.index = index
        self.cell_labels = cell_labels
        self.mode_labels = mode_labels
        self.mode_names = list(mode_names) if mode_names is not None else [f"Mode {k + 1}" for k in range(len(dims))]
        if isinstance(ranks, str):
            if ranks != "auto":
                raise ValueError("ranks must be a tuple of ints or 'auto'.")
            ranks, self.rank_ratios = select_ranks(self.X, dims)
        self.ranks = tuple(int(r) for r in ranks)
        self.J = J
        self.idio = idio

    def first_step(self):
        """Loadings, oriented bases and factor series (eqs. 6.6-6.8)."""
        pca = modewise_pca(self.X, self.dims, self.ranks, self.J)
        W = kron_modes([u.T / np.sqrt(dk) for u, dk in zip(pca["U"], self.dims)])  # (r, d)
        S = self.X @ W.T                                                           # s_t = vec(S_t), eq. (6.8)
        return pca, W, S

    def fit(self, H0="identity", **fit_kw) -> "TFBEKKResults":
        """Two-step estimation: modewise PCA then the latent T-BEKK QMLE (6.12)."""
        pca, W, S = self.first_step()
        fl = [[f"f{i + 1}" for i in range(r)] for r in self.ranks]
        fnames = [f"{self.mode_names[k]}" for k in range(len(self.dims))]
        fm = TensorBEKK(S, dims=self.ranks, mode_names=fnames, mode_labels=fl, H0=H0)
        fm.index = self.index
        fres = fm.fit(**fit_kw)
        return TFBEKKResults(self, pca, W, S, fres)


class TFBEKKResults:
    """Results of a TF-BEKK fit.

    Attributes
    ----------
    factor_results : TensorBEKKResults   second-step T-BEKK on the factors
    loadings : list of (d_k, r_k)        ``R_k = sqrt(d_k) U_k`` (6.7)
    factors : ndarray (T, r)             ``s_t = vec(S_t)`` (6.8)
    Sigma_e : ndarray (d, d)             idiosyncratic covariance
    """

    def __init__(self, model: TensorFactorBEKK, pca, W, S, fres: TensorBEKKResults):
        self.model = model
        self.pca = pca
        self.W = W
        self.factors = S
        self.factor_results = fres
        self.loadings = pca["R"]
        self.R = kron_modes(pca["R"])                                    # R = R_m (x) ... (x) R_1
        self.common = S @ self.R.T                                       # R s_t = P x_t
        self.residuals = model.X - self.common
        # e_t = (I - P) x_t lies in the (d - r)-dimensional complement of range(R): estimate its
        # covariance in complement coordinates (where it is non-singular) and map back.
        Pg = kron_modes(pca["P"])
        w, V = np.linalg.eigh(np.eye(Pg.shape[0]) - Pg)
        Qp = V[:, w > 0.5]
        Z = self.residuals @ Qp
        self.Sigma_e = Qp @ cov_shrink(Z, model.idio) @ Qp.T if Qp.shape[1] else np.zeros_like(Pg)

    @property
    def ranks(self):
        return self.model.ranks

    def covariance_path(self, data=None) -> np.ndarray:
        """``Sigma_{x,t} = R H_{f,t} R^T + Sigma_e`` for ``t = 1..T+1`` (last = one-step forecast).

        With ``data`` (new observations, same layout) the factor recursion is run
        through the new data at the estimated parameters and loadings.
        """
        P = self.factor_results.params
        S = self.factors if data is None else prepare_tensor_data(data, self.model.dims)[0] @ self.W.T
        Hf = covariance_path(S, P.Omega, P.A_global, P.B_global, self.factor_results.model.H0_matrix)
        return np.einsum("ij,tjk,lk->til", self.R, Hf, self.R) + self.Sigma_e

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """``E_T(Sigma_{x,T+j})`` for ``j = 1..horizon``."""
        Hf = self.factor_results.forecast(horizon)
        return np.einsum("ij,tjk,lk->til", self.R, Hf, self.R) + self.Sigma_e

    def explained_variance(self) -> pd.DataFrame:
        """Share of each mode's second moment captured by its ``r_k`` leading eigenvalues."""
        rows = []
        for k, (ev, r) in enumerate(zip(self.pca["eigvals"], self.ranks)):
            rows.append({"mode": self.model.mode_names[k], "d_k": len(ev), "r_k": r,
                         "share": float(np.sum(ev[:r]) / np.sum(ev))})
        return pd.DataFrame(rows).set_index("mode")

    def summary(self):
        return self.factor_results.summary()

    def loadings_table(self, digits: int = 3) -> JournalTable:
        """Oriented loading matrices ``R_k`` (6.7), one block per mode."""
        rows, idx, sections = [], [], {}
        rmax = max(self.ranks)
        for k, Rk in enumerate(self.loadings):
            for i in range(Rk.shape[0]):
                lab = f"{self.model.mode_labels[k][i]}"
                key = f"[{k + 1}] {lab}"
                if i == 0:
                    sections[key] = f"  {self.model.mode_names[k]} (r = {self.ranks[k]})"
                rows.append([Rk[i, j] if j < Rk.shape[1] else "" for j in range(rmax)])
                idx.append(key)
        frame = pd.DataFrame(rows, index=idx, columns=[f"factor {j + 1}" for j in range(rmax)])
        return JournalTable(frame, title="Estimated oriented loadings R_k = sqrt(d_k) U_k (eq. 6.7)", digits=digits,
                            sections=sections, index_name="Mode / level",
                            notes=["Orientation fixed by reference matrices J_k (default: first r_k columns of I)."])

    def plot_scree(self, figsize=None):
        """Eigenvalues of ``M_k`` per mode with the chosen rank marked."""
        import matplotlib.pyplot as plt
        from ._plots import PALETTE, journal_style

        m = len(self.ranks)
        with journal_style():
            fig, axes = plt.subplots(1, m, figsize=figsize or (3.2 * m, 2.6), squeeze=False)
            for k in range(m):
                ev = self.pca["eigvals"][k]
                ax = axes[0, k]
                ax.plot(np.arange(1, len(ev) + 1), ev / ev.sum(), "o-", color=PALETTE[0], ms=4)
                ax.axvline(self.ranks[k] + 0.5, ls="--", color=PALETTE[1], lw=0.9)
                ax.set_title(f"{self.model.mode_names[k]}: $r_{k + 1}$ = {self.ranks[k]}")
                ax.set_xlabel("Eigenvalue index")
            axes[0, 0].set_ylabel("Share of trace of $\\hat M_k$")
            fig.tight_layout()
        return fig


def tfbekk(data, dims=None, ranks="auto", **kwargs) -> TFBEKKResults:
    """One-call TF-BEKK: ``TensorFactorBEKK(data, dims, ranks).fit()``."""
    mk = {k: kwargs.pop(k) for k in ("J", "idio", "demean", "mode_names", "mode_labels") if k in kwargs}
    return TensorFactorBEKK(data, dims=dims, ranks=ranks, **mk).fit(**kwargs)
